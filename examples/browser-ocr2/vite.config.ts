import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import type { IncomingMessage, ServerResponse } from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin, type ResolvedConfig } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_SRC_DIR = path.resolve(__dirname, 'node_modules/@litert-lm/core/wasm');

/**
 * Where locally built models live. Git worktrees have no `artifacts/` of their
 * own, so the main checkout's folder is tried after this checkout's.
 */
function findLocalModel(name: string): string | undefined {
  const roots = [path.resolve(__dirname, '../..')];
  try {
    const gitDir = execFileSync('git', ['rev-parse', '--path-format=absolute', '--git-common-dir'], {
      cwd: __dirname,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    });
    roots.push(path.dirname(gitDir.trim()));
  } catch {
    // Not a git checkout.
  }
  return roots.map((root) => path.join(root, 'artifacts', name)).find((file) => fs.existsSync(file));
}

function serveAndCopyLiteRtWasm(): Plugin {
  let resolvedConfig: ResolvedConfig | null = null;
  return {
    name: 'litert-lm-wasm',
    configResolved(config) {
      resolvedConfig = config;
    },
    configureServer(server) {
      const base = (resolvedConfig?.base || '/').replace(/\/+$/, '');
      const mountPath = `${base}/wasm`;
      server.middlewares.use(mountPath, (req, res, next) => {
        const cleanName = path.basename((req.url || '/').split('?')[0]);
        const fullPath = path.join(WASM_SRC_DIR, cleanName);
        if (!cleanName || !fs.existsSync(fullPath) || !fs.statSync(fullPath).isFile()) {
          return next();
        }
        res.setHeader(
          'Content-Type',
          cleanName.endsWith('.wasm')
            ? 'application/wasm'
            : 'application/javascript; charset=utf-8',
        );
        fs.createReadStream(fullPath).pipe(res);
      });
    },
    closeBundle() {
      const outDir = resolvedConfig
        ? path.resolve(resolvedConfig.root, resolvedConfig.build.outDir)
        : path.resolve(__dirname, 'dist');
      const dstDir = path.join(outDir, 'wasm');
      fs.mkdirSync(dstDir, { recursive: true });
      for (const file of fs.readdirSync(WASM_SRC_DIR)) {
        fs.copyFileSync(path.join(WASM_SRC_DIR, file), path.join(dstDir, file));
      }
    },
  };
}

/**
 * Serves locally built models from the repository's `artifacts/` at
 * `/local-models/` in `vite dev` and `vite preview`. They must not go through `public/`: Vite copies that into
 * `dist/`, which would add gigabytes to a Space deployment.
 */
function serveLocalModels(): Plugin {
  const handle = (req: IncomingMessage, res: ServerResponse, next: () => void): void => {
    const match = /^\/local-models\/([\w.-]+\.litertlm)(?:\?|$)/.exec(req.url || '');
    if (!match) return next();
    const file = findLocalModel(match[1]);
    if (!file) {
      res.writeHead(404).end();
      return;
    }
    const { size } = fs.statSync(file);
    const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
    const start = range ? Number(range[1]) : 0;
    const end = range?.[2] ? Math.min(Number(range[2]), size - 1) : size - 1;
    if (start > end) {
      res.writeHead(416, { 'Content-Range': `bytes */${size}` }).end();
      return;
    }
    res.writeHead(range ? 206 : 200, {
      'Content-Type': 'application/octet-stream',
      'Content-Length': end - start + 1,
      'Accept-Ranges': 'bytes',
      ...(range && { 'Content-Range': `bytes ${start}-${end}/${size}` }),
    });
    const stream = fs.createReadStream(file, { start, end });
    res.on('close', () => stream.destroy());
    stream.pipe(res);
  };
  return {
    name: 'local-litertlm-models',
    configResolved({ command, publicDir }) {
      if (command !== 'build' || !publicDir || !fs.existsSync(publicDir)) return;
      const stray = fs
        .readdirSync(publicDir, { recursive: true, encoding: 'utf8' })
        .filter((name) => name.endsWith('.litertlm'));
      if (stray.length > 0) {
        throw new Error(
          `Remove ${stray.join(', ')} from public/ before building: it would be copied into dist/. ` +
            'The dev server already serves models from artifacts/ at /local-models/.',
        );
      }
    },
    configureServer: (server) => void server.middlewares.use(handle),
    configurePreviewServer: (server) => void server.middlewares.use(handle),
  };
}

// No COOP/COEP headers: this @litert-lm/core build doesn't use SharedArrayBuffer,
// and Hugging Face Static Spaces don't send them, so dev matches production.
export default defineConfig({
  // Relative URLs work at any path: *.static.hf.space, the Space iframe, and localhost.
  base: './',
  plugins: [serveAndCopyLiteRtWasm(), serveLocalModels()],
  optimizeDeps: {
    exclude: ['@litert-lm/core'],
  },
});
