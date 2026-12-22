import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_SRC_DIR = path.resolve(__dirname, 'node_modules/@litert-lm/core/wasm');

function serveAndCopyLiteRtWasm(): Plugin {
  return {
    name: 'litert-lm-wasm',
    configureServer(server) {
      server.middlewares.use('/wasm', (req, res, next) => {
        const cleanName = path.basename((req.url || '/').split('?')[0]);
        const fullPath = path.join(WASM_SRC_DIR, cleanName);
        if (!cleanName || !fs.existsSync(fullPath) || !fs.statSync(fullPath).isFile()) {
          return next();
        }
        res.setHeader(
          'Content-Type',
          cleanName.endsWith('.wasm') ? 'application/wasm' : 'application/javascript; charset=utf-8',
        );
        res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
        fs.createReadStream(fullPath).pipe(res);
      });
    },
    closeBundle() {
      const dstDir = path.resolve(__dirname, 'dist/wasm');
      fs.mkdirSync(dstDir, { recursive: true });
      for (const file of fs.readdirSync(WASM_SRC_DIR)) {
        fs.copyFileSync(path.join(WASM_SRC_DIR, file), path.join(dstDir, file));
      }
    },
  };
}

export default defineConfig({
  plugins: [serveAndCopyLiteRtWasm()],
  server: {
    headers: {
      // Required for LiteRT-LM WebGPU WASM threads / SharedArrayBuffer
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  optimizeDeps: {
    exclude: ['@litert-lm/core'],
  },
});
