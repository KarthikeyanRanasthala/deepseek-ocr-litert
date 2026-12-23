/** Static configuration: published model presets and bundled example images. */

export interface ModelPreset {
  id: string;
  label: string;
  tag: string;
  detail: string;
  url: string;
  sha256: string;
  size: number;
  maxNumTokens: number;
}

const MODEL_BASE_URL =
  'https://huggingface.co/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM/resolve/v0.1.1/';

export const MODEL_PRESETS: readonly ModelPreset[] = [
  {
    id: '8k-int4_b32',
    label: '8K INT4-b32',
    tag: 'Recommended',
    detail: 'Longest output, for detailed images',
    url: `${MODEL_BASE_URL}unlimited-svg-m7-browser-8k-int4_b32.litertlm`,
    sha256: 'b04c32c491aee5b859e57b47d3994e23c86a9eca7c8115fb0fc55b4daa277a18',
    size: 2736413584,
    maxNumTokens: 8192,
  },
  {
    id: '4k-int4_b32',
    label: '4K INT4-b32',
    tag: 'Lower RAM',
    detail: 'Same accuracy, shorter output',
    url: `${MODEL_BASE_URL}unlimited-svg-m7-browser-4k-int4_b32.litertlm`,
    sha256: '01e6a23377b405417d50b9b60ff6f755c9c97f14c13220006b219d1244220e22',
    size: 2734316432,
    maxNumTokens: 4096,
  },
  {
    id: '4k-int4_b128',
    label: '4K INT4-b128',
    tag: 'Minimal RAM',
    detail: 'Smallest download, slightly less accurate',
    url: `${MODEL_BASE_URL}unlimited-svg-m7-browser-4k-int4_b128.litertlm`,
    sha256: '51d8f5fcba3df16b6f2ce1e270d1cab1fe20496b2af0ecc8cf566b9f4a1bfcba',
    size: 2507234192,
    maxNumTokens: 4096,
  },
];

export const CUSTOM_PRESET_ID = 'custom';

/** Served from the repository's `artifacts/` by the dev server and the smoke test. */
export const LOCAL_MODEL_FILE = 'unlimited-svg-m7-browser-8k-int4_b32.litertlm';

export interface ExampleImage {
  file: string;
  label: string;
  hint: string;
}

export const EXAMPLE_IMAGES: readonly ExampleImage[] = [
  { file: 'play_icon.png', label: 'Play Icon', hint: 'Fast geometric icon' },
  { file: 'bar_chart.png', label: 'Bar Chart', hint: '4-bar chart' },
  { file: 'gradient_badge.png', label: 'Gradient Badge', hint: 'Gradients and shapes' },
  { file: 'flowchart_diagram.png', label: 'Flowchart', hint: 'Diagram with text labels' },
  { file: 'annotated_line_chart.png', label: 'Line Chart', hint: 'Multi-series plot' },
  { file: 'complex_illustration.png', label: 'Scenic Vector', hint: 'Multi-layer illustration' },
  { file: 'natural_photo_scene.png', label: 'Coastal Sunset', hint: 'Rich procedural scene' },
];
