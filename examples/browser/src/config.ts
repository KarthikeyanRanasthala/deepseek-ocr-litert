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
    sha256: '765edd0e6231def7fa926cc85f5f343fbfe5f55fb772d48758abcde13d556f1f',
    size: 2736413584,
    maxNumTokens: 8192,
  },
  {
    id: '4k-int4_b32',
    label: '4K INT4-b32',
    tag: 'Lower RAM',
    detail: 'Same accuracy, shorter output',
    url: `${MODEL_BASE_URL}unlimited-svg-m7-browser-4k-int4_b32.litertlm`,
    sha256: 'c8c56ae63218068a6cafdfb9598a68b85664f1d31d751d74f54df2d829aaf6a8',
    size: 2734316432,
    maxNumTokens: 4096,
  },
  {
    id: '4k-int4_b128',
    label: '4K INT4-b128',
    tag: 'Minimal RAM',
    detail: 'Smallest download, slightly less accurate',
    url: `${MODEL_BASE_URL}unlimited-svg-m7-browser-4k-int4_b128.litertlm`,
    sha256: '9237d7c3d8a31167c96d23332cbbb168b41d524e518b0379a93faea3cf4a44d1',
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
