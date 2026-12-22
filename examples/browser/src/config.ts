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
  'https://huggingface.co/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM/resolve/v0.1.0/';

export const MODEL_PRESETS: readonly ModelPreset[] = [
  {
    id: '8k-int4_b32',
    label: '8K INT4-b32',
    tag: 'Recommended',
    detail: 'Longest output, for detailed images',
    url: `${MODEL_BASE_URL}unlimited-svg-m7-browser-8k-int4_b32.litertlm`,
    sha256: 'f09ebb118ecb033227aa4a793bf4873fd6b2c235a16fa69e39ba9db85615163f',
    size: 2736413584,
    maxNumTokens: 8192,
  },
  {
    id: '4k-int4_b32',
    label: '4K INT4-b32',
    tag: 'Lower RAM',
    detail: 'Same accuracy, shorter output',
    url: `${MODEL_BASE_URL}unlimited-svg-m7-browser-4k-int4_b32.litertlm`,
    sha256: '7a54e1a06a7280733731215ce58bacef97e6f18ae0a3a7922ce2b34a9818ded4',
    size: 2734316432,
    maxNumTokens: 4096,
  },
  {
    id: '4k-int4_b128',
    label: '4K INT4-b128',
    tag: 'Minimal RAM',
    detail: 'Smallest download, slightly less accurate',
    url: `${MODEL_BASE_URL}unlimited-svg-m7-browser-4k-int4_b128.litertlm`,
    sha256: '1ebe9a1a915fd9d22ef09d0b3956e8c2aca21bc08dd7fb8c6177c0cafa15ded6',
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
