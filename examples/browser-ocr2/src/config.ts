/** Static configuration: the published model, prompt modes, and bundled example documents. */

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

const MODEL_FILE = 'deepseek-ocr-2-browser-8k-int4_b32.litertlm';

export const MODEL_PRESETS: readonly ModelPreset[] = [
  {
    id: '8k-int4_b32',
    label: 'DeepSeek-OCR-2 8K (INT4-b32)',
    tag: 'Recommended',
    detail: 'Published on the Hugging Face Hub',
    url: `https://huggingface.co/karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM/resolve/v0.2.1/${MODEL_FILE}`,
    sha256: '267d0771b160f1d25a84dee8135162a9ec050fcaeda5a7e3ab0e354dde1ec483',
    size: 2814973936,
    maxNumTokens: 8192,
  },
];

export const CUSTOM_PRESET_ID = 'custom';

/** Mapped to the repository's `artifacts/` by `vite dev` and `vite preview` only. */
export const LOCAL_MODEL_PATH = `local-models/${MODEL_FILE}`;

export interface PromptMode {
  id: string;
  label: string;
  hint: string;
  /** Text sent right after the image. Must not end in whitespace. */
  prompt: string;
}

/**
 * The exact upstream prompts. Upstream strips the conversation before
 * tokenizing it, so a trailing space here would change the tokens the model sees.
 */
export const PROMPT_MODES: readonly PromptMode[] = [
  {
    id: 'markdown',
    label: 'Document to Markdown',
    hint: 'Headings, paragraphs, and tables, with a box for each block',
    prompt: '\n<|grounding|>Convert the document to markdown.',
  },
  {
    id: 'ocr',
    label: 'OCR with boxes',
    hint: 'Each line of text with its box. Words can run together.',
    prompt: '\n<|grounding|>OCR this image.',
  },
  {
    id: 'free',
    label: 'Free OCR',
    hint: 'Text only, without boxes',
    prompt: '\nFree OCR.',
  },
  {
    id: 'figure',
    label: 'Parse a figure',
    hint: 'Describes a chart or diagram. Check the details, which can be wrong.',
    prompt: '\nParse the figure.',
  },
  {
    id: 'layout',
    label: 'Layout analysis',
    hint: 'Boxes and block types only, without the text',
    prompt: '\n<|grounding|>Given the layout of the image.',
  },
];

export const CUSTOM_PROMPT_ID = 'custom';

export interface ExampleImage {
  file: string;
  label: string;
  hint: string;
}

export const EXAMPLE_IMAGES: readonly ExampleImage[] = [
  { file: 'ocr_invoice.png', label: 'Invoice', hint: 'Line items and totals' },
  { file: 'ocr_benchmark_table.png', label: 'Data table', hint: 'Six columns of figures' },
  { file: 'ocr_paper_abstract.png', label: 'Paper', hint: 'Headings and a numbered list' },
  { file: 'ocr_two_column_news.png', label: 'Two columns', hint: 'Reading order across columns' },
  { file: 'ocr_code_and_formula.png', label: 'Code + formula', hint: 'An equation and Python code' },
];
