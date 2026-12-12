/** Typed access to Module 08's lesson data (scripts/make-m08-lesson-data.mjs). */
import raw from "./lesson.json";

export type Role = "system" | "user" | "assistant";
export interface Message { role: Role; content: string }
export interface TemplateCase {
  id: string;
  label: string;
  messages: Message[];
  options: { add_generation_prompt: boolean; enable_thinking?: boolean };
  text: string;
  tokens: string[];
  content_tokens: number[];
}
export const MODELS = ["gemma4:12b", "qwen2.5-coder:1.5b"] as const;
export type ModelName = (typeof MODELS)[number];
export const KINDS = ["names", "descriptions", "letters", "fewshot"] as const;
export type PromptKind = (typeof KINDS)[number];
export const PARTS = ["instruction", "categories", "format", "examples", "message", "output indicator", "template"] as const;
export type PartName = (typeof PARTS)[number];
export type PartCounts = Partial<Record<PartName, number>>;
export interface Anatomy { fixed: PartCounts; varies: PartName[]; message: number[]; total: number[]; rows_if_varying: PartCounts[] | null }
export const VARIANTS = ["bare", "names", "descriptions", "reversed", "shuffle1", "shuffle2", "shuffle3", "message-first", "guard"] as const;
export type Variant = (typeof VARIANTS)[number];
export const ORDERS = ["original", "reversed", "shuffle1", "shuffle2", "shuffle3"] as const;
export type OrderName = (typeof ORDERS)[number];
export interface Run { out: string[]; pt: number[]; et: number[]; ms: number[] }
/** A GSM8K problem: its index in the original split, the question, the worked solution and the final answer. */
export interface Problem { index: number; question: string; solution: string; answer: number }

export const M08 = raw as unknown as {
  templates: { versions: Record<string, string>; models: Record<ModelName, { repo: string; vocab: number; template_chars: number; cases: TemplateCase[] }> };
  anatomy: Record<ModelName, Record<PromptKind, Anatomy>>;
  samples: Record<ModelName, Record<PromptKind, { query: number; text: string; content_start: number; offsets: [number, number][]; tokens: string[] }>>;
  m06: {
    ollama: string;
    prompts: Record<PromptKind, string>;
    labels: string[];
    descriptions: string[];
    test: { texts: string[]; y: number[] };
    /** The 400 training queries (40 per category), the pool few-shot examples come from. */
    train: { texts: string[]; y: number[] };
    /** MiniLM vectors of the training then the test queries (int8 × scale). */
    vectors: { model: string; dim: number; scale: number; rows: string; int8_b64: string };
    runs: Record<ModelName, Record<PromptKind, Run>>;
  };
  /** Lesson 5: the 8-ticket extraction recordings (16 combinations × 8 tickets × 4 samples); tokens for some sample-0 runs. */
  extraction: {
    ollama: string;
    task: { instruction: string; role: string; cot: string; cotSchema: string; fewShot: { text: string; answer: unknown }[]; schema: unknown; tickets: unknown[]; chain: { step2: string } };
    runs: Record<ModelName, Record<string, { out: string[]; et: number[]; ms: number[] }>>;
    steps: Record<ModelName, Record<string, [string, number, [string, number][]][]>>;
    /** Lesson 7: every temperature-0 run (sample 0) per ticket, as [token lengths, token log-probabilities]. */
    lp: Record<ModelName, Record<string, [number[], number[]][]>>;
    /** Lesson 8: gemma4:12b's two-step chain per ticket (step 1 = r1f1c0s1 sample 0): step 2's prompt and reply, token counts [step 1 prompt, step 1 output, step 2 prompt, step 2 output], each step's ms. */
    chain: { model: ModelName; prompts: string[]; replies: string[]; tokens: [number, number, number, number][]; ms: [number, number][] };
  };
  /** Lesson 6: GSM8K test problems and worked training examples (text and reference answers; no model answers). */
  gsm8k: { source: string; test: Problem[]; examples: Problem[] };
  /** Lesson 2's prompt variants (scripts/record-m08-instructions.mjs): runs keyed "<variant>/test" or "<variant>/oos". */
  instructions: {
    ollama: string;
    options: { num_ctx: number; temperature: number; num_predict: number };
    prompts: Record<Variant, string>;
    orders: Record<OrderName, number[]>;
    oos: { texts: string[]; intents: string[] };
    runs: Record<ModelName, Record<string, Run>>;
  };
};
