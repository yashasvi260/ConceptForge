/** Module 08 lesson 1: both models' chat templates written out, the parts of Module 06's prompts, and what each
 *  prompt cost. The templates are checked against the official renderings in anatomy.test.ts. */
import { M08, PARTS, type Message, type ModelName, type PartCounts, type PromptKind } from "./lesson";

export const QWEN_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/** Qwen2.5's ChatML template; a conversation without a leading system message gets Qwen's default one. */
export function renderChatML(messages: Message[], addGenerationPrompt = true): string {
  const msgs = messages[0]?.role === "system" ? messages : [{ role: "system" as const, content: QWEN_DEFAULT_SYSTEM }, ...messages];
  return msgs.map((m) => `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join("") + (addGenerationPrompt ? "<|im_start|>assistant\n" : "");
}

/** Gemma 4's template for text messages (contents stripped; thinking on puts <|think|> in the system turn). */
export function renderGemma4(messages: Message[], addGenerationPrompt = true, thinking = false): string {
  const msgs = [...messages];
  let text = "<bos>";
  if (thinking || msgs[0]?.role === "system") {
    const system = msgs[0]?.role === "system" ? msgs.shift()!.content.trim() : "";
    text += `<|turn>system\n${thinking ? "<|think|>\n" : ""}${system}<turn|>\n`;
  }
  for (const m of msgs) text += `<|turn>${m.role === "assistant" ? "model" : m.role}\n${m.content.trim()}<turn|>\n`;
  return text + (addGenerationPrompt ? `<|turn>model\n${thinking ? "" : "<|channel>thought\n<channel|>"}` : "");
}

export const render = (model: ModelName, messages: Message[], addGenerationPrompt = true, thinking = false) =>
  model === "gemma4:12b" ? renderGemma4(messages, addGenerationPrompt, thinking) : renderChatML(messages, addGenerationPrompt);

/** The special tokens both templates use, so a rendering can be split into markup and text. */
export const SPECIAL = /(<bos>|<\|turn>|<turn\|>|<\|channel>|<channel\|>|<\|think\|>|<\|im_start\|>|<\|im_end\|>)/;

/** Character spans of a Module 06 prompt's parts; each separator belongs to the part it opens. */
export function partsOf(content: string): { part: (typeof PARTS)[number]; start: number; end: number }[] {
  const cat = content.indexOf("\n\nCategories:"), ans = content.indexOf("\n\nAnswer with"), ex = content.indexOf("\n\nExamples:");
  const msg = content.lastIndexOf("\n\nMessage: "), ind = content.lastIndexOf("\n");
  return [
    { part: "instruction", start: 0, end: cat },
    { part: "categories", start: cat, end: ans },
    ...(ex >= 0 ? [{ part: "format" as const, start: ans, end: ex }, { part: "examples" as const, start: ex, end: msg }] : [{ part: "format" as const, start: ans, end: msg }]),
    { part: "message", start: msg, end: ind },
    { part: "output indicator", start: ind, end: content.length },
  ];
}

export const promptFor = (kind: PromptKind, i: number) => M08.m06.prompts[kind].replace("{message}", M08.m06.test.texts[i]!);

/** The recorded token count of every part for one test query. */
export function partCounts(model: ModelName, kind: PromptKind, i: number): PartCounts {
  const a = M08.anatomy[model][kind];
  return a.rows_if_varying ? a.rows_if_varying[i]! : { ...a.fixed, message: a.message[i]! };
}

const LETTERS = "ABCDEFGHIJ";
/** Module 06's parsing: a letter (trailing dots and spaces ignored) or a category name, case-insensitive; −1 if neither. */
export function predict(kind: PromptKind, out: string): number {
  if (kind === "letters" || kind === "fewshot") {
    const s = out.replace(/[.\s]+$/, "");
    return s ? LETTERS.indexOf(s) : -1;
  }
  return M08.m06.labels.indexOf(out.toLowerCase());
}

const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b), h = s.length >> 1;
  return s.length % 2 ? s[h]! : (s[h - 1]! + s[h]!) / 2;
};

/** What one prompt cost over the 400 test queries, and how accurate it was. */
export function cost(model: ModelName, kind: PromptKind) {
  const r = M08.m06.runs[model][kind], a = M08.anatomy[model][kind];
  return {
    promptTokens: mean(r.pt),
    outputTokens: mean(r.et),
    outsideMessage: mean(a.message.map((n, i) => 1 - n / a.total[i]!)),
    medianMs: median(r.ms),
    accuracy: mean(r.out.map((o, i) => (predict(kind, o) === M08.m06.test.y[i] ? 1 : 0))),
    ollamaMatches: a.total.filter((t, i) => t === r.pt[i]).length,
  };
}
