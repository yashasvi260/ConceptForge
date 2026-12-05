/** Lesson 8's topic-naming prompt, built exactly as scripts/recordings/07-topic-names.mjs builds it (a test pins the two
 *  together against the 54 recorded prompts). Templates live in data/topicNames.json. */
import T from "../data/topicNames.json";
import type { NameVariant } from "../data/lesson";

export function topicNamePrompt(variant: NameVariant, keywords: string[], docs: string[]): string {
  const parts: Record<string, string> = {
    intro: T.intro,
    ask: T.ask,
    keywords: T.keywords.replace("{keywords}", keywords.join(", ")),
    docs: T.docs.replace("{docs}", docs.map((d) => `- ${d}`).join("\n")),
  };
  return T.variants[variant].map((k) => parts[k]!).join("\n\n");
}
