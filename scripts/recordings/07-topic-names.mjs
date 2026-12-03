// Module 07, lesson 8: gemma4 names each default BERTopic topic (data/m07.json) from its c-TF-IDF keywords, its
// representative messages, or both (temperature 0). Templates in data/topicNames.json; prompt built by topicNamePrompt.
import { readFileSync } from "node:fs";

const dir = "src/subjects/07-clustering-topics/data";
const R = JSON.parse(readFileSync(`${dir}/m07.json`, "utf8"));
const T = JSON.parse(readFileSync(`${dir}/topicNames.json`, "utf8"));

/** Same construction as src/subjects/07-clustering-topics/deep/names.ts (pinned by a test). */
export function topicNamePrompt(variant, keywords, docs) {
  const parts = { ...T, keywords: T.keywords.replace("{keywords}", keywords.join(", ")), docs: T.docs.replace("{docs}", docs.map((d) => `- ${d}`).join("\n")) };
  return T.variants[variant].map((k) => parts[k]).join("\n\n");
}

const topics = Object.keys(R.topics.majority);
export default {
  out: `${dir}/recordings/topic-names.json`,
  model: "gemma4:12b",
  options: { temperature: 0 },
  jobs: topics.flatMap((t) =>
    Object.keys(T.variants).map((v) => ({
      key: `name:${v}:${t}`,
      prompt: topicNamePrompt(v, R.topics.representations.stopwords.words[t], R.topics.representative_docs[t]),
      temperature: 0,
    })),
  ),
};
