/** Concept labs for Module 07, lesson 8 (naming topics with an LLM). The prompt lab shows the exact prompts sent to
 *  gemma4:12b with their recorded answers (and runs them on your own Ollama); the documents lab scores a topic's
 *  documents as BERTopic does; the judge lab shows how well each description identifies its intent (recorded). */
import { useMemo, useState } from "react";
import { Panel, Stat } from "../../../../components/ui";
import { GenerationPanel } from "../../../../llm/GenerationPanel";
import { findRecording, type RecordingFile } from "../../../../llm/recordings";
import recorded from "../../data/recordings/topic-names.json";
import { M07, type NameSource, type NameVariant } from "../../data/lesson";
import { docSimilarities, nameRanks } from "../../data/topicWords";
import { topicNamePrompt } from "../../deep/names";
import { DataTable, Note, Pick, Status } from "./shared";

const FILE = recorded as RecordingFile;
const TOPICS = Object.keys(M07.topics.majority).map(Number).sort((a, b) => a - b);
const intent = (t: number) => M07.topics.majority[String(t)]!.intent;
const OPTIONS = TOPICS.map((t) => ({ value: String(t), label: `topic ${t}: ${(M07.topics.majority[String(t)]!.share * 100).toFixed(0)}% ${intent(t)}` }));
const VARIANTS: { value: NameVariant; label: string }[] = [
  { value: "keywords", label: "keywords only" },
  { value: "docs", label: "documents only" },
  { value: "both", label: "keywords and documents" },
];

/** Lab: the prompt for one topic and one variant, gemma4:12b's recorded name, and a live run on your Ollama. */
export function PromptLab() {
  const [t, setT] = useState(9);
  const [v, setV] = useState<NameVariant>("keywords");
  const prompt = topicNamePrompt(v, M07.topics.representations.stopwords.words[String(t)]!, M07.topics.representative_docs[String(t)]!);
  const rec = findRecording(FILE, `name:${v}:${t}`);
  const label = VARIANTS.find((x) => x.value === v)!.label;
  return (
    <Panel title="One prompt, one name (gemma4:12b, temperature 0)">
      <div className="grid gap-2 sm:grid-cols-2">
        <Pick label="Topic" value={String(t)} options={OPTIONS} onChange={(x) => setT(Number(x))} />
        <Pick label="The prompt gives" value={v} options={VARIANTS} onChange={(x) => setV(x as NameVariant)} />
      </div>
      <pre className="mt-3 whitespace-pre-wrap rounded-lg bg-slate-950 p-2.5 font-mono text-xs text-slate-300">{prompt}</pre>
      <div className="mt-3">
        <GenerationPanel title="gemma4:12b's name" file={FILE} recording={rec?.prompt === prompt ? rec : undefined} live={{ request: { model: FILE.model, prompt, temperature: 0 } }} />
      </div>
      <div className="mt-3 grid grid-cols-2 gap-2">
        <Stat label="majority intent" value={intent(t)} />
        <Stat label="Flan-T5-base's name" value={M07.flan_names.names[String(t)]!.trim()} sub="248M parameters, for contrast" />
      </div>
      <Status>
        Topic {t} ({intent(t)}), {label}: gemma4:12b named it “{rec?.output.trim()}”.
      </Status>
      <Note>Keywords are the topic&apos;s 10 best c-TF-IDF words (stop words removed); documents are BERTopic&apos;s 3 representative documents.</Note>
    </Panel>
  );
}

/** Lab: a topic's documents ranked by c-TF-IDF similarity to the topic, and which three BERTopic kept. */
export function DocsLab() {
  const [t, setT] = useState(6);
  const rows = useMemo(() => docSimilarities(t), [t]);
  const chosen = new Set(M07.topics.representative_docs[String(t)]);
  const third = rows[2]!.sim;
  const tied = rows.filter((r) => Math.abs(r.sim - third) < 1e-9).length;
  return (
    <Panel title="Representative documents (computed in your browser)">
      <Pick label="Topic" value={String(t)} options={OPTIONS} onChange={(x) => setT(Number(x))} />
      <DataTable
        label="Documents by similarity"
        head={["#", "document", "similarity to topic", "BERTopic kept it"]}
        rows={rows.slice(0, 10).map((r, k) => [k + 1, r.text, r.sim.toFixed(4), chosen.has(r.text) ? "yes" : ""])}
      />
      <Status>
        Topic {t} ({intent(t)}): {rows.length} documents; the third most similar scores {third.toFixed(4)}
        {tied > 1 ? `, and ${tied} documents tie there, so which of them BERTopic keeps is arbitrary.` : "."}
      </Status>
      <Note>Each document and the topic are word counts weighted by c-TF-IDF&apos;s idf; similarity is their cosine. Only the first 10 are listed.</Note>
    </Panel>
  );
}

const SOURCES: { value: NameSource; label: string }[] = [
  { value: "ctfidf5", label: "c-TF-IDF top 5 words" },
  { value: "keybert5", label: "KeyBERTInspired top 5 words" },
  { value: "gemma_keywords", label: "gemma4:12b, keywords only" },
  { value: "gemma_docs", label: "gemma4:12b, documents only" },
  { value: "gemma_both", label: "gemma4:12b, keywords and documents" },
  { value: "flan", label: "Flan-T5-base" },
];

/** Lab: each description beside the intent it's closest to, by a sentence-embedding judge (recorded). */
export function JudgeLab() {
  const [s, setS] = useState<NameSource>("gemma_both");
  const [j, setJ] = useState<"minilm" | "bge_small">("minilm");
  const N = M07.name_sims;
  const r = nameRanks(N.judges[j].sims[s]);
  const hits = r.filter((x) => x.rank === 1).length;
  const mean = r.reduce((a, x) => a + x.rank, 0) / r.length;
  const misses = r.flatMap((x, t) => (x.rank > 1 ? [`${N.intents[t]} → ${N.intents[x.closest]}`] : []));
  return (
    <Panel title="Does the description point to its intent? (recorded)">
      <div className="grid gap-2 sm:grid-cols-2">
        <Pick label="Description" value={s} options={SOURCES} onChange={(x) => setS(x as NameSource)} />
        <Pick label="Judge" value={j} options={[{ value: "minilm", label: "all-MiniLM-L6-v2" }, { value: "bge_small", label: "bge-small-en-v1.5" }]} onChange={(x) => setJ(x as "minilm" | "bge_small")} />
      </div>
      <div className="mt-3 grid grid-cols-2 gap-2">
        <Stat label="closest to its own intent" value={`${hits} of ${r.length}`} tone={hits >= 15 ? "good" : hits < 10 ? "bad" : "warn"} />
        <Stat label="mean rank of its own intent" value={mean.toFixed(2)} sub="1 = always closest" />
      </div>
      <DataTable
        label="Descriptions and their closest intent"
        head={["topic's intent", "description", "closest intent", "rank of own intent"]}
        rows={N.texts[s].map((text, t) => [N.intents[t]!, text, N.intents[r[t]!.closest]!, r[t]!.rank])}
      />
      <Status>
        {SOURCES.find((x) => x.value === s)!.label}, judged by {j === "minilm" ? "all-MiniLM-L6-v2" : "bge-small-en-v1.5"}: {hits} of {r.length} closest to their own intent, mean rank {mean.toFixed(2)}.
        {misses.length ? ` Misses: ${misses.join("; ")}.` : ""}
      </Status>
      <Note>Intent names are the dataset&apos;s ids with underscores as spaces (“card arrival”). They reuse the queries&apos; own words, which favours keyword lists.</Note>
    </Panel>
  );
}
