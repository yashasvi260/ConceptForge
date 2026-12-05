/** Concept labs for Module 07, lesson 7 (topic words). c-TF-IDF and MMR compute live on the recorded default run's
 *  topics and recorded word similarities; the comparison lab shows BERTopic's recorded representations. */
import { useMemo, useState } from "react";
import { Panel, Slider, Stat } from "../../../../components/ui";
import { M07 } from "../../data/lesson";
import { mmrPicks, topicWords } from "../../data/topicWords";
import { DataTable, Note, Pick, Status } from "./shared";

const f3 = (x: number) => x.toFixed(3);
/** BERTopic pads topics with fewer than 30 candidate words with "". */
const shown = (w: string) => w || "(empty padding)";
const TOPICS = Object.keys(M07.topics.majority).map(Number).sort((a, b) => a - b);
const label = (t: number) => {
  const m = M07.topics.majority[String(t)]!;
  return `topic ${t}: ${m.size} queries, ${(m.share * 100).toFixed(0)}% ${m.intent}`;
};
const OPTIONS = TOPICS.map((t) => ({ value: String(t), label: label(t) }));

/** Lab: one topic's words by c-TF-IDF, with or without stop words, and the parts of each weight. */
export function CtfidfLab() {
  const [t, setT] = useState(0);
  const [stop, setStop] = useState("yes");
  const rows = useMemo(() => topicWords(t, stop === "yes"), [t, stop]);
  return (
    <Panel title="c-TF-IDF for one topic (computed in your browser)">
      <div className="grid gap-2 sm:grid-cols-2">
        <Pick label="Topic" value={String(t)} options={OPTIONS} onChange={(v) => setT(Number(v))} />
        <Pick label="Stop words" value={stop} options={[{ value: "yes", label: "removed (scikit-learn's English list)" }, { value: "no", label: "kept" }]} onChange={setStop} />
      </div>
      <DataTable
        label="Topic words"
        head={["word", "count in topic", "count everywhere", "share in topic", "idf", "c-TF-IDF"]}
        rows={rows.map((r) => [r.word, r.count, r.total, f3(r.tf), f3(r.idf), r.weight.toFixed(4)])}
      />
      <Status>
        Topic {t} ({M07.topics.majority[String(t)]!.intent}), stop words {stop === "yes" ? "removed" : "kept"}: {rows.slice(0, 5).map((r) => r.word).join(", ")}.
      </Status>
      <Note>c-TF-IDF = share of the topic&apos;s words × log(1 + A / count everywhere), with A the average number of words per topic. The noise topic (−1) counts as a topic too.</Note>
    </Panel>
  );
}

/** Lab: MMR on BERTopic's recorded candidates; diversity trades topic similarity against repetition. */
export function MmrLab() {
  const [t, setT] = useState(4);
  const [d, setD] = useState(3);
  const div = d / 10;
  const picks = useMemo(() => mmrPicks(t, div), [t, div]);
  const plain = useMemo(() => mmrPicks(t, 0).map((p) => p.word), [t]);
  const added = picks.filter((p) => !plain.includes(p.word)).map((p) => p.word);
  return (
    <Panel title="Maximal marginal relevance (computed in your browser)">
      <div className="grid gap-2 sm:grid-cols-2">
        <Pick label="Topic" value={String(t)} options={OPTIONS} onChange={(v) => setT(Number(v))} />
        <Slider label="diversity" value={d} min={0} max={10} onChange={(v) => setD(Math.round(v))} format={(x) => (x / 10).toFixed(1)} hint="BERTopic's MaximalMarginalRelevance was recorded with 0.3." />
      </div>
      <DataTable
        label="MMR picks"
        head={["#", "word", "similarity to topic", "most similar earlier pick", "score"]}
        rows={picks.map((p, i) => [i + 1, shown(p.word), f3(p.topicSim), i === 0 ? "—" : f3(p.maxSim), f3(p.score)])}
      />
      <Status>
        Topic {t}, diversity {div.toFixed(1)}: {picks.map((p) => shown(p.word)).join(", ")}.{added.length ? ` Not in the diversity-0 list: ${added.map(shown).join(", ")}.` : " Same words as with diversity 0."}
      </Status>
      <Note>Candidates are the topic&apos;s 30 best c-TF-IDF words; similarities between MiniLM embeddings of single words were recorded from BERTopic&apos;s own run. BERTopic lists the chosen words in c-TF-IDF order, not in the order picked here.</Note>
    </Panel>
  );
}

const REPS = [
  { key: "raw", name: "c-TF-IDF, stop words kept" },
  { key: "stopwords", name: "c-TF-IDF, stop words removed" },
  { key: "keybert", name: "KeyBERTInspired" },
  { key: "mmr", name: "MMR (0.3)" },
] as const;

/** Lab: BERTopic's four recorded representations of one topic, with each representation's quality scores. */
export function RepsLab() {
  const [t, setT] = useState(4);
  const R = M07.topics.representations;
  return (
    <Panel title="Four representations of the same topic (recorded, BERTopic)">
      <Pick label="Topic" value={String(t)} options={OPTIONS} onChange={(v) => setT(Number(v))} />
      <DataTable label="Representations" head={["representation", "top 10 words"]} rows={REPS.map((r) => [r.name, R[r.key].words[String(t)]!.join(", ")])} />
      <div className="mt-3 grid grid-cols-4 gap-2">
        {REPS.map((r) => (
          <Stat key={r.key} label={r.name} value={`NPMI ${R[r.key].npmi.toFixed(3)}`} sub={`diversity ${R[r.key].diversity.toFixed(3)}`} />
        ))}
      </div>
      <Status>
        Topic {t} is {(M07.topics.majority[String(t)]!.share * 100).toFixed(0)}% {M07.topics.majority[String(t)]!.intent}. KeyBERTInspired: {R.keybert.words[String(t)]!.slice(0, 5).join(", ")}; c-TF-IDF: {R.stopwords.words[String(t)]!.slice(0, 5).join(", ")}.
      </Status>
      <Note>NPMI and diversity are over every topic&apos;s top 5 words, so they score a representation, not this topic.</Note>
    </Panel>
  );
}
