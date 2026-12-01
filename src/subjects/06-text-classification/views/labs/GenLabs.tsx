/** Concept labs for Module 06, step 5 (classification by prompting). Every answer is recorded. */
import { useState } from "react";
import { Bar, Panel, Segmented, Stat } from "../../../../components/ui";
import { GEMMA, IDS, M06, QWEN, Y, acc, fmt, pct } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const KINDS = [
  { value: "names", label: "names" },
  { value: "descriptions", label: "descriptions" },
  { value: "letters", label: "letters" },
  { value: "fewshot", label: "few-shot" },
];
const MODELS = [{ value: GEMMA, label: "gemma4:12b" }, { value: QWEN, label: "qwen2.5-coder:1.5b" }];
const run = (m: string, k: string) => M06.llm[m]![`${k}/test`]!;

/** Lab: four prompts on two models, with the exact prompt text. */
export function PromptLab() {
  const [k, setK] = useState("names");
  const [m, setM] = useState<string>(GEMMA);
  const r = run(m, k);
  return (
    <Panel title="Four prompts, two models (recorded, temperature 0)">
      <Segmented label="Prompt" value={k} options={KINDS} onChange={setK} />
      <Segmented label="Model" value={m} options={MODELS} onChange={setM} />
      <pre tabIndex={0} className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-950 p-2.5 font-mono text-xs text-slate-300">{M06.prompts[k]}</pre>
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="accuracy" value={pct(acc(r.pred), 2)} tone="good" />
        <Stat label="prompt tokens" value={fmt(r.prompt_tokens)} sub="median" />
        <Stat label="time" value={`${r.ms} ms`} sub="median, local GPU" />
      </div>
      <Status>{m}, {k}: {Math.round(acc(r.pred) * 400)} of 400 right, {r.pred.filter((p) => p < 0).length} answers that aren&apos;t a label.</Status>
    </Panel>
  );
}

/** Lab: which labels share their first token. */
export function FirstTokenLab() {
  const r = run(GEMMA, "names");
  const groups = new Map<string, Map<number, number>>();
  r.first!.forEach((t, i) => {
    const g = groups.get(t) ?? new Map<number, number>();
    g.set(r.pred[i]!, (g.get(r.pred[i]!) ?? 0) + 1);
    groups.set(t, g);
  });
  const keys = [...groups.keys()].sort();
  const [k, setK] = useState("not");
  const g = groups.get(k)!;
  return (
    <Panel title="gemma4's first answer token, when it answers with label names">
      <Pick label="First token" value={k} options={keys.map((t) => ({ value: t, label: t }))} onChange={setK} />
      <DataTable label="Labels behind this token" head={["label", "answers"]} rows={[...g].map(([p, n]) => [IDS[p] ?? "(not a label)", n])} />
      <Status>“{k}” begins {g.size} different label{g.size > 1 ? "s" : ""}. {g.size > 1 ? "Its probability can't tell you how sure the model was between them." : "Here the first token already decides the label."}</Status>
      <Note>All 400 answers, grouped by the real first token. With single letters every label has its own first token.</Note>
    </Panel>
  );
}

/** Lab: how often each letter is answered (40 of each would be right). */
export function LetterBiasLab() {
  const [k, setK] = useState("fewshot");
  const [m, setM] = useState<string>(QWEN);
  const pred = run(m, k).pred;
  const counts = IDS.map((_, i) => pred.filter((p) => p === i).length);
  const most = counts.indexOf(Math.max(...counts));
  return (
    <Panel title="Answer bias: how often each letter was answered">
      <Segmented label="Prompt" value={k} options={[{ value: "letters", label: "letters" }, { value: "fewshot", label: "few-shot letters" }]} onChange={setK} />
      <Segmented label="Model" value={m} options={MODELS} onChange={setM} />
      <div className="mt-3 space-y-1">
        {IDS.map((l, i) => <Bar key={l} label={`${"ABCDEFGHIJ"[i]} ${l}`} value={counts[i]!} max={160} display={String(counts[i])} color={i === most ? "var(--color-amber-400)" : "var(--color-sky-400)"} />)}
      </div>
      <Status>{m}, {k}: most answered is {"ABCDEFGHIJ"[most]} ({IDS[most]}), {counts[most]} times; each letter is right exactly {Y.test.filter((y) => y === most).length} times. Accuracy {pct(acc(pred), 2)}.</Status>
    </Panel>
  );
}

/** Lab: Flan-T5, an encoder-decoder that writes the label. */
export function T5Lab() {
  const [s, setS] = useState<"small" | "base">("base");
  const r = M06.flan[s];
  const counts = IDS.map((_, i) => r.pred.filter((p) => p === i).length);
  return (
    <Panel title="Flan-T5: text in, label text out (recorded, CPU)">
      <Segmented label="Size" value={s} options={[{ value: "small", label: "flan-t5-small" }, { value: "base", label: "flan-t5-base" }]} onChange={setS} />
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="weights" value={fmt(r.params)} />
        <Stat label="accuracy" value={pct(r.test, 2)} tone={r.test < 0.5 ? "bad" : "neutral"} />
        <Stat label="time" value={`${r.ms} ms`} sub="median per query" />
      </div>
      <DataTable label="Answers by label" head={["label", "answers (40 true)"]} rows={IDS.map((l, i) => [l, counts[i]!])} />
      <Status>{r.model}: {r.unparsed} of 400 answers match no label; {r.distinct_outputs} different answers in all.</Status>
    </Panel>
  );
}
