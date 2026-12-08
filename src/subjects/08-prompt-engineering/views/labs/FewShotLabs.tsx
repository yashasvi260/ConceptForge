/** Concept labs for Module 08, lesson 4 (few-shot). Model answers are Module 06's recordings (Ollama, temperature 0);
 *  example selection is computed in the browser from Module 06's MiniLM vectors. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { answers, choose, effect, letterCounts, LETTERS, randomCovered, ranked, selectionStats, similarities, Y, YTR, type Strategy } from "../../data/fewshot";
import { M08, MODELS, type ModelName } from "../../data/lesson";
import { DataTable, Note, Status } from "./shared";

const MODEL_OPTIONS = MODELS.map((m) => ({ value: m, label: m }));
const LABELS = M08.m06.labels;
const TEXTS = M08.m06.test.texts;
const show = (i: number) => (i < 0 ? "(no letter)" : `${LETTERS[i]} ${LABELS[i]}`);

/** Lab: letters vs few-shot, answer counts side by side and every query's two answers. */
export function EffectLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const [q, setQ] = useState(0);
  const e = effect(model);
  const a = letterCounts(model, "letters"), b = letterCounts(model, "fewshot");
  const la = answers(model, "letters")[q]!, fb = answers(model, "fewshot")[q]!;
  const bar = (n: number, tone: string) => (
    <span className="relative h-2.5 flex-1 overflow-hidden rounded bg-slate-800">
      <span className={`absolute inset-y-0 left-0 rounded ${tone}`} style={{ width: `${Math.min(100, (n / 160) * 100)}%` }} />
      <span className="absolute inset-y-0 border-l border-slate-300/70" style={{ left: `${(40 / 160) * 100}%` }} />
    </span>
  );
  return (
    <Panel title="Twenty examples or none">
      <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
      <div aria-label="Answers per letter" className="mt-3 grid gap-1.5">
        {LETTERS.split("").map((l, i) => (
          <div key={l} className="grid grid-cols-[9rem_1fr_2rem] items-center gap-x-2 text-xs">
            <span className="row-span-2 font-mono text-slate-300">{l} {LABELS[i]}</span>
            {bar(a[i]!, "bg-sky-400")}
            <span className="text-right font-mono text-sky-300">{a[i]}</span>
            {bar(b[i]!, "bg-amber-400")}
            <span className="text-right font-mono text-amber-300">{b[i]}</span>
          </div>
        ))}
      </div>
      <Note>Blue: letters prompt, no examples. Amber: the same prompt with 20 examples. The line is 40, how often each letter is right.</Note>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="right" value={`${e.letters} → ${e.fewshot}`} />
        <Stat label="answers changed" value={String(e.changed)} tone="warn" />
        <Stat label="became right / wrong" value={`${e.gained} / ${e.lost}`} tone={e.gained >= e.lost ? "good" : "bad"} />
      </div>
      <div className="mt-3">
        <Slider label="Test query" value={q} min={0} max={TEXTS.length - 1} onChange={(v) => setQ(Math.round(v))} format={(i) => `#${i}`} hint={`right: ${show(Y[q]!)}`} />
      </div>
      <p className="mt-1 text-sm text-slate-200">{TEXTS[q]}</p>
      <DataTable label="The two answers" head={["prompt", "answer", ""]} rows={[["letters", show(la), la === Y[q] ? "right" : "wrong"], ["few-shot", show(fb), fb === Y[q] ? "right" : "wrong"]]} />
      <Status>
        {model}: {e.letters} right without examples, {e.fewshot} with them; {e.changed} answers changed ({e.gained} became right, {e.lost} wrong). The examples add {e.exampleTokens} prompt tokens.
      </Status>
    </Panel>
  );
}

const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: "fixed", label: "Module 06's fixed 20" },
  { value: "nearest", label: "nearest k" },
  { value: "balanced", label: "nearest of each category" },
];

/** Lab: the examples one test query gets under each rule, and what they hold over all 400. */
export function SelectLab() {
  const [strategy, setStrategy] = useState<Strategy>("nearest");
  const [k, setK] = useState(4);
  const [q, setQ] = useState(0);
  const chosen = choose(q, strategy, k);
  const s = useMemo(() => selectionStats(strategy, k), [strategy, k]);
  const sims = similarities()[q]!;
  // shown in prompt order: the most similar last, next to the query
  const shownOrder = strategy === "fixed" ? chosen : [...chosen].reverse();
  const rank = useMemo(() => new Map(ranked(q).map((j, r) => [j, r + 1])), [q]);
  return (
    <Panel title="Choosing the examples">
      <Segmented label="Examples" value={strategy} options={STRATEGIES} onChange={setStrategy} />
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        {strategy === "nearest" && <Slider label="k" value={k} min={1} max={20} onChange={(v) => setK(Math.round(v))} format={(v) => String(v)} />}
        <Slider label="Test query" value={q} min={0} max={TEXTS.length - 1} onChange={(v) => setQ(Math.round(v))} format={(i) => `#${i}`} hint={`category: ${LABELS[Y[q]!]}`} />
      </div>
      <p className="mt-2 text-sm text-slate-200">{TEXTS[q]}</p>
      <div className="max-h-72 overflow-auto">
        <DataTable
          label="Examples for this query"
          head={["similarity", "rank", "category", "training query"]}
          rows={shownOrder.map((j) => [sims[j]!.toFixed(3), rank.get(j)!, `${YTR[j] === Y[q] ? "✓ " : ""}${LABELS[YTR[j]!]}`, M08.m06.train.texts[j]!])}
        />
      </div>
      <Note>{strategy === "fixed" ? "Module 06's order: two per category, A to J, the same for every query." : "In prompt order: least similar first, so the most similar is last, next to the query."} Rank is the example&apos;s place among all 400 training queries by similarity.</Note>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="category among the examples" value={`${s.covered} of 400`} sub={strategy === "nearest" ? `random: ${(400 * randomCovered(k)).toFixed(1)} expected` : undefined} />
        <Stat label="examples in the query's category" value={s.same} />
        <Stat label="majority category right" value={`${s.voteRight} of 400`} tone="warn" sub="no language model" />
      </div>
      <Status>
        {STRATEGIES.find((x) => x.value === strategy)!.label}{strategy === "nearest" ? ` (k = ${k})` : ""}: {s.k} examples per query; the query&apos;s category is among them for {s.covered} of 400 test queries, and their majority category is right for {s.voteRight}.
      </Status>
    </Panel>
  );
}
