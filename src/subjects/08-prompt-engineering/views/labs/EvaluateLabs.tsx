/** Concept labs for Module 08, lesson 9 (evaluate-prompts). The eleven prompts recorded on Module 06's 400 BANKING77 test
 *  queries (Ollama, temperature 0): lesson 2's nine variants and Module 06's letters and few-shot prompts. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import {
  allPairs, bootstrap, correct, holm, interval, mcnemar, N, ORDER_PROMPTS, pairedInterval, pct, Prompt, PROMPT_NOTES, PROMPTS, pts, pval,
  minstd, ranks, shuffled, SPLITS, unpairedInterval, winner,
} from "../../data/evaluate";
import { MODELS, type ModelName } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const MODEL_OPTIONS = MODELS.map((m) => ({ value: m, label: m }));
const PROMPT_OPTIONS = PROMPTS.map((p) => ({ value: p, label: `${p} (${PROMPT_NOTES[p]})` }));
const SIZES = ["400", "200", "100", "50"].map((v) => ({ value: v, label: v === "400" ? "all 400" : `${v} at random` }));
const span = (ci: [number, number]) => `${pts(ci[0])} to ${pts(ci[1])}`;

/** Lab: every prompt's accuracy with its 95% interval, on all queries or a random subset. */
export function RanksLab() {
  const [model, setModel] = useState<ModelName>("gemma4:12b");
  const [size, setSize] = useState("400");
  const [draw, setDraw] = useState(1);
  const [orders, setOrders] = useState(false);
  const n = Number(size);
  const queries = useMemo(() => (n === N ? undefined : shuffled(N, minstd(draw)).slice(0, n)), [n, draw]);
  const rows = useMemo(() => ranks(model, queries).filter((r) => !orders || ORDER_PROMPTS.includes(r.prompt)), [model, queries, orders]);
  const best = rows[0]!;
  const overlap = rows.filter((r) => r.ci[1] >= best.ci[0]).length;
  const lo = 0.2;
  const x = (v: number) => `${(100 * (Math.max(v, lo) - lo)) / (1 - lo)}%`;
  return (
    <Panel title="Accuracy with error bars">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Pick label="Queries" value={size} options={SIZES} onChange={setSize} />
      </div>
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        <Toggle label="Only the five category orders" checked={orders} onChange={setOrders} />
        {n < N ? (
          <button type="button" onClick={() => setDraw((d) => d + 1)} className="rounded-md border border-slate-700 px-3 py-1 text-sm text-slate-200 hover:bg-slate-800">
            Draw another {n} (draw {draw})
          </button>
        ) : null}
      </div>
      <div className="mt-3 space-y-1.5" aria-label="Accuracy and 95% interval per prompt">
        {rows.map((r) => (
          <div key={r.prompt} className="grid grid-cols-[8rem_1fr_7.5rem] items-center gap-2 text-xs">
            <span className="truncate text-slate-300" title={PROMPT_NOTES[r.prompt]}>{r.prompt}</span>
            <div className="relative h-3 rounded bg-slate-900">
              <div className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-sky-400/60" style={{ left: x(r.ci[0]), right: `calc(100% - ${x(r.ci[1])})` }} />
              <div className="absolute top-1/2 h-2.5 w-0.5 -translate-y-1/2 bg-sky-200" style={{ left: x(r.acc) }} />
            </div>
            <span className="font-mono text-slate-200">{pct(r.acc)} <span className="text-slate-500">({r.k})</span></span>
          </div>
        ))}
      </div>
      <Note>Lines show the 95% Wilson interval; the axis runs from 20% to 100%. Interval of the best: {interval(best.ci)}.</Note>
      <Status>
        {model} on {n === N ? "all 400 queries" : `${n} random queries`}: best {best.prompt} at {pct(best.acc)}; {overlap - 1} other prompt
        {overlap === 2 ? "'s" : "s'"} intervals reach the best's.
      </Status>
    </Panel>
  );
}

/** Lab: two prompts on the same queries, compared query by query. */
export function PairLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const [a, setA] = useState<Prompt>("letters");
  const [b, setB] = useState<Prompt>("fewshot");
  const ca = correct(model, a), cb = correct(model, b);
  const t = mcnemar(ca, cb);
  const both = ca.filter((x, i) => x && cb[i]).length;
  const neither = N - both - t.onlyA - t.onlyB;
  const diff = (t.onlyB - t.onlyA) / N;
  const boot = useMemo(() => ({ paired: bootstrap(ca, cb, true), unpaired: bootstrap(ca, cb, false) }), [ca, cb]);
  return (
    <Panel title="Two prompts, query by query">
      <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        <Pick label="Prompt A" value={a} options={PROMPT_OPTIONS} onChange={(v) => setA(v as Prompt)} />
        <Pick label="Prompt B" value={b} options={PROMPT_OPTIONS} onChange={(v) => setB(v as Prompt)} />
      </div>
      <DataTable label="Query by query" head={["", "B right", "B wrong"]} rows={[["A right", both, t.onlyA], ["A wrong", t.onlyB, neither]]} />
      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
        <Stat label="B − A" value={`${pts(diff)} points`} sub={`${t.onlyB} gained, ${t.onlyA} lost`} />
        <Stat label="McNemar p" value={pval(t.p)} tone={t.p < 0.05 ? "good" : "neutral"} sub={`from the ${t.onlyA + t.onlyB} queries that differ`} />
        <Stat label="disagree on" value={pct((t.onlyA + t.onlyB) / N)} sub="of the queries" />
      </div>
      <DataTable label="95% interval of B − A, in points" head={["method", "paired (same queries)", "unpaired (as if separate)"]}
        rows={[["normal approximation", span(pairedInterval(ca, cb)), span(unpairedInterval(ca, cb))], ["bootstrap, 2,000 resamples", span(boot.paired), span(boot.unpaired)]]} />
      <Status>
        {model}, {a} → {b}: {pts(diff)} points, {t.onlyB} queries gained and {t.onlyA} lost; McNemar p = {pval(t.p)}
        {t.p < 0.05 ? ", a difference this test can tell from chance." : ", which chance alone would often give."}
      </Status>
    </Panel>
  );
}

/** Lab: choose the best prompt on one half of the queries and check it on the other half; and testing all 55 pairs. */
export function WinnerLab() {
  const [model, setModel] = useState<ModelName>("gemma4:12b");
  const [s, setS] = useState(0);
  const w = useMemo(() => winner(model), [model]);
  const pairs = useMemo(() => allPairs(model), [model]);
  const split = w.all[s]!;
  const half = N / 2;
  const order = PROMPTS.map((_, i) => i).sort((i, j) => split.devK[j]! - split.devK[i]! || i - j);
  return (
    <Panel title="The winner on half the queries">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Slider label="Split" value={s} min={0} max={SPLITS - 1} onChange={(v) => setS(Math.round(v))} format={(v) => `${v + 1} of ${SPLITS}`} />
      </div>
      <DataTable label="This split" head={["prompt", `right on the half it is chosen on (of ${half})`, `right on the other half (of ${half})`]}
        rows={order.map((i) => [PROMPTS[i]!, split.devK[i]!, split.otherK[i]!])} active={0} />
      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="picked most often" value={w.top} sub={`${w.share}% of ${SPLITS.toLocaleString("en-GB")} splits; ${w.kinds} prompts ever picked`} />
        <Stat label="where picked" value={pct(w.dev)} sub="mean over the splits" />
        <Stat label="other half" value={pct(w.other)} sub={`${pts(w.dev - w.other)} points of luck`} tone={w.dev - w.other > 0.005 ? "bad" : "neutral"} />
        <Stat label="pairs at p < 0.05" value={`${pairs.filter((p) => p.p < 0.05).length} of ${pairs.length}`} sub={`${holm(pairs.map((p) => p.p))} after Holm`} />
      </div>
      <Status>
        Split {s + 1}: {PROMPTS[split.best]} wins with {split.devK[split.best]} of {half}, then gets {split.otherK[split.best]} of {half} on the queries it
        wasn't chosen on.
      </Status>
    </Panel>
  );
}
