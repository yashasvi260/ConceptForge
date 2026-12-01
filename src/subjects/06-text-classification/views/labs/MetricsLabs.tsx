/** Concept labs for Module 06, step 1 (measuring a classifier). Every prediction is recorded from a real model. */
import { useState } from "react";
import { Panel, Slider, Stat } from "../../../../components/ui";
import { IDS, acc, confusion, method, pct, prf, wilson } from "../../data/lesson";
import { LABEL_OPTIONS, METHOD_OPTIONS, Note, Pick, Status } from "./shared";

/** Lab: the 10 × 10 confusion matrix of any recorded method. */
export function ConfusionLab() {
  const [m, setM] = useState("minilm");
  const pred = method(m).pred;
  const cm = confusion(pred);
  let worst = { n: -1, i: 0, j: 0 };
  cm.forEach((r, i) => r.forEach((n, j) => { if (i !== j && n > worst.n) worst = { n, i, j }; }));
  return (
    <Panel title="Confusion matrix on 400 test queries (recorded)">
      <Pick label="Method" value={m} options={METHOD_OPTIONS} onChange={setM} />
      <div className="mt-2 overflow-x-auto">
        <table aria-label="Confusion matrix" className="text-xs">
          <thead>
            <tr>
              <th className="p-1 text-left font-normal text-slate-400">true ↓ predicted →</th>
              {IDS.map((l, j) => <th key={l} scope="col" title={l} className="p-1 font-mono font-normal text-slate-400">{j + 1}</th>)}
            </tr>
          </thead>
          <tbody>
            {cm.map((r, i) => (
              <tr key={i}>
                <th scope="row" className="whitespace-nowrap p-1 text-left font-mono font-normal text-slate-300">{i + 1} {IDS[i]}</th>
                {r.map((n, j) => <td key={j} className={`p-1 text-center font-mono ${n === 0 ? "text-slate-500" : i === j ? "bg-emerald-500/20 text-emerald-200" : "bg-rose-500/20 text-rose-200"}`}>{n}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Status>
        {method(m).label}: {cm.reduce((a, r, i) => a + r[i]!, 0)} of 400 right ({pct(acc(pred))}). Biggest confusion: {worst.n} {IDS[worst.i]} queries predicted as {IDS[worst.j]}.
      </Status>
      <Note>Rows are the true label (40 queries each), columns the prediction, numbered in the same order.</Note>
    </Panel>
  );
}

/** Lab: precision, recall and F1 of one class, as counts. */
export function PrfLab() {
  const [m, setM] = useState("minilm");
  const [k, setK] = useState("3");
  const r = prf(confusion(method(m).pred), Number(k));
  const id = IDS[Number(k)]!;
  return (
    <Panel title="Precision, recall and F1 of one label">
      <div className="grid gap-3 sm:grid-cols-2">
        <Pick label="Method" value={m} options={METHOD_OPTIONS} onChange={setM} />
        <Pick label="Label" value={k} options={LABEL_OPTIONS} onChange={setK} />
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="true positives" value={String(r.tp)} tone="good" />
        <Stat label="false positives" value={String(r.fp)} tone={r.fp ? "bad" : "good"} sub={`called ${id}, wasn't`} />
        <Stat label="false negatives" value={String(r.fn)} tone={r.fn ? "bad" : "good"} sub={`was ${id}, missed`} />
      </div>
      <Status>
        {id}: precision {r.tp}/{r.tp + r.fp} = {r.p.toFixed(3)}, recall {r.tp}/{r.tp + r.fn} = {r.r.toFixed(3)}, F1 {r.f1.toFixed(3)}.
      </Status>
    </Panel>
  );
}

/** Lab: the same classifier's precision when the label is rarer in real traffic. */
export function BaseRateLab() {
  const [k, setK] = useState("3");
  const [share, setShare] = useState(10);
  const r = prf(confusion(method("minilm").pred), Number(k));
  const recall = r.r;
  const fpr = r.fp / 360;
  const b = share / 100;
  const precision = (recall * b) / (recall * b + fpr * (1 - b));
  const perDay = 10_000;
  return (
    <Panel title="Precision depends on how common the label is">
      <div className="grid gap-3 sm:grid-cols-2">
        <Pick label="Label" value={k} options={LABEL_OPTIONS} onChange={setK} />
        <Slider label="Share of real traffic" value={share} min={0.5} max={50} step={0.5} onChange={setShare} format={(v) => `${v}%`} hint="10% in our balanced test split." />
      </div>
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="recall (measured)" value={recall.toFixed(3)} />
        <Stat label="false-positive rate" value={fpr.toFixed(4)} sub={`${r.fp} of 360 others`} />
        <Stat label="precision" value={precision.toFixed(3)} tone={precision < 0.5 ? "bad" : "good"} />
      </div>
      <Status>
        At {share}% of traffic, {IDS[Number(k)]} alerts are right {pct(precision)} of the time: of 10,000 messages, {Math.round(perDay * recall * b)} true and {Math.round(perDay * fpr * (1 - b))} false alarms.
      </Status>
      <Note>Recall and the false-positive rate are the MiniLM head&apos;s measured values; only the traffic share is yours. It assumes the two rates stay the same when the mix changes.</Note>
    </Panel>
  );
}

/** Lab: the uncertainty of an accuracy, by test-set size. */
export function IntervalLab() {
  const [n, setN] = useState(400);
  const [a, setA] = useState(87.75);
  const c = Math.round((n * a) / 100);
  const [lo, hi] = wilson(c, n);
  return (
    <Panel title="How sure is an accuracy? (95% Wilson interval)">
      <div className="grid gap-3 sm:grid-cols-2">
        <Slider label="Test queries" value={n} min={20} max={4000} step={20} onChange={setN} />
        <Slider label="Accuracy" value={a} min={50} max={100} step={0.25} onChange={setA} format={(v) => `${v}%`} />
      </div>
      <div className="relative mt-4 h-3 rounded bg-slate-800" aria-hidden>
        <div className="absolute h-3 rounded bg-sky-400" style={{ left: `${(Math.max(lo, 0.5) - 0.5) * 200}%`, width: `${(Math.min(hi, 1) - Math.max(lo, 0.5)) * 200}%` }} />
      </div>
      <div className="flex justify-between font-mono text-xs text-slate-400"><span>50%</span><span>100%</span></div>
      <Status>{c} of {n} right = {pct(c / n, 2)}; 95% interval {pct(lo)} to {pct(hi)} ({pct(hi - lo)} wide).</Status>
      <Note>Four times as many queries makes the interval about half as wide.</Note>
    </Panel>
  );
}
