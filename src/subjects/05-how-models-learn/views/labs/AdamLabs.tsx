/** Concept labs for Module 05, step 4 (Adam, weight decay, schedules). Every run and gradient is real. */
import { useState } from "react";
import { Panel, Segmented, Stat } from "../../../../components/ui";
import { RUNS, type Run } from "../../data/runs";
import { LossChart, PALETTE } from "./LossChart";

const G = RUNS.groups;
const curve = (r: Run): [number, number][] => r.log.filter((l) => l.loss !== null).map((l) => [l.step, l.loss!]);
const points = (r: Run): [number, number][] => (r.diverged_at !== null ? r.first.filter((f) => f.loss !== null).map((f) => [f.step, f.loss!]) : curve(r));
const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)]!;
};

/** Adam's update sizes for one recorded gradient stream (β1 0.9, β2 0.999, ε 1e-8). */
export function adamSteps(gs: number[], lr: number): number[] {
  let m = 0;
  let v = 0;
  return gs.map((g, i) => {
    const t = i + 1;
    m = 0.9 * m + 0.1 * g;
    v = 0.999 * v + 0.001 * g * g;
    return Math.abs((lr * (m / (1 - 0.9 ** t))) / (Math.sqrt(v / (1 - 0.999 ** t)) + 1e-8));
  });
}

const STREAMS = Object.entries(G.streams);
const SGD_LR = 1;
const ADAM_LR = 0.003;

/** Lab: three real weights' gradients; SGD's step follows the gradient's size, Adam's stays near the learning rate. */
export function AdamStreamsLab() {
  const [k, setK] = useState("0");
  const rows = STREAMS.map(([name, gs]) => ({ name, gs, sgd: median(gs.map((g) => Math.abs(g) * SGD_LR)), adam: median(adamSteps(gs, ADAM_LR)) }));
  const row = rows[Number(k)]!;
  const sgdRatio = Math.max(...rows.map((r) => r.sgd)) / Math.min(...rows.map((r) => r.sgd));
  const adamRatio = Math.max(...rows.map((r) => r.adam)) / Math.min(...rows.map((r) => r.adam));
  const W = 300;
  const H = 70;
  const maxAbs = Math.max(...row.gs.map(Math.abs));
  return (
    <Panel title="Three real weights, 200 steps of their gradients (tiny GPT)">
      <Segmented label="Weight" value={k} options={rows.map((r, i) => ({ value: String(i), label: r.name }))} onChange={setK} />
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 w-full" role="img" aria-label="The weight's gradient at each of 200 steps">
        <line x1={0} x2={W} y1={H / 2} y2={H / 2} stroke="var(--color-slate-700)" />
        <polyline points={row.gs.map((g, i) => `${((i / (row.gs.length - 1)) * W).toFixed(1)},${(H / 2 - (g / maxAbs) * (H / 2 - 3)).toFixed(1)}`).join(" ")} fill="none" stroke="var(--color-sky-400)" strokeWidth={1} />
      </svg>
      <table className="mt-2 w-full text-left text-xs">
        <caption className="sr-only">Typical step sizes</caption>
        <thead className="text-slate-500">
          <tr>
            <th className="font-normal">weight</th>
            <th className="text-right font-normal">median |gradient|</th>
            <th className="text-right font-normal">SGD step (lr {SGD_LR})</th>
            <th className="text-right font-normal">Adam step (lr {ADAM_LR})</th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {rows.map((r, i) => (
            <tr key={r.name} className={`border-t border-slate-800 ${i === Number(k) ? "text-slate-100" : "text-slate-400"}`}>
              <td className="py-0.5 font-sans">{r.name}</td>
              <td className="py-0.5 text-right">{median(r.gs.map(Math.abs)).toExponential(2)}</td>
              <td className="py-0.5 text-right">{r.sgd.toExponential(2)}</td>
              <td className="py-0.5 text-right">{r.adam.toExponential(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p role="status" className="mt-2 text-sm text-slate-100">
        Typical SGD steps differ {sgdRatio.toFixed(0)}× between these weights; Adam&apos;s differ {adamRatio.toFixed(1)}×.
      </p>
      <p className="mt-1 text-xs text-slate-400">Real gradients from the first 200 steps of the Adam run at lr 0.003. Adam&apos;s steps are computed in the page from those gradients; SGD&apos;s step is just lr × |gradient|.</p>
    </Panel>
  );
}

/** Lab: the optimisers race on the real tiny GPT. */
export function OptimizersLab() {
  const sgd = G.sgd_lr.filter((r) => r.diverged_at === null).sort((a, b) => a.final_val! - b.final_val!)[0]!;
  const mom = G.momentum.filter((r) => r.diverged_at === null).sort((a, b) => a.final_val! - b.final_val!)[0]!;
  const [k, setK] = useState(String(G.optim.findIndex((r) => r.lr === 0.003)));
  const adam = G.optim[Number(k)]!;
  return (
    <Panel title="SGD, momentum and Adam on the same tiny GPT (real runs)">
      <Segmented label="Adam learning rate" value={k} options={G.optim.map((r, i) => ({ value: String(i), label: String(r.lr) }))} onChange={setK} />
      <LossChart
        label="Training loss for the best SGD, best momentum and Adam runs"
        xMax={RUNS.steps}
        yMin={1.2}
        yMax={3.6}
        series={[
          { label: `best SGD (lr ${sgd.lr})`, points: curve(sgd), color: PALETTE[0]!, dashed: true },
          { label: `best momentum (lr ${mom.lr})`, points: curve(mom), color: PALETTE[2]!, dashed: true },
          { label: `Adam lr ${adam.lr}`, points: points(adam), color: PALETTE[1]!, diverged: adam.diverged_at !== null },
        ]}
      />
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="best SGD" value={String(sgd.final_val)} sub="validation loss" />
        <Stat label="best momentum" value={String(mom.final_val)} sub="validation loss" />
        <Stat label={`Adam ${adam.lr}`} value={adam.final_val === null ? "diverged" : String(adam.final_val)} tone="good" sub="validation loss" />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        After {RUNS.steps} steps: Adam at lr {adam.lr} reaches {adam.final_val ?? "nothing (diverged)"}, against {sgd.final_val} for the best plain SGD and {mom.final_val} with momentum.
      </p>
      <p className="mt-1 text-xs text-slate-400">The SGD and momentum curves are the best of their own learning-rate sweeps (step 3). Each optimiser needs its own learning rate: Adam&apos;s good range is hundreds of times smaller than SGD&apos;s.</p>
    </Panel>
  );
}

/** Lab: AdamW's decoupled decay vs Adam with L2 in the loss (real runs). */
export function WeightDecayLab() {
  const runs = G.decay;
  const [k, setK] = useState("1");
  const r = runs[Number(k)]!;
  const maxNorm = Math.max(...runs.flatMap((x) => x.weight_norm.map((w) => w.norm)));
  return (
    <Panel title="Weight decay: AdamW vs Adam + L2 (real runs, lr 0.003)">
      <Segmented label="Run" value={k} options={runs.map((x, i) => ({ value: String(i), label: x.name }))} onChange={setK} />
      <LossChart
        label="Total weight norm against step"
        xMax={RUNS.steps}
        yMin={0}
        yMax={Math.ceil(maxNorm / 10) * 10}
        xLabel="step (weight norm)"
        series={runs.map((x, i) => ({ label: x.name, points: x.weight_norm.map((w) => [w.step, w.norm] as [number, number]), color: PALETTE[i]!, dim: i !== Number(k) }))}
      />
      <div className="mt-2 grid grid-cols-2 gap-2">
        <Stat label="validation loss" value={String(r.final_val)} />
        <Stat label="weight norm at the end" value={String(r.weight_norm[r.weight_norm.length - 1]!.norm)} />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {r.name}: validation loss {r.final_val}, weight norm {r.weight_norm[0]!.norm} → {r.weight_norm[r.weight_norm.length - 1]!.norm}.
      </p>
      <p className="mt-1 text-xs text-slate-400">The norm counts every parameter, LayerNorm gains and biases included (PyTorch&apos;s AdamW decays every parameter you give it; LLM training usually exempts gains and biases).</p>
    </Panel>
  );
}

/** Learning rate at a 0-based step: linear warm-up, then cosine to 10% (the recorder's schedule). */
export function lrAt(step: number, peak: number, warmup: number, cosine: boolean, total: number): number {
  if (warmup && step < warmup) return (peak * (step + 1)) / warmup;
  if (!cosine) return peak;
  const t = (step - warmup) / Math.max(1, total - warmup);
  return peak * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * t)));
}

/** Lab: warm-up and cosine decay at a normal and a high learning rate (real runs). */
export function ScheduleLab() {
  const peaks = [...new Set(G.schedule.map((r) => r.lr))];
  const [peak, setPeak] = useState(String(peaks[peaks.length - 1]));
  const runs = G.schedule.filter((r) => r.lr === Number(peak));
  const lrCurve = (r: Run): [number, number][] => Array.from({ length: 61 }, (_, i) => Math.round((i / 60) * (RUNS.steps - 1))).map((s) => [s + 1, lrAt(s, r.lr, r.warmup, r.cosine, RUNS.steps) / r.lr]);
  return (
    <Panel title="Warm-up and cosine decay (real runs, Adam)">
      <Segmented label="Peak learning rate" value={peak} options={peaks.map((p) => ({ value: String(p), label: String(p) }))} onChange={setPeak} />
      <LossChart label="Learning rate as a fraction of the peak" xMax={RUNS.steps} yMin={0} yMax={1} xLabel="step (lr ÷ peak)" series={runs.map((r, i) => ({ label: r.name, points: lrCurve(r), color: PALETTE[i]! }))} />
      <LossChart label="Training loss for each schedule" xMax={RUNS.steps} yMin={1.2} yMax={3.6} series={runs.map((r, i) => ({ label: r.name, points: points(r), color: PALETTE[i]!, diverged: r.diverged_at !== null }))} />
      <table className="mt-2 w-full text-left text-xs">
        <caption className="sr-only">Results per schedule</caption>
        <tbody className="font-mono">
          {runs.map((r) => (
            <tr key={r.name} className="border-t border-slate-800 text-slate-300">
              <td className="py-0.5 font-sans">{r.name}</td>
              <td className="py-0.5 text-right">grad-norm peak (steps 1–25) {r.log[0]?.grad_norm ?? "—"}</td>
              <td className="py-0.5 text-right">{r.diverged_at !== null ? `diverged at ${r.diverged_at + 1}` : `val ${r.final_val}`}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p role="status" className="mt-2 text-sm text-slate-100">
        Peak {peak}: {runs.map((r) => `${r.warmup ? "warm-up" : "no warm-up"}${r.cosine ? " + cosine" : ""} ${r.diverged_at !== null ? "diverged" : r.final_val}`).join("; ")}.
      </p>
    </Panel>
  );
}
