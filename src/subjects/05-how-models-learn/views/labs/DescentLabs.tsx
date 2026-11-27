/** Concept labs for Module 05, step 3 (gradient descent). The ravine is a labelled toy; every run is real. */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { RUNS, type Run } from "../../data/runs";
import { LossChart, PALETTE } from "./LossChart";
import { CURV, START, STABLE_LR, descend, ravineLoss, stepsToConverge } from "./ravine";

const VW = 300;
const VH = 150;
const sx = (w: number) => VW / 2 + (w / 5) * (VW / 2 - 8);
const sy = (w: number) => VH / 2 - (w / 1.6) * (VH / 2 - 8);

/** Contours of the toy ravine and a descent path on it. */
function Ravine({ path }: { path: number[][] }) {
  const levels = [0.05, 0.3, 1, 2.5, 5, 9];
  return (
    <svg viewBox={`0 0 ${VW} ${VH}`} className="mt-2 w-full" role="img" aria-label="Contours of the toy loss and the path gradient descent takes">
      {levels.map((c) => (
        <ellipse key={c} cx={sx(0)} cy={sy(0)} rx={sx(Math.sqrt((2 * c) / CURV[0])) - sx(0)} ry={sy(0) - sy(Math.sqrt((2 * c) / CURV[1]))} fill="none" stroke="var(--color-slate-700)" strokeWidth={0.8} />
      ))}
      <polyline points={path.map(([a, b]) => `${sx(Math.max(-6, Math.min(6, a!))).toFixed(1)},${sy(Math.max(-2, Math.min(2, b!))).toFixed(1)}`).join(" ")} fill="none" stroke="var(--color-amber-400)" strokeWidth={1.5} />
      {path.slice(0, 40).map(([a, b], k) => (
        <circle key={k} cx={sx(Math.max(-6, Math.min(6, a!)))} cy={sy(Math.max(-2, Math.min(2, b!)))} r={k === 0 ? 3.5 : 1.8} fill={k === 0 ? "var(--color-sky-300)" : "var(--color-amber-300)"} />
      ))}
      <circle cx={sx(0)} cy={sy(0)} r={3} fill="var(--color-emerald-400)" />
    </svg>
  );
}

/** Lab: gradient descent down a toy ravine; the stable limit is 2 / 20 = 0.1. */
export function DescentLab() {
  const [lr, setLr] = useState(0.05);
  const [steps, setSteps] = useState(20);
  const path = descend(lr, 0, steps);
  const end = path[path.length - 1]!;
  const loss = ravineLoss(end);
  const conv = stepsToConverge(lr, 0);
  return (
    <Panel title="Gradient descent on a toy ravine: L = ½(w₁² + 20·w₂²)">
      <div className="grid gap-3 sm:grid-cols-2">
        <Slider label="Learning rate η" value={lr} min={0.005} max={0.12} step={0.005} onChange={setLr} format={(v) => v.toFixed(3)} />
        <Slider label="Steps" value={steps} min={1} max={100} onChange={setSteps} />
      </div>
      <Ravine path={path} />
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="loss now" value={loss < 1e6 ? loss.toPrecision(3) : "∞"} tone={loss < 0.01 ? "good" : loss > ravineLoss(START) ? "bad" : "warn"} />
        <Stat label="stable below" value={STABLE_LR.toFixed(3)} sub="2 / steepest curvature" />
        <Stat label="steps to 10⁻⁶" value={conv === null ? "never" : String(conv)} />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        η = {lr.toFixed(3)}: after {steps} steps the loss is {loss < 1e6 ? loss.toPrecision(3) : "beyond 10⁶"}; {conv === null ? (lr >= STABLE_LR ? "it diverges, because the steep direction overshoots more on every step." : "it doesn't reach 10⁻⁶ within 2,000 steps.") : `it reaches 10⁻⁶ in ${conv} steps.`}
      </p>
      <p className="mt-1 text-xs text-slate-400">A toy surface, computed exactly in the page. Real losses have millions of directions, but the same rule holds: the steepest one sets the largest stable learning rate, and the shallow ones set how long training takes.</p>
    </Panel>
  );
}

const G = RUNS.groups;
const curve = (r: Run) => r.log.filter((l) => l.loss !== null).map((l) => [l.step, l.loss!] as [number, number]);
/** A diverged run has no 25-step averages: draw its first per-step losses instead, up to the blow-up. */
const points = (r: Run): [number, number][] => (r.diverged_at !== null ? r.first.filter((f) => f.loss !== null).map((f) => [f.step, f.loss!]) : curve(r));

/** Lab: plain SGD on the real tiny GPT at six learning rates. */
export function LrSweepLab() {
  const runs = G.sgd_lr;
  const [sel, setSel] = useState(String(runs.findIndex((r) => r.lr === 1)));
  const r = runs[Number(sel)]!;
  return (
    <Panel title={`Plain SGD on a tiny GPT (${RUNS.model.params.toLocaleString("en-US")} parameters), six learning rates`}>
      <Segmented label="Learning rate" value={sel} options={runs.map((x, i) => ({ value: String(i), label: String(x.lr) }))} onChange={setSel} />
      <LossChart
        label="Training loss against step for six learning rates"
        xMax={RUNS.steps}
        yMin={1.5}
        yMax={5.5}
        series={runs.filter((x) => x.diverged_at === null).map((x, i) => ({ label: `lr ${x.lr}`, points: curve(x), color: PALETTE[i]!, dim: x !== r }))}
      />
      {r.diverged_at !== null && (
        <table className="mt-2 w-full text-left text-xs">
          <caption className="mb-1 text-left text-slate-400">lr {r.lr}, step by step until it blew up</caption>
          <thead className="text-slate-500">
            <tr>
              <th className="font-normal">step</th>
              <th className="text-right font-normal">loss</th>
              <th className="text-right font-normal">gradient norm</th>
            </tr>
          </thead>
          <tbody className="font-mono text-slate-200">
            {r.first.slice(0, r.diverged_at + 1).map((f) => (
              <tr key={f.step} className="border-t border-slate-800">
                <td className="py-0.5">{f.step}</td>
                <td className="py-0.5 text-right text-rose-200">{f.loss ?? "overflow"}</td>
                <td className="py-0.5 text-right">{f.grad_norm ?? "overflow"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p role="status" className="mt-2 text-sm text-slate-100">
        lr {r.lr}: {r.diverged_at !== null ? `diverged: the loss went from ${r.first[0]!.loss} to ${r.first[r.diverged_at]!.loss} by step ${r.diverged_at + 1}.` : `validation loss ${r.final_val} after ${RUNS.steps} steps.`}
      </p>
      <p className="mt-1 text-xs text-slate-400">
        Real runs: same starting weights and the same batches of {RUNS.batch} × {RUNS.model.context} characters, only the learning rate differs. Training loss averaged over {RUNS.log_every} steps; validation on the last 10% of the book. A uniform guess over the {RUNS.vocab} characters scores {RUNS.uniform_loss}.
      </p>
    </Panel>
  );
}

/** Lab: how well does a mini-batch gradient point the same way as a 2,048-sequence gradient? (real) */
export function BatchNoiseLab() {
  const [when, setWhen] = useState("0");
  const n = G.noise[Number(when)]!;
  const [b, setB] = useState(2);
  const row = n.rows[b]!;
  return (
    <Panel title="How noisy is a mini-batch gradient? (real, tiny GPT)">
      <Segmented label="When" value={when} options={G.noise.map((x, i) => ({ value: String(i), label: x.when }))} onChange={setWhen} />
      <div className="mt-2">
        <Slider label="Batch size (sequences of 64 characters)" value={b} min={0} max={n.rows.length - 1} onChange={setB} format={(i) => String(n.rows[i]!.batch)} />
      </div>
      <div className="mt-3 space-y-1">
        {n.rows.map((x, i) => (
          <div key={x.batch} className={`flex items-center gap-2 text-xs ${i === b ? "" : "opacity-40"}`}>
            <span className="w-14 font-mono text-slate-300">B = {x.batch}</span>
            <span className="relative h-3 flex-1 rounded bg-slate-800">
              <span className="absolute inset-y-0 left-0 rounded bg-emerald-400" style={{ width: `${Math.max(0, x.cosine) * 100}%` }} />
            </span>
            <span className="w-12 text-right font-mono text-slate-400">{x.cosine.toFixed(3)}</span>
          </div>
        ))}
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {n.when}, batch {row.batch}: cosine {row.cosine.toFixed(3)} with the 2,048-sequence gradient; the error is {(100 * row.rel_error).toFixed(0)}% of its length.
      </p>
      <p className="mt-1 text-xs text-slate-400">Averaged over 20 random batches. Cosine 1 means the same direction. Quadrupling the batch roughly halves the noise, at four times the cost per step.</p>
    </Panel>
  );
}

/** Lab: momentum on the toy ravine, and on the real tiny GPT. */
export function MomentumLab() {
  const [beta, setBeta] = useState(true);
  const [lr, setLr] = useState(0.02);
  const plain = stepsToConverge(lr, 0);
  const mom = stepsToConverge(lr, 0.9);
  const path = descend(lr, beta ? 0.9 : 0, 60);
  const real = G.momentum;
  const base = G.sgd_lr.filter((r) => [0.1, 0.3].includes(r.lr));
  return (
    <Panel title="Momentum: keep some of the last step">
      <div className="grid gap-3 sm:grid-cols-2">
        <Toggle label="Momentum 0.9" checked={beta} onChange={setBeta} description="v ← 0.9·v + g;  w ← w − η·v" />
        <Slider label="Learning rate η" value={lr} min={0.005} max={0.05} step={0.005} onChange={setLr} format={(v) => v.toFixed(3)} />
      </div>
      <Ravine path={path} />
      <p role="status" className="mt-2 text-sm text-slate-100">
        Toy ravine, η = {lr.toFixed(3)}: plain descent reaches 10⁻⁶ in {plain ?? "more than 2,000"} steps, momentum 0.9 in {mom ?? "more than 2,000"}.
      </p>
      <LossChart
        label="Real tiny-GPT runs with and without momentum"
        xMax={RUNS.steps}
        yMin={1.4}
        yMax={3.4}
        series={[
          ...base.map((r, i) => ({ label: `SGD lr ${r.lr}`, points: curve(r), color: PALETTE[i]!, dashed: true })),
          ...real.filter((r) => [0.1, 0.3].includes(r.lr)).map((r, i) => ({ label: `lr ${r.lr} + momentum 0.9`, points: points(r), color: PALETTE[i]!, diverged: r.diverged_at !== null })),
        ]}
      />
      <p className="mt-1 text-xs text-slate-400">Bottom: real runs, same weights and batches. With PyTorch&apos;s momentum a steady gradient moves the weights about η / (1 − β) = 10η per step. Momentum at lr 0.3 reaches {G.momentum.find((r) => r.lr === 0.3)?.final_val}, better than any plain-SGD run (best {Math.min(...G.sgd_lr.filter((r) => r.final_val !== null).map((r) => r.final_val!))}).</p>
    </Panel>
  );
}
