/** Concept labs for Module 05, step 2 (gradients and backpropagation). GPT-2 numbers are real; toy networks are labelled. */
import { useState } from "react";
import { Bar, Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { TRAIN, fmt, show } from "../../data/training";

const G = TRAIN.grad_at_logits;
const P0 = G.rows.find((r) => r.y === 1)!.p;

/* ------------------------------------------------------------------ a slope */

/** Loss when the target logit is moved by w (all other logits fixed): exact, from GPT-2's real p. */
export const lossAt = (w: number, p0 = P0) => -Math.log((p0 * Math.exp(w)) / (1 - p0 + p0 * Math.exp(w)));
export const slopeAt = (w: number, p0 = P0) => (p0 * Math.exp(w)) / (1 - p0 + p0 * Math.exp(w)) - 1;

const SW = 300;
const SH = 140;
const WMIN = -3;
const WMAX = 6;
const sx = (w: number) => 24 + ((w - WMIN) / (WMAX - WMIN)) * (SW - 32);
const sy = (l: number) => 8 + (1 - l / 5) * (SH - 24);

/** Lab: GPT-2's loss at " fortune" as one logit moves; the slope there, exact and by finite difference. */
export function SlopeLab() {
  const [w, setW] = useState(0);
  const [h, setH] = useState("0.1");
  const step = Number(h);
  const exact = slopeAt(w);
  const fd = (lossAt(w + step) - lossAt(w - step)) / (2 * step);
  const curve = Array.from({ length: 91 }, (_, k) => WMIN + (k * (WMAX - WMIN)) / 90).map((v) => `${sx(v).toFixed(1)},${sy(lossAt(v)).toFixed(1)}`).join(" ");
  const L = lossAt(w);
  const t1 = w - 1.2;
  const t2 = w + 1.2;
  return (
    <Panel title={`One weight, one slope: the logit of ${show(G.target)}`}>
      <Slider label="Change to the logit" value={w} min={WMIN} max={WMAX} step={0.1} onChange={setW} format={(v) => (v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1))} />
      <svg viewBox={`0 0 ${SW} ${SH}`} className="mt-2 w-full" role="img" aria-label="Loss against the change to the logit, with the tangent">
        <polyline points={curve} fill="none" stroke="var(--color-slate-400)" strokeWidth={1.5} />
        <line x1={sx(t1)} y1={sy(L + exact * (t1 - w))} x2={sx(t2)} y2={sy(L + exact * (t2 - w))} stroke="var(--color-amber-400)" strokeWidth={2} />
        <circle cx={sx(w)} cy={sy(L)} r={4} fill="var(--color-sky-300)" />
        {[-2, 0, 2, 4, 6].map((v) => (
          <text key={v} x={sx(v)} y={SH - 2} fontSize={9} textAnchor="middle" fill="var(--color-slate-500)">{v > 0 ? `+${v}` : v}</text>
        ))}
        {[0, 2, 4].map((v) => (
          <text key={v} x={2} y={sy(v) + 3} fontSize={9} fill="var(--color-slate-500)">{v}</text>
        ))}
      </svg>
      <div className="mt-2 grid gap-3 sm:grid-cols-2">
        <Segmented label="Finite-difference step h" value={h} options={["1", "0.1", "0.001"].map((v) => ({ value: v, label: v }))} onChange={setH} />
        <div className="grid grid-cols-2 gap-2">
          <Stat label="loss" value={L.toFixed(3)} />
          <Stat label="slope" value={exact.toFixed(4)} tone="warn" />
        </div>
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        At {w >= 0 ? "+" : ""}{w.toFixed(1)}: loss {L.toFixed(3)}, slope {exact.toFixed(4)} exactly, {fd.toFixed(4)} by finite difference with h = {h}.
      </p>
      <p className="mt-1 text-xs text-slate-400">
        Starting point: GPT-2 gave {show(G.target)} p = {P0} after &quot;{G.context.slice(-28)}&quot;. Curve computed in the page from that real p; the slope is always p − 1, so it flattens as the model grows sure.
      </p>
    </Panel>
  );
}

/* ------------------------------------------------------------------ the chain rule */

const X = 1.5;
const T = 0.5;
const B = -0.2;

/** z = w·x + b, a = tanh z, L = (a − t)²: forward values and backward slopes for a given w. */
export function chain(w: number) {
  const z = w * X + B;
  const a = Math.tanh(z);
  const L = (a - T) ** 2;
  const dLda = 2 * (a - T);
  const dadz = 1 - a * a;
  const dzdw = X;
  return { z, a, L, dLda, dadz, dzdw, dLdz: dLda * dadz, dLdw: dLda * dadz * dzdw };
}

/** Lab: forward through a three-node graph, then backward, multiplying local slopes. Toy values. */
export function ChainLab() {
  const [w, setW] = useState(0.8);
  const [phase, setPhase] = useState<"forward" | "backward">("forward");
  const c = chain(w);
  const fd = (chain(w + 1e-5).L - chain(w - 1e-5).L) / 2e-5;
  const nodes = [
    { name: "z = w·x + b", value: c.z, local: `∂z/∂w = x = ${c.dzdw}`, grad: c.dLdw, gradName: "∂L/∂w" },
    { name: "a = tanh(z)", value: c.a, local: `∂a/∂z = 1 − a² = ${c.dadz.toFixed(4)}`, grad: c.dLdz, gradName: "∂L/∂z" },
    { name: "L = (a − t)²", value: c.L, local: `∂L/∂a = 2(a − t) = ${c.dLda.toFixed(4)}`, grad: c.dLda, gradName: "∂L/∂a" },
  ];
  return (
    <Panel title="The chain rule on a three-step graph (toy values: x = 1.5, b = −0.2, target t = 0.5)">
      <div className="grid gap-3 sm:grid-cols-2">
        <Slider label="Weight w" value={w} min={-2} max={2} step={0.1} onChange={setW} format={(v) => v.toFixed(1)} />
        <Segmented label="Pass" value={phase} options={[{ value: "forward", label: "forward" }, { value: "backward", label: "backward" }]} onChange={setPhase} />
      </div>
      <ol className="mt-3 space-y-1.5 text-sm">
        {(phase === "forward" ? nodes : [...nodes].reverse()).map((n) => (
          <li key={n.name} className="rounded border border-slate-800 bg-slate-950/60 px-2 py-1 font-mono text-xs">
            <span className="text-slate-200">{n.name}</span>
            {phase === "forward" ? (
              <span className="float-right text-sky-200">= {n.value.toFixed(4)}</span>
            ) : (
              <span className="float-right text-amber-200">
                {n.local} → {n.gradName} = {n.grad.toFixed(4)}
              </span>
            )}
          </li>
        ))}
      </ol>
      <p role="status" className="mt-2 text-sm text-slate-100">
        ∂L/∂w = {c.dLda.toFixed(4)} × {c.dadz.toFixed(4)} × {c.dzdw} = {c.dLdw.toFixed(4)} (finite difference: {fd.toFixed(4)}).
      </p>
      <p className="mt-1 text-xs text-slate-400">The backward pass starts at the loss and multiplies one local slope per step. Each gradient is reused by the step below it, which is what makes backprop cheap.</p>
    </Panel>
  );
}

/* ------------------------------------------------------------------ p − y on GPT-2 */

/** Lab: GPT-2's real autograd gradient at the logits equals softmax − one-hot. */
export function PMinusYLab() {
  const [lr, setLr] = useState(1);
  const target = G.rows.find((r) => r.y === 1)!;
  return (
    <Panel title={`Gradient at GPT-2's logits, predicting ${show(G.target)} (real autograd)`}>
      <Slider label="Step size η (on the logits)" value={lr} min={0.1} max={5} step={0.1} onChange={setLr} format={(v) => v.toFixed(1)} />
      <table className="mt-3 w-full text-left text-xs">
        <caption className="sr-only">p, y, p − y and autograd</caption>
        <thead className="text-slate-500">
          <tr>
            <th className="font-normal">token</th>
            <th className="text-right font-normal">p</th>
            <th className="text-right font-normal">y</th>
            <th className="text-right font-normal">autograd ∂L/∂z</th>
            <th className="text-right font-normal">change −η·g</th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {G.rows.map((r) => (
            <tr key={r.token} className={`border-t border-slate-800 ${r.y ? "text-amber-200" : "text-slate-300"}`}>
              <td className="py-0.5">{show(r.token)}</td>
              <td className="py-0.5 text-right">{r.p.toFixed(4)}</td>
              <td className="py-0.5 text-right">{r.y}</td>
              <td className="py-0.5 text-right">{r.autograd.toFixed(4)}</td>
              <td className={`py-0.5 text-right ${r.y ? "text-emerald-300" : "text-rose-300"}`}>{(-lr * r.autograd) >= 0 ? "+" : ""}{(-lr * r.autograd).toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-3 space-y-1">
        {G.rows.map((r) => (
          <Bar key={r.token} label={show(r.token)} value={Math.abs(r.autograd)} max={1} display={r.autograd.toFixed(3)} color={r.y ? "var(--color-emerald-400)" : "var(--color-rose-400)"} />
        ))}
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {show(target.token)}: p = {target.p.toFixed(4)}, autograd {target.autograd.toFixed(6)} = p − 1. Largest gap between autograd and p − y over all {fmt(G.vocab)} logits: {G.max_abs_diff}.
      </p>
      <p className="mt-1 text-xs text-slate-400">The gradients add up to {G.grad_sum} (zero, up to rounding): the push up on the right token equals the total push down on the rest. A step raises the right logit and lowers each wrong one in proportion to its probability.</p>
    </Panel>
  );
}

/* ------------------------------------------------------------------ backprop through a small network, and a gradient check */

/** A 2 → 3 → 2 network with toy weights. */
const NET = {
  x: [1.0, -0.5],
  y: 1,
  W1: [[0.4, -0.6, 0.2], [0.3, 0.8, -0.5]],
  b1: [0.1, 0.0, -0.1],
  W2: [[0.7, -0.4], [-0.3, 0.6], [0.5, 0.2]],
  b2: [0.0, 0.1],
};
type Net = typeof NET;

function forward(n: Net) {
  const h = [0, 1, 2].map((j) => Math.tanh(n.x[0]! * n.W1[0]![j]! + n.x[1]! * n.W1[1]![j]! + n.b1[j]!));
  const z = [0, 1].map((k) => h.reduce((s, hj, j) => s + hj * n.W2[j]![k]!, n.b2[k]!));
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const p = e.map((v) => v / (e[0]! + e[1]!));
  return { h, z, p, L: -Math.log(p[n.y]!) };
}

/** Backward pass by hand. `forgetTanh` drops tanh's local slope: the classic bug a gradient check catches. */
export function backward(n: Net, forgetTanh = false) {
  const f = forward(n);
  const dz = f.p.map((v, k) => v - (k === n.y ? 1 : 0));
  const dW2 = f.h.map((hj) => dz.map((d) => hj * d));
  const dh = [0, 1, 2].map((j) => dz.reduce((s, d, k) => s + d * n.W2[j]![k]!, 0));
  const da = dh.map((v, j) => (forgetTanh ? v : v * (1 - f.h[j]! ** 2)));
  const dW1 = n.x.map((xi) => da.map((d) => xi * d));
  return { f, dz, dW2, db2: dz, dW1, db1: da };
}

/** Largest |backprop − central finite difference| over all 17 weights and biases. */
export function gradCheck(forgetTanh = false): number {
  const g = backward(NET, forgetTanh);
  const flat: [keyof Net, number, number | null, number][] = [];
  NET.W1.forEach((row, i) => row.forEach((_, j) => flat.push(["W1", i, j, g.dW1[i]![j]!])));
  NET.b1.forEach((_, j) => flat.push(["b1", j, null, g.db1[j]!]));
  NET.W2.forEach((row, i) => row.forEach((_, j) => flat.push(["W2", i, j, g.dW2[i]![j]!])));
  NET.b2.forEach((_, j) => flat.push(["b2", j, null, g.db2[j]!]));
  let worst = 0;
  for (const [key, i, j, analytic] of flat) {
    const bump = (d: number) => {
      const n = structuredClone(NET);
      if (j === null) (n[key] as number[])[i]! += d;
      else (n[key] as number[][])[i]![j]! += d;
      return forward(n).L;
    };
    const numeric = (bump(1e-5) - bump(-1e-5)) / 2e-5;
    worst = Math.max(worst, Math.abs(numeric - analytic));
  }
  return worst;
}

const Mat = ({ m, label }: { m: number[][]; label: string }) => (
  <div>
    <div className="text-[11px] uppercase tracking-wider text-slate-500">{label}</div>
    <table className="font-mono text-xs text-slate-200">
      <tbody>
        {m.map((row, i) => (
          <tr key={i}>
            {row.map((v, j) => (
              <td key={j} className="px-1 text-right">{v.toFixed(3)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);

/** Lab: forward and backward through a 2 → 3 → 2 network, checked against finite differences; then GPT-2's real backward pass. */
export function BackpropNetLab() {
  const [bug, setBug] = useState(false);
  const g = backward(NET, bug);
  const worst = gradCheck(bug);
  const ok = worst < 1e-7;
  const bw = TRAIN.backward;
  return (
    <Panel title="Backprop through a small network (toy weights), then through GPT-2 (real)">
      <Toggle label="Forget tanh's slope in the backward pass" checked={bug} onChange={setBug} description="a classic hand-written-gradient bug" />
      <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label="loss" value={g.f.L.toFixed(4)} />
        <Stat label="p(right class)" value={g.f.p[NET.y]!.toFixed(4)} />
        <Mat m={g.dW1} label="∂L/∂W1 (2 × 3)" />
        <Mat m={g.dW2} label="∂L/∂W2 (3 × 2)" />
      </div>
      <p role="status" className={`mt-2 text-sm ${ok ? "text-emerald-200" : "text-rose-200"}`}>
        Gradient check over all 17 weights: largest difference {worst.toExponential(1)}, {ok ? "backprop is right." : "the backward pass has a bug."}
      </p>
      <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3">
        <Stat label="GPT-2 params with a gradient" value={fmt(bw.params_with_grad)} sub={`of ${fmt(bw.params)}`} />
        <Stat label="forward" value={`${bw.forward_ms} ms`} />
        <Stat label="backward" value={`${bw.backward_ms} ms`} sub={`${(bw.backward_ms / bw.forward_ms).toFixed(1)}× forward`} tone="warn" />
      </div>
      <p className="mt-1 text-xs text-slate-400">
        GPT-2 small, one backward pass over {bw.tokens} tokens of the book on {bw.cpu_threads} CPU threads (median of 5; real but machine-dependent). Every one of its {bw.tensors} weight tensors gets a gradient from a single loss.
      </p>
    </Panel>
  );
}
