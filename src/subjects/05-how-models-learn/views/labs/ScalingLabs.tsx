/** Concept labs for Module 05, step 7 (scaling laws). The sweep is real; published numbers are checked against their papers. */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { BUDGETS, FITS, PUBLISHED, SCALING, fitLoss, fitOptimal, frontierFit, isoflopMinimum } from "../../data/scaling";
import { LossChart, PALETTE } from "./LossChart";

const SUP: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };

/** 3.8 × 10²⁵ */
export function sci(v: number, digits = 2): string {
  const e = Math.floor(Math.log10(v));
  const m = v / 10 ** e;
  const ms = Number(m.toPrecision(digits));
  if (ms === 10) return sci(10 ** (e + 1), digits);
  return `${ms} × 10${String(e).split("").map((c) => SUP[c]).join("")}`;
}

/** 8.03B, 115K, 15T */
export function si(v: number, digits = 3): string {
  const units: [number, string][] = [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "K"]];
  for (const [u, s] of units) if (v >= u) return `${Number((v / u).toPrecision(digits))}${s}`;
  return String(Math.round(v));
}

const fmt = (n: number) => Math.round(n).toLocaleString("en-US");
const logFmt = (v: number) => si(10 ** v, 2);

/** Llama 3 405B pre-training, Table 4 of the Llama 3 paper: 16,384 H100s at 400 TFLOPs each (41% MFU). */
const H100_CLUSTER = { gpus: 16384, flopsPerGpu: 400e12 };
/** Our CPU's real throughput: the sweep's largest model at its largest budget, by 6·N·D over its wall time. */
const TOP = BUDGETS[BUDGETS.length - 1]!;
const BIGGEST = SCALING.runs.filter((r) => r.budget === TOP).reduce((a, r) => (r.params > a.params ? r : a));
const CPU_FLOPS = BIGGEST.flops / BIGGEST.seconds;

const PRESETS = [...PUBLISHED.map((p) => ({ name: p.name, N: p.params, D: p.tokens })), { name: "our largest model", N: BIGGEST.params, D: BIGGEST.tokens }];

/** Lab: training compute is about 6 FLOPs per parameter per token. */
export function ComputeLab() {
  const [logN, setLogN] = useState(Math.log10(70e9));
  const [logD, setLogD] = useState(Math.log10(1.4e12));
  const N = 10 ** logN;
  const D = 10 ** logD;
  const C = 6 * N * D;
  const days = C / (H100_CLUSTER.gpus * H100_CLUSTER.flopsPerGpu) / 86400;
  const cpuYears = C / CPU_FLOPS / 86400 / 365;
  const preset = PRESETS.find((p) => Math.abs(Math.log10(p.N) - logN) < 1e-9 && Math.abs(Math.log10(p.D) - logD) < 1e-9);
  return (
    <Panel title="Training compute ≈ 6 × parameters × tokens">
      <Segmented
        label="Start from"
        value={preset?.name ?? ""}
        options={PRESETS.map((p) => ({ value: p.name, label: p.name }))}
        onChange={(v) => {
          const p = PRESETS.find((x) => x.name === v)!;
          setLogN(Math.log10(p.N));
          setLogD(Math.log10(p.D));
        }}
      />
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <Slider label="Parameters" value={logN} min={3} max={12} step={0.01} onChange={setLogN} format={(v) => si(10 ** v)} />
        <Slider label="Training tokens" value={logD} min={5} max={14} step={0.01} onChange={setLogD} format={(v) => si(10 ** v)} />
      </div>
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="training FLOPs" value={sci(C)} tone="good" />
        <Stat label="tokens per parameter" value={fmt(D / N)} tone={D / N >= 15 && D / N <= 25 ? "good" : "neutral"} sub="Chinchilla: 20" />
        <Stat label="days on 16,384 H100s" value={days < 0.01 ? "< 0.01" : Number(days.toPrecision(3)).toLocaleString("en-US")} sub="at 400 TFLOPs each" />
        <Stat label="years on our CPU" value={cpuYears < 0.001 ? "< 0.001" : Number(cpuYears.toPrecision(3)).toLocaleString("en-US")} sub={`${sci(CPU_FLOPS)} FLOP/s`} />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {si(N)} parameters × {si(D)} tokens × 6 = {sci(C)} FLOPs, {fmt(D / N)} tokens per parameter.
      </p>
      <p className="mt-1 text-xs text-slate-400">
        Cluster speed from the Llama 3 paper (Table 4: 400 TFLOPs per GPU, 41% of peak). CPU speed measured on our own sweep: its largest model did {sci(BIGGEST.flops)} FLOPs in {BIGGEST.seconds} s.
      </p>
    </Panel>
  );
}

/** Lab: IsoFLOP curves from our real sweep: at a fixed compute budget, the loss is U-shaped in model size. */
export function IsoflopLab() {
  const [k, setK] = useState(String(BUDGETS.length - 2));
  const C = BUDGETS[Number(k)]!;
  const rs = SCALING.runs.filter((r) => r.budget === C);
  const best = rs.reduce((a, r) => (r.val < a.val ? r : a), rs[0]!);
  const m = isoflopMinimum(C);
  const xs = SCALING.runs.map((r) => Math.log10(r.params));
  const xMin = Math.floor(Math.min(...xs) * 2) / 2;
  const xMax = Math.ceil(Math.max(...xs) * 2) / 2;
  const lo = Math.log10(rs[0]!.params);
  const hi = Math.log10(rs[rs.length - 1]!.params);
  const parabola: [number, number][] = Array.from({ length: 41 }, (_, i) => {
    const x = lo + ((hi - lo) * i) / 40;
    return [x, m.coef[0] + m.coef[1] * x + m.coef[2] * x * x];
  });
  return (
    <Panel title="IsoFLOP curves: one compute budget, several model sizes (real runs)">
      <Segmented label="Compute budget" value={k} options={BUDGETS.map((b, i) => ({ value: String(i), label: sci(b, 1) }))} onChange={setK} />
      <LossChart
        label="Final validation loss against model size, one curve per compute budget"
        xMin={xMin}
        xMax={xMax}
        yMin={1.0}
        yMax={2.6}
        xLabel="parameters (log scale)"
        xFormat={logFmt}
        series={[
          ...BUDGETS.map((b, i) => ({
            label: `${sci(b, 1)} FLOPs`,
            points: SCALING.runs.filter((r) => r.budget === b).map((r) => [Math.log10(r.params), r.val] as [number, number]),
            color: PALETTE[i % PALETTE.length]!,
            dots: true,
            dim: i !== Number(k),
          })),
          { label: "parabola fit", points: parabola, color: "var(--color-slate-300)", dashed: true },
        ]}
      />
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="best measured size" value={si(best.params)} sub={`validation ${best.val}`} tone="good" />
        <Stat label="its training characters" value={si(best.tokens)} sub={`${best.epochs} passes over the data`} />
        <Stat label="parabola minimum" value={si(m.N)} sub={`${fmt(m.D / m.N)} characters per parameter`} />
        <Stat label="runs at this budget" value={String(rs.length)} />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {sci(C, 1)} FLOPs: best measured model {fmt(best.params)} parameters on {fmt(best.tokens)} characters (validation {best.val}); the parabola puts the optimum at {si(m.N)} parameters.
      </p>
      <p className="mt-1 text-xs text-slate-400">
        Every point is a full training run with its own warm-up and cosine schedule ending at D = C / (6N). Too small a model can&apos;t use the data; too big a model gets too few steps.
      </p>
    </Panel>
  );
}

/** Lab: the compute-optimal frontier: how the best model size grows with compute. */
export function FrontierLab() {
  const { a, b0 } = frontierFit();
  const pts = BUDGETS.map((c) => [Math.log10(c), isoflopMinimum(c).logN] as [number, number]);
  const x0 = pts[0]![0];
  const x1 = pts[pts.length - 1]![0];
  const mid = (x0 + x1) / 2;
  const yMid = b0 + a * mid;
  const line = (slope: number): [number, number][] => [x0, x1].map((x) => [x, yMid + slope * (x - mid)] as [number, number]);
  const ys = [...pts.map((p) => p[1]), ...line(0.73).map((p) => p[1]), ...line(0.5).map((p) => p[1])];
  const ratios = BUDGETS.map((c) => {
    const m = isoflopMinimum(c);
    return m.D / m.N;
  });
  return (
    <Panel title="The compute-optimal frontier: best model size against compute">
      <LossChart
        label="Optimal parameters against compute budget, both on log scales"
        xMin={x0 - 0.1}
        xMax={x1 + 0.1}
        yMin={Math.floor(Math.min(...ys) * 2) / 2}
        yMax={Math.ceil(Math.max(...ys) * 2) / 2}
        xLabel="compute budget, FLOPs (log)"
        xFormat={(v) => sci(10 ** v, 1)}
        yFormat={logFmt}
        series={[
          { label: "our parabola minima", points: pts, color: PALETTE[1]!, dots: true, line: false },
          { label: `our fit, slope ${a.toFixed(2)}`, points: line(a), color: PALETTE[1]! },
          { label: "Chinchilla slope 0.5", points: line(0.5), color: PALETTE[0]!, dashed: true },
          { label: "Kaplan slope 0.73", points: line(0.73), color: PALETTE[3]!, dashed: true },
        ]}
      />
      <p className="mt-1 text-xs text-slate-400">Both axes are logarithmic. The two published slopes are drawn through the middle of our points to compare steepness only.</p>
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-3">
        <Stat label="our exponent a (N ∝ Cᵃ)" value={a.toFixed(2)} tone="good" />
        <Stat label="so data grows as" value={`C^${(1 - a).toFixed(2)}`} />
        <Stat label="characters per parameter" value={`${fmt(ratios[0]!)} → ${fmt(ratios[ratios.length - 1]!)}`} sub="smallest → largest budget" />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        Our sweep: N_opt ∝ C^{a.toFixed(2)}, so D_opt ∝ C^{(1 - a).toFixed(2)}; Chinchilla measured a ≈ 0.5 and Kaplan 0.73.
      </p>
    </Panel>
  );
}

type FitKey = keyof typeof FITS;
const LLAMA8B = PUBLISHED.find((p) => p.name === "Llama 3 8B")!;

/** Lab: Chinchilla's fitted law, and what training a small model far past compute-optimal costs and buys. */
export function OvertrainLab() {
  const [fitKey, setFitKey] = useState<FitKey>("replication");
  const [logC, setLogC] = useState(Math.log10(6 * LLAMA8B.params * LLAMA8B.tokens));
  const [logN, setLogN] = useState(Math.log10(LLAMA8B.params));
  const f = FITS[fitKey].fit;
  const C = 10 ** logC;
  const N = 10 ** logN;
  const D = C / (6 * N);
  const opt = fitOptimal(f, C);
  const L = fitLoss(f, N, D);
  const Lopt = fitLoss(f, opt.N, opt.D);
  const yMin = Math.floor(Lopt * 10) / 10 - 0.1;
  // Points off the top of the chart are dropped rather than clamped, so the curve never shows a false plateau.
  const curve = Array.from({ length: 121 }, (_, i) => {
    const x = 7 + (6 * i) / 120;
    return [x, fitLoss(f, 10 ** x, C / (6 * 10 ** x))] as [number, number];
  }).filter(([, y]) => y <= yMin + 1);
  return (
    <Panel title="Chinchilla's fitted law: compute-optimal and beyond">
      <Segmented label="Fitted law" value={fitKey} options={(Object.keys(FITS) as FitKey[]).map((key) => ({ value: key, label: FITS[key].label }))} onChange={setFitKey} />
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <Slider label="Compute budget" value={logC} min={20} max={26} step={0.01} onChange={setLogC} format={(v) => sci(10 ** v)} />
        <Slider label="Model size" value={logN} min={7} max={13} step={0.01} onChange={setLogN} format={(v) => si(10 ** v)} />
      </div>
      <LossChart
        label="Predicted loss against model size at a fixed compute budget"
        xMin={7}
        xMax={13}
        yMin={yMin}
        yMax={yMin + 1}
        xLabel="parameters (log scale)"
        xFormat={logFmt}
        series={[
          { label: "predicted loss at this budget", points: curve, color: PALETTE[0]! },
          { label: `optimum ${si(opt.N)}`, points: [[Math.log10(opt.N), Lopt]], color: PALETTE[1]!, dots: true, line: false },
          { label: `your model ${si(N)}`, points: [[logN, L]], color: PALETTE[2]!, dots: true, line: false },
        ]}
      />
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="tokens" value={si(D)} sub={`${fmt(D / N)} per parameter`} />
        <Stat label="predicted loss" value={L.toFixed(3)} sub={`optimum ${Lopt.toFixed(3)}`} tone={L - Lopt < 0.01 ? "good" : "neutral"} />
        <Stat label="compute-optimal split" value={`${si(opt.N)} on ${si(opt.D)}`} sub={`${fmt(opt.D / opt.N)} tokens per parameter`} />
        <Stat label="inference cost per token" value={`${(N / opt.N).toFixed(2)}×`} sub="of the optimal model (2N FLOPs)" tone={N < opt.N ? "good" : "neutral"} />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {FITS[fitKey].label}, {sci(C)} FLOPs: {si(N)} parameters on {si(D)} tokens predicts {L.toFixed(3)}, {(L - Lopt).toFixed(3)} above the optimum ({si(opt.N)} on {si(opt.D)}), at {(N / opt.N).toFixed(2)}× its cost per generated token.
      </p>
      <p className="mt-1 text-xs text-slate-400">
        Both fits were made on DeepMind&apos;s MassiveText, so their losses are in its units, not Llama&apos;s. The starting point is Llama 3 8B: 8.03B parameters on over 15T tokens.
      </p>
    </Panel>
  );
}
