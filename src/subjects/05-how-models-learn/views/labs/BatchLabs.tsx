/** Concept labs for Module 05, step 5 (batches, epochs and overfitting). Every run is real. */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { RUNS, type Run } from "../../data/runs";
import { LossChart, PALETTE } from "./LossChart";

const G = RUNS.groups;
const CTX = RUNS.model.context;
const fmt = (n: number) => n.toLocaleString("en-US");

/** Lab: the same number of characters at three batch sizes. */
export function BatchSizeLab() {
  const runs = G.batch;
  const [k, setK] = useState("1");
  const r = runs[Number(k)]!;
  const mchars = (step: number, b: number) => (step * b * CTX) / 1e6;
  const total = mchars(r.steps, r.batch);
  return (
    <Panel title={`Same ${total.toFixed(2)}M characters, three batch sizes (real runs, Adam lr 0.003)`}>
      <Segmented label="Batch size" value={k} options={runs.map((x, i) => ({ value: String(i), label: `${x.batch} sequences` }))} onChange={setK} />
      <LossChart
        label="Validation loss against characters seen"
        xMax={Math.round(total * 100) / 100}
        yMin={1.2}
        yMax={3.6}
        xLabel="million characters seen"
        series={runs.map((x, i) => ({ label: `batch ${x.batch}`, points: x.eval.map((e) => [mchars(e.step, x.batch), e.val] as [number, number]), color: PALETTE[i]!, dim: i !== Number(k) }))}
      />
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="optimiser steps" value={fmt(r.steps)} />
        <Stat label="validation loss" value={String(r.final_val)} tone="good" />
        <Stat label="wall time (CPU)" value={`${r.seconds} s`} />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        Batch {r.batch}: {fmt(r.steps)} steps of {fmt(r.batch * CTX)} characters each, validation loss {r.final_val}, {r.seconds} s.
      </p>
      <p className="mt-1 text-xs text-slate-400">Same model, same learning rate, same total data; only how it is cut into steps differs. Wall times are real but depend on the machine (4 CPU threads); on a GPU large batches gain far more.</p>
    </Panel>
  );
}

/** Lab: gradient accumulation gives the same training as the big batch (real runs), plus the effective-batch arithmetic. */
export function GradAccumLab() {
  const a = G.accum;
  const [perDevice, setPerDevice] = useState(4);
  const [accum, setAccum] = useState(8);
  const [devices, setDevices] = useState(1);
  const [seq, setSeq] = useState(2048);
  const eff = perDevice * accum * devices;
  const pts = (xs: number[]): [number, number][] => xs.map((v, i) => [i * 10 + 1, v]);
  return (
    <Panel title="Gradient accumulation: the big batch in pieces">
      <LossChart
        label="Training loss with one batch of 32 and with 4 accumulated micro-batches of 8"
        xMax={a.steps}
        yMin={1.8}
        yMax={4.6}
        series={[
          { label: "one batch of 32", points: pts(a.loss_one_batch), color: PALETTE[0]! },
          { label: "4 × 8, accumulated", points: pts(a.loss_accumulated), color: PALETTE[2]!, dashed: true },
        ]}
      />
      <p className="mt-1 text-xs text-slate-400">
        Real: the tiny GPT trained both ways for {a.steps} steps in 64-bit floats. Largest difference in any step&apos;s loss: {a.max_loss_diff}; in any final weight: {a.max_weight_diff}.
      </p>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <Slider label="Sequences per device" value={perDevice} min={1} max={32} onChange={setPerDevice} />
        <Slider label="Accumulation steps" value={accum} min={1} max={64} onChange={setAccum} />
        <Slider label="Devices" value={devices} min={1} max={512} onChange={setDevices} />
        <Slider label="Sequence length" value={seq} min={512} max={8192} step={512} onChange={setSeq} format={fmt} />
      </div>
      <div className="mt-2 grid grid-cols-2 gap-2">
        <Stat label="effective batch" value={`${fmt(eff)} seq`} />
        <Stat label="tokens per step" value={fmt(eff * seq)} tone={eff * seq >= 4e6 ? "good" : "neutral"} sub="Llama 2 used about 4M" />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {perDevice} × {accum} × {devices} = {fmt(eff)} sequences = {fmt(eff * seq)} tokens per optimiser step; memory holds only {perDevice} at a time.
      </p>
    </Panel>
  );
}

const OVER = G.overfit;
const bestOf = (r: Run) => r.eval.reduce((b, e) => (e.val < b.val ? e : b), r.eval[0]!);

/** Lab: train vs validation loss on small slices of the book (real runs). */
export function OverfitLab() {
  const [k, setK] = useState("0");
  const r = OVER[Number(k)]!;
  const best = bestOf(r);
  const last = r.eval[r.eval.length - 1]!;
  return (
    <Panel title="Training vs validation loss (real runs, 3,000 Adam steps)">
      <Segmented label="Training data" value={k} options={OVER.map((x, i) => ({ value: String(i), label: x.name }))} onChange={setK} />
      <LossChart
        label="Training and validation loss against step"
        xMax={r.steps}
        yMin={0}
        yMax={4.8}
        series={[
          { label: "training loss (on its own data)", points: r.eval.map((e) => [e.step, e.train] as [number, number]), color: PALETTE[1]! },
          { label: "validation loss (unseen chapters)", points: r.eval.map((e) => [e.step, e.val] as [number, number]), color: PALETTE[3]! },
        ]}
      />
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="epochs" value={String(r.epochs)} />
        <Stat label="best validation" value={String(best.val)} sub={`at step ${fmt(best.step)}`} tone="good" />
        <Stat label="final validation" value={String(last.val)} tone={last.val > best.val + 0.05 ? "bad" : "neutral"} />
        <Stat label="final gap" value={(last.val - last.train).toFixed(2)} tone={last.val - last.train > 0.5 ? "bad" : "neutral"} sub="val − train" />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {r.name}: {r.epochs} epochs; validation was best at step {fmt(best.step)} ({best.val}) and ends at {last.val}, with training loss {last.train}.
      </p>
      <p className="mt-1 text-xs text-slate-400">The book&apos;s last 10% is held out for validation. Training loss is measured on the slice the run trains on.</p>
    </Panel>
  );
}

/** Steps to stop at, given validation losses in order (same rule as the exercise). */
export function earlyStop(vals: number[], patience: number): { best: number; stop: number } {
  let best = 0;
  let bad = 0;
  for (let i = 1; i < vals.length; i++) {
    if (vals[i]! < vals[best]!) {
      best = i;
      bad = 0;
    } else if (++bad >= patience) return { best, stop: i };
  }
  return { best, stop: vals.length - 1 };
}

/** Lab: early stopping with a patience you choose, on a real overfitting run. */
export function EarlyStopLab() {
  const [k, setK] = useState("0");
  const [patience, setPatience] = useState(3);
  const r = OVER[Number(k)]!;
  const vals = r.eval.map((e) => e.val);
  const { best, stop } = earlyStop(vals, patience);
  const b = r.eval[best]!;
  const s = r.eval[stop]!;
  const last = r.eval[r.eval.length - 1]!;
  const top = Math.ceil(Math.max(...vals));
  return (
    <Panel title="Early stopping: keep the best checkpoint (real runs)">
      <div className="grid gap-3 sm:grid-cols-2">
        <Segmented label="Training data" value={k} options={OVER.map((x, i) => ({ value: String(i), label: x.name }))} onChange={setK} />
        <Slider label="Patience (evaluations of 100 steps)" value={patience} min={1} max={10} onChange={setPatience} />
      </div>
      <LossChart
        label="Validation loss with the best checkpoint and the stopping point"
        xMax={r.steps}
        yMin={1}
        yMax={top}
        series={[
          { label: "validation loss", points: r.eval.map((e) => [e.step, e.val] as [number, number]), color: PALETTE[3]! },
          { label: `stop at step ${fmt(s.step)}`, points: [[s.step, 1], [s.step, top]], color: PALETTE[5]!, dashed: true },
          { label: `best at step ${fmt(b.step)}`, points: [[b.step, 1], [b.step, top]], color: PALETTE[1]!, dashed: true },
        ]}
      />
      <p role="status" className="mt-2 text-sm text-slate-100">
        Patience {patience}: stop at step {fmt(s.step)} and keep step {fmt(b.step)} (validation {b.val}); training on to step {fmt(last.step)} would end at {last.val}, after {fmt(last.step - s.step)} more steps.
      </p>
      <p className="mt-1 text-xs text-slate-400">The checkpoint you keep is the best one, not the last. Too little patience can stop on a random bump; too much wastes compute.</p>
    </Panel>
  );
}
