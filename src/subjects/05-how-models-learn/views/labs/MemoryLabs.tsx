/** Concept labs for Module 05, step 6 (training memory). GPT-2 numbers are measured; model sizes come from published
 *  configs (Module 01's tested parameter counts); number formats are computed in the page. */
import { useState } from "react";
import { Bar, Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { MODEL_CONFIGS, paramBreakdown } from "../../../01-intro-llms/modelConfigs";
import { MEMORY } from "../../data/memory";
import { LossChart, PALETTE } from "./LossChart";

const fmt = (n: number) => n.toLocaleString("en-US");
const gb = (bytes: number) => (bytes / 1e9 >= 100 ? fmt(Math.round(bytes / 1e9)) : (bytes / 1e9).toFixed(bytes / 1e9 < 1 ? 2 : 1));

/** Bytes per parameter for weights, gradients and optimiser state. */
export const MODES = {
  fp32: { label: "fp32 + Adam", parts: [["weights", 4], ["gradients", 4], ["Adam m", 4], ["Adam v", 4]] },
  mixed: { label: "mixed precision + Adam", parts: [["16-bit weights", 2], ["16-bit gradients", 2], ["fp32 master weights", 4], ["Adam m", 4], ["Adam v", 4]] },
  inference: { label: "inference, 16-bit", parts: [["16-bit weights", 2]] },
} as const;
type Mode = keyof typeof MODES;
export const bytesPerParam = (m: Mode) => MODES[m].parts.reduce((s, [, b]) => s + b, 0);

/** Lab: bytes per parameter for three published model sizes; does it fit on a 16 GB GPU? */
export function BytesPerParamLab() {
  const [mi, setMi] = useState("1");
  const [mode, setMode] = useState<Mode>("mixed");
  const cfg = MODEL_CONFIGS[Number(mi)]!;
  const n = paramBreakdown(cfg).total;
  const total = n * bytesPerParam(mode);
  const fits = total <= 16e9;
  return (
    <Panel title="Training memory before a single activation">
      <div className="grid gap-3 sm:grid-cols-2">
        <Segmented label="Model" value={mi} options={MODEL_CONFIGS.map((c, i) => ({ value: String(i), label: c.name }))} onChange={setMi} />
        <Segmented label="Setting" value={mode} options={(Object.keys(MODES) as Mode[]).map((k) => ({ value: k, label: MODES[k].label }))} onChange={setMode} />
      </div>
      <div className="mt-3 space-y-1.5">
        {MODES[mode].parts.map(([name, b]) => (
          <Bar key={name} label={name} value={b} max={4} display={`${b} B · ${gb(n * b)} GB`} />
        ))}
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="parameters" value={fmt(n)} />
        <Stat label="bytes / parameter" value={String(bytesPerParam(mode))} />
        <Stat label="total" value={`${gb(total)} GB`} tone={fits ? "good" : "bad"} sub={fits ? "fits in 16 GB" : "over 16 GB"} />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {cfg.name}, {MODES[mode].label}: {fmt(n)} × {bytesPerParam(mode)} bytes = {gb(total)} GB, {fits ? "within" : `${(total / 16e9).toFixed(1)}× more than`} a 16 GB GPU.
      </p>
      <p className="mt-1 text-xs text-slate-400">Parameter counts from published configs. Mixed precision keeps a 32-bit master copy of the weights, so weights + gradients + Adam still cost 16 bytes per parameter; what it saves is activation memory and time.</p>
    </Panel>
  );
}

const S = MEMORY.static;
const A = MEMORY.activations;

/** Lab: GPT-2 small's real training memory, piece by piece. */
export function Gpt2MemoryLab() {
  const [ti, setTi] = useState(2);
  const [ckpt, setCkpt] = useState(false);
  const row = A[ti]!;
  const act = ckpt ? row.checkpointing_mb : row.eager_mb;
  const parts = [
    { name: "weights", mb: S.weights_mb },
    { name: "gradients", mb: S.grads_mb },
    { name: "AdamW m + v", mb: S.adam_mb },
    { name: "activations", mb: act },
  ];
  const total = parts.reduce((s, p) => s + p.mb, 0);
  const max = Math.max(...A.map((r) => r.eager_mb), S.adam_mb);
  return (
    <Panel title="GPT-2 small in training, measured (fp32, batch 1)">
      <div className="grid gap-3 sm:grid-cols-2">
        <Slider label="Sequence length" value={ti} min={0} max={A.length - 1} onChange={setTi} format={(i) => fmt(A[i]!.tokens)} />
        <Toggle label="Gradient checkpointing" checked={ckpt} onChange={setCkpt} description="keep only block inputs; recompute the rest" />
      </div>
      <div className="mt-3 space-y-1.5">
        {parts.map((p) => (
          <Bar key={p.name} label={p.name} value={p.mb} max={max} display={`${fmt(Math.round(p.mb))} MB`} color={p.name === "activations" ? "var(--color-amber-400)" : "var(--color-sky-400)"} />
        ))}
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {fmt(row.tokens)} tokens{ckpt ? ", checkpointing" : ""}: {fmt(Math.round(total))} MB in all, of which activations {fmt(Math.round(act))} MB ({((100 * act) / total).toFixed(0)}%).
      </p>
      <p className="mt-1 text-xs text-slate-400">
        Weights, gradients and AdamW state counted from the real tensors ({fmt(S.params)} parameters, {S.adam_tensors} Adam tensors); activations are the tensors autograd saved for the backward pass. Framework overhead and temporary buffers come on top.
      </p>
    </Panel>
  );
}

/** Lab: measured activation memory against sequence length, four ways. */
export function ActivationsLab() {
  const [show, setShow] = useState<"all" | "ckpt">("all");
  const T = MEMORY.timing;
  const last = A[A.length - 1]!;
  const series = [
    { label: "eager attention", key: "eager_mb" as const },
    { label: "memory-efficient attention (SDPA)", key: "sdpa_mb" as const },
    { label: "bf16 autocast (activations only)", key: "bf16_autocast_mb" as const },
    { label: "gradient checkpointing", key: "checkpointing_mb" as const },
  ];
  return (
    <Panel title="Activations saved for the backward pass (GPT-2 small, measured)">
      <Segmented label="Show" value={show} options={[{ value: "all", label: "all four" }, { value: "ckpt", label: "eager vs checkpointing" }]} onChange={setShow} />
      <LossChart
        label="Saved activation memory against sequence length"
        xMax={1024}
        yMin={0}
        yMax={2000}
        xLabel="tokens (MB saved)"
        series={series.map((s, i) => ({ label: s.label, points: A.map((r) => [r.tokens, r[s.key]] as [number, number]), color: PALETTE[i]!, dim: show === "ckpt" && s.key !== "eager_mb" && s.key !== "checkpointing_mb" }))}
      />
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="eager, 1,024" value={`${fmt(Math.round(last.eager_mb))} MB`} />
        <Stat label="SDPA, 1,024" value={`${fmt(Math.round(last.sdpa_mb))} MB`} />
        <Stat label="checkpointing" value={`${fmt(Math.round(last.checkpointing_mb))} MB`} tone="good" />
        <Stat label="step time" value={`+${((100 * (T.checkpointing_ms - T.plain_ms)) / T.plain_ms).toFixed(0)}%`} sub={`${T.plain_ms} → ${T.checkpointing_ms} ms at ${T.tokens}`} tone="warn" />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        At {fmt(last.tokens)} tokens: eager {last.eager_mb} MB, SDPA {last.sdpa_mb} MB, bf16 autocast {last.bf16_autocast_mb} MB (+{last.bf16_weight_copies_mb} MB of 16-bit weight copies), checkpointing {last.checkpointing_mb} MB, {(last.eager_mb / last.checkpointing_mb).toFixed(1)}× less.
      </p>
      <p className="mt-1 text-xs text-slate-400">Batch 1, measured with saved_tensors_hooks on CPU (torch {MEMORY.torch}). Activations scale with the batch size: a batch of 8 needs 8× these numbers. Timing is real but machine-dependent ({T.cpu_threads} CPU threads).</p>
    </Panel>
  );
}

/** Round a number to bfloat16 (round to nearest, ties to even), via its float32 bits. */
export function toBf16(x: number): number {
  const f = new Float32Array([x]);
  const u = new Uint32Array(f.buffer);
  const bits = u[0]!;
  const bias = ((bits >>> 16) & 1) + 0x7fff;
  u[0] = ((bits + bias) & 0xffff0000) >>> 0;
  return f[0]!;
}

/** Round to IEEE half precision (fp16): 11 significant bits, largest finite 65,504, subnormals below 2⁻¹⁴. */
export function toFp16(x: number): number {
  if (!Number.isFinite(x)) return x;
  const a = Math.abs(x);
  if (a >= 65520) return Math.sign(x) * Infinity;
  const e = Math.max(Math.floor(Math.log2(a || 1)), -14);
  const step = 2 ** (e - 10);
  const q = a / step;
  let r = Math.round(q);
  if (Math.abs(q - Math.trunc(q) - 0.5) < 1e-12) r = Math.trunc(q) % 2 === 0 ? Math.trunc(q) : Math.trunc(q) + 1;
  return Math.sign(x) * r * step;
}

const FORMATS = [
  { name: "fp32", bits: "1 + 8 + 23", round: (x: number) => Math.fround(x), max: "3.4 × 10³⁸" },
  { name: "bf16", bits: "1 + 8 + 7", round: toBf16, max: "3.4 × 10³⁸" },
  { name: "fp16", bits: "1 + 5 + 10", round: toFp16, max: "65,504" },
];
const PRESETS = [
  { label: "1 + 1/256", x: 1 + 1 / 256 },
  { label: "π", x: Math.PI },
  { label: "70,000", x: 70000 },
  { label: "a gradient, 2e-8", x: 2e-8 },
  { label: "0.1", x: 0.1 },
];

/** Lab: the same number stored in fp32, bf16 and fp16 (computed in the page). */
export function PrecisionLab() {
  const [k, setK] = useState("0");
  const x = PRESETS[Number(k)]!.x;
  return (
    <Panel title="One number, three formats">
      <Segmented label="Value" value={k} options={PRESETS.map((p, i) => ({ value: String(i), label: p.label }))} onChange={setK} />
      <table className="mt-3 w-full text-left text-xs">
        <caption className="sr-only">The value rounded to each format</caption>
        <thead className="text-slate-500">
          <tr>
            <th className="font-normal">format</th>
            <th className="font-normal">sign + exponent + mantissa bits</th>
            <th className="text-right font-normal">stored as</th>
            <th className="text-right font-normal">relative error</th>
            <th className="text-right font-normal">largest value</th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {FORMATS.map((f) => {
            const v = f.round(x);
            const err = Number.isFinite(v) ? Math.abs(v - x) / Math.abs(x) : Infinity;
            return (
              <tr key={f.name} className="border-t border-slate-800 text-slate-200">
                <td className="py-0.5">{f.name}</td>
                <td className="py-0.5">{f.bits}</td>
                <td className={`py-0.5 text-right ${!Number.isFinite(v) || v === 0 ? "text-rose-300" : ""}`}>{Number.isFinite(v) ? v.toPrecision(8) : "inf"}</td>
                <td className="py-0.5 text-right">{Number.isFinite(err) ? err.toExponential(1) : "overflow"}</td>
                <td className="py-0.5 text-right">{f.max}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {PRESETS[Number(k)]!.label}: fp32 {Math.fround(x).toPrecision(8)}, bf16 {toBf16(x).toPrecision(8)}, fp16 {Number.isFinite(toFp16(x)) ? toFp16(x).toPrecision(8) : "inf"}.
      </p>
      <p className="mt-1 text-xs text-slate-400">bf16 keeps fp32&apos;s exponent (same range, fewer digits); fp16 keeps more digits but overflows above 65,504 and flushes tiny gradients to zero, which is why fp16 training needs loss scaling and bf16 usually doesn&apos;t.</p>
    </Panel>
  );
}
