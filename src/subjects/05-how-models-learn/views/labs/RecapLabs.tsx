/** Concept labs for Module 05, step 8 (the recap mini-project). Every number comes from this module's recordings or a cited source. */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { MODEL_CONFIGS, paramBreakdown } from "../../../01-intro-llms/modelConfigs";
import { MEMORY } from "../../data/memory";
import { RUNS } from "../../data/runs";
import { TRAIN } from "../../data/training";
import { si, sci } from "./ScalingLabs";

const fmt = (n: number) => Math.round(n).toLocaleString("en-US");

const SAMPLES = RUNS.groups.samples;
const SAMPLE_STEPS = Object.keys(SAMPLES).sort((a, b) => Number(a) - Number(b));

/** Lab: text from the tiny GPT after 1, 300 and 1,500 training steps (real samples). */
export function SamplesLab() {
  const [k, setK] = useState(SAMPLE_STEPS[SAMPLE_STEPS.length - 1]!);
  const text = SAMPLES[k]!;
  const prompt = "It is a truth";
  return (
    <Panel title="What training buys: the tiny GPT's writing (real samples)">
      <Segmented label="After" value={k} options={SAMPLE_STEPS.map((s) => ({ value: s, label: `${fmt(Number(s))} step${s === "1" ? "" : "s"}` }))} onChange={setK} />
      <p className="mt-3 rounded-md bg-slate-900 p-3 font-mono text-sm leading-relaxed text-slate-200 [overflow-wrap:anywhere]">
        <span className="text-emerald-300">{prompt}</span>
        {text.slice(prompt.length)}
      </p>
      <p role="status" className="mt-2 text-sm text-slate-100">
        After {fmt(Number(k))} step{k === "1" ? "" : "s"}: {fmt(text.length - prompt.length)} characters sampled at temperature 1 after the prompt &quot;{prompt}&quot;.
      </p>
      <p className="mt-1 text-xs text-slate-400">
        The same {fmt(RUNS.model.params)}-parameter model and recipe (Adam, lr 0.003, 100 warm-up steps) trained for 1, 300 and {fmt(RUNS.steps)} steps on Pride and Prejudice, then sampled with the same seed. At step 1 every one of its {RUNS.vocab} characters is about equally likely (loss {RUNS.uniform_loss} = ln {RUNS.vocab}).
      </p>
    </Panel>
  );
}

const S = MEMORY.static;
const STAGES = [
  {
    name: "Batch",
    lesson: 5,
    what: "Draw sequences of training text; the targets are the inputs shifted by one.",
    real: `The tiny GPT: ${RUNS.batch} sequences × ${RUNS.model.context} characters = ${fmt(RUNS.batch * RUNS.model.context)} predictions per step.`,
  },
  {
    name: "Forward + loss",
    lesson: 1,
    what: "Run the model and average −ln p(the real next token) over every position.",
    real: `GPT-2 small on the first page of Pride and Prejudice: ${TRAIN.baselines.trained.toFixed(2)}, against ${TRAIN.baselines.uniform.toFixed(2)} for a uniform guess.`,
  },
  {
    name: "Backward",
    lesson: 2,
    what: "Backpropagation: the chain rule from the loss back to every weight, starting from p − y at the logits.",
    real: `GPT-2 small: forward ${TRAIN.backward.forward_ms} ms, backward ${TRAIN.backward.backward_ms} ms (${(TRAIN.backward.backward_ms / TRAIN.backward.forward_ms).toFixed(1)}×), one gradient for each of ${fmt(TRAIN.backward.params)} parameters.`,
  },
  {
    name: "Clip",
    lesson: 3,
    what: "If the gradient's global norm is above a threshold, scale the whole gradient down to it.",
    real: "Threshold 1.0 in GPT-3 and Llama 2.",
  },
  {
    name: "Learning rate",
    lesson: 4,
    what: "Read this step's learning rate off the schedule: linear warm-up, then cosine decay.",
    real: "Llama 2: 2,000 warm-up steps, cosine down to 10% of the peak (3 × 10⁻⁴ for 7B).",
  },
  {
    name: "AdamW update",
    lesson: 4,
    what: "Update Adam's two running averages, step each weight by about the learning rate, and decay the weights directly.",
    real: "Llama 2: β₁ 0.9, β₂ 0.95, ε 10⁻⁵, weight decay 0.1.",
  },
  {
    name: "Memory",
    lesson: 6,
    what: "Weights, gradients and Adam's state stay in memory between steps; activations live from the forward pass to the backward pass.",
    real: `GPT-2 small: ${S.weights_mb} + ${S.grads_mb} + ${S.adam_mb} MB = 16 bytes per parameter, plus activations.`,
  },
  {
    name: "Compute",
    lesson: 7,
    what: "One step costs about 6 FLOPs per parameter per token: 2 forward, 4 backward.",
    real: "Measured on GPT-2 small at 128 tokens: 1.018× of 6 · N · T (attention adds the rest).",
  },
] as const;

/** Lab: one training step, stage by stage, each with the lesson that explains it and a real number. */
export function TrainStepLab() {
  const [i, setI] = useState(0);
  const s = STAGES[i]!;
  return (
    <Panel title="One training step, from batch to update">
      <ol className="grid gap-1.5 sm:grid-cols-2">
        {STAGES.map((st, k) => (
          <li key={st.name}>
            <button
              type="button"
              aria-pressed={k === i}
              onClick={() => setI(k)}
              className={`w-full rounded-md border px-3 py-1.5 text-left text-sm ${k === i ? "border-emerald-400 bg-emerald-500/10 text-slate-100" : "border-slate-700 text-slate-300 hover:border-slate-500"}`}
            >
              <span className="mr-2 text-slate-500">{k + 1}.</span>
              {st.name}
              <span className="ml-2 text-xs text-slate-500">step {st.lesson}</span>
            </button>
          </li>
        ))}
      </ol>
      <p className="mt-3 text-sm text-slate-300">{s.what}</p>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {s.name} (step {s.lesson}): {s.real}
      </p>
      <p className="mt-1 text-xs text-slate-400">Stages 1–6 repeat every step; 7 and 8 are what each step costs. Published settings are from the GPT-3 and Llama 2 papers.</p>
    </Panel>
  );
}

/** Hugging Face TrainingArguments, with defaults read from transformers 5.22.2. */
export const TRAINING_ARGS = [
  { name: "per_device_train_batch_size", default: "8", lesson: 5, llm: "as many sequences as fit in memory", note: "Sequences per GPU per forward pass." },
  { name: "gradient_accumulation_steps", default: "1", lesson: 5, llm: "enough to reach the target batch", note: "Micro-batches summed before each optimiser step; the effective batch is their product with the device count." },
  { name: "learning_rate", default: "5e-05", lesson: 4, llm: "3e-4 (Llama 2 7B pre-training)", note: "The peak of the schedule." },
  { name: "lr_scheduler_type", default: "linear", lesson: 4, llm: "cosine", note: "The shape of the decay after warm-up." },
  { name: "warmup_steps", default: "0", lesson: 4, llm: "2,000 (Llama 2)", note: "Linear warm-up from 0 to the peak: a step count, or a float below 1 for a share of all steps." },
  { name: "optim", default: "adamw_torch_fused", lesson: 4, llm: "AdamW", note: "PyTorch's AdamW, as one fused kernel." },
  { name: "adam_beta2", default: "0.999", lesson: 4, llm: "0.95 (GPT-3, Llama 2)", note: "How long Adam's average of squared gradients remembers." },
  { name: "adam_epsilon", default: "1e-08", lesson: 4, llm: "1e-5 (Llama 2)", note: "Added to √v so tiny gradients don't give huge steps." },
  { name: "weight_decay", default: "0.0", lesson: 4, llm: "0.1 (GPT-3, Llama 2)", note: "AdamW's decoupled decay; the Trainer leaves biases and LayerNorm weights out of it." },
  { name: "max_grad_norm", default: "1.0", lesson: 3, llm: "1.0 (GPT-3, Llama 2)", note: "Clip the global gradient norm to this." },
  { name: "num_train_epochs", default: "3.0", lesson: 5, llm: "about 1 for pre-training", note: "Passes over the data (max_steps, default −1, overrides it)." },
  { name: "eval_strategy", default: "no", lesson: 5, llm: "steps", note: "When to measure validation loss." },
  { name: "load_best_model_at_end", default: "False", lesson: 5, llm: "True, with EarlyStoppingCallback", note: "Keep the best checkpoint, not the last." },
  { name: "bf16", default: "False", lesson: 6, llm: "True", note: "Mixed precision in bf16: fp32's range, no loss scaling." },
  { name: "gradient_checkpointing", default: "False", lesson: 6, llm: "True for large models", note: "Recompute activations in the backward pass instead of storing them." },
] as const;

/** Lab: every concept of the module as the TrainingArguments setting that controls it. */
export function TrainArgsLab() {
  const lessons = [...new Set(TRAINING_ARGS.map((a) => a.lesson))].sort();
  const [lesson, setLesson] = useState("all");
  const rows = TRAINING_ARGS.filter((a) => lesson === "all" || a.lesson === Number(lesson));
  return (
    <Panel title="The module as TrainingArguments">
      <Segmented label="From step" value={lesson} options={[{ value: "all", label: "all" }, ...lessons.map((l) => ({ value: String(l), label: `step ${l}` }))]} onChange={setLesson} />
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[30rem] text-left text-xs">
          <thead className="text-slate-400">
            <tr>
              <th className="py-1 pr-2 font-medium">setting</th>
              <th className="py-1 pr-2 font-medium">default</th>
              <th className="py-1 pr-2 font-medium">typical for LLMs</th>
              <th className="py-1 font-medium">step</th>
            </tr>
          </thead>
          <tbody className="text-slate-200">
            {rows.map((a) => (
              <tr key={a.name} className="border-t border-slate-800 align-top" title={a.note}>
                <td className="py-1 pr-2 font-mono [overflow-wrap:anywhere]">{a.name}</td>
                <td className="py-1 pr-2 font-mono">{a.default}</td>
                <td className="py-1 pr-2">{a.llm}</td>
                <td className="py-1">{a.lesson}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {lesson === "all" ? `${rows.length} settings from steps 3–6` : `Step ${lesson}: ${rows.map((a) => a.name).join(", ")}`}.
      </p>
      <p className="mt-1 text-xs text-slate-400">Defaults read from transformers 5.22.2. The defaults suit fine-tuning a small model; several differ from LLM pre-training recipes, so set them explicitly.</p>
    </Panel>
  );
}

const MODELS = MODEL_CONFIGS.map((c) => ({ name: c.name, params: paramBreakdown(c).total }));
/** Llama 3 405B pre-training (Llama 3 paper, Table 4): 400 TFLOPs per H100. */
const FLOPS_PER_GPU = 400e12;

/** Lab: plan a training run: memory per GPU (step 6) and time (step 7). */
export function PlanRunLab() {
  const [m, setM] = useState("1");
  const [logD, setLogD] = useState(9);
  const [gpus, setGpus] = useState(8);
  const [sharded, setSharded] = useState("yes");
  const model = MODELS[Number(m)]!;
  const N = model.params;
  const D = 10 ** logD;
  const state = (16 * N) / (sharded === "yes" ? gpus : 1);
  const C = 6 * N * D;
  const hours = C / (gpus * FLOPS_PER_GPU) / 3600;
  const fits = state <= 80e9;
  return (
    <Panel title="Plan a run: memory per GPU and time">
      <div className="grid gap-3 sm:grid-cols-2">
        <Segmented label="Model" value={m} options={MODELS.map((x, i) => ({ value: String(i), label: x.name }))} onChange={setM} />
        <Segmented label="Shard weights, gradients and Adam across GPUs (FSDP / ZeRO-3)" value={sharded} options={[{ value: "yes", label: "yes" }, { value: "no", label: "no" }]} onChange={setSharded} />
        <Slider label="Training tokens" value={logD} min={6} max={13.3} step={0.05} onChange={setLogD} format={(v) => si(10 ** v)} />
        <Slider label="H100 GPUs (80 GB)" value={gpus} min={1} max={1024} onChange={setGpus} format={fmt} />
      </div>
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="weights + grads + Adam per GPU" value={`${(state / 1e9).toFixed(1)} GB`} tone={fits ? "good" : "bad"} sub="16 bytes per parameter" />
        <Stat label="training FLOPs" value={sci(C)} />
        <Stat label="time" value={hours < 48 ? `${hours.toPrecision(3)} h` : `${(hours / 24).toPrecision(3)} days`} sub="at 400 TFLOPs per GPU" />
        <Stat label="tokens per parameter" value={D / N < 10 ? String(Number((D / N).toPrecision(2))) : fmt(D / N)} sub="Chinchilla-optimal: about 20" />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {model.name} on {si(D)} tokens with {fmt(gpus)} GPU{gpus === 1 ? "" : "s"}: {(state / 1e9).toFixed(1)} GB per GPU before activations ({fits ? "fits in 80 GB" : "does not fit in 80 GB"}), {sci(C)} FLOPs, {hours < 48 ? `${hours.toPrecision(3)} hours` : `${(hours / 24).toPrecision(3)} days`}.
      </p>
      <p className="mt-1 text-xs text-slate-400">
        Activations come on top and depend on batch and sequence length (step 6). 400 TFLOPs per GPU is what Llama 3 405B sustained on 16,384 H100s; small runs on few GPUs often reach less.
      </p>
    </Panel>
  );
}
