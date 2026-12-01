/** Concept labs for Module 06, step 2 (a head on a representation model). */
import { useState } from "react";
import { Bar, Panel, Slider, Stat } from "../../../../components/ui";
import { IDS, M06, Y, fmt, pct } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const P = M06.minilm.test_probs;
const top = (r: number[]) => r.indexOf(Math.max(...r));
const PICKS = [...P.map((r, i) => ({ i, wrong: top(r) !== Y.test[i] }))].filter((x) => x.wrong || x.i % 25 === 0).slice(0, 40);

/** Lab: one real query through the trained head. */
export function HeadQueryLab() {
  const [i, setI] = useState(String(PICKS.find((p) => p.wrong)!.i));
  const n = Number(i);
  const r = P[n]!;
  const ok = top(r) === Y.test[n];
  return (
    <Panel title="One query through the head (recorded: MiniLM + logistic regression)">
      <Pick label="Test query" value={i} options={PICKS.map((p) => ({ value: String(p.i), label: `${p.wrong ? "✗" : "✓"} ${M06.texts.test[p.i]!}` }))} onChange={setI} />
      <div className="mt-3 space-y-1">
        {IDS.map((l, k) => <Bar key={l} label={l} value={r[k]!} max={1} display={pct(r[k]!)} color={k === Y.test[n] ? "var(--color-emerald-400)" : "var(--color-sky-400)"} />)}
      </div>
      <Status>Predicted {IDS[top(r)]} at {pct(Math.max(...r))}; true label {IDS[Y.test[n]!]}. {ok ? "Right." : "Wrong."}</Status>
      <Note>Green marks the true label. The list shows queries the head got wrong (✗) and every 25th query besides (✓ when right), the first 40 in test order.</Note>
    </Panel>
  );
}

/** Lab: how many weights a head has. */
export function HeadSizeLab() {
  const [d, setD] = useState(384);
  const [c, setC] = useState(10);
  const n = d * c + c;
  return (
    <Panel title="How big is the head?">
      <div className="grid gap-3 sm:grid-cols-2">
        <Slider label="Vector size" value={d} min={128} max={1024} step={128} onChange={setD} />
        <Slider label="Labels" value={c} min={2} max={77} onChange={setC} />
      </div>
      <div className="mt-2 grid grid-cols-2 gap-2">
        <Stat label="head weights" value={fmt(n)} />
        <Stat label="share of MiniLM's 22.7M" value={pct(n / M06.minilm.params, 3)} />
      </div>
      <Status>{d} × {c} + {c} = {fmt(n)} weights.</Status>
      <Note>Real heads: MiniLM with our 10 labels {fmt(M06.minilm.head_params)}; BERT-Banking77 (768 numbers, 77 labels) {fmt(M06.bert.head_params)}.</Note>
    </Panel>
  );
}

/** Lab: a ready-made task-specific model, scored over its own labels and over ours. */
export function ReadyMadeLab() {
  const [restrict, setRestrict] = useState("10");
  const a = restrict === "10" ? M06.bert.test_10 : M06.bert.test_77;
  return (
    <Panel title="A task-specific model: BERT fine-tuned on BANKING77">
      <Pick label="Labels it may answer with" value={restrict} options={[{ value: "77", label: "all 77 intents it was trained on" }, { value: "10", label: "only our 10" }]} onChange={setRestrict} />
      <div className="mt-2 grid grid-cols-2 gap-2">
        <Stat label="accuracy on our 400 test queries" value={pct(a, 2)} tone="good" />
        <Stat label="median time per query (CPU)" value={`${M06.bert.ms} ms`} />
      </div>
      <Status>Choosing among {restrict} labels, {M06.bert.model} gets {Math.round(a * 400)} of 400 right.</Status>
      <Note>Same model and same queries: ruling out the 67 labels our task doesn&apos;t have fixes {Math.round((M06.bert.test_10 - M06.bert.test_77) * 400)} answers. The methods trained on our 10 labels never had the wider choice.</Note>
    </Panel>
  );
}

const ENC = [
  ["MiniLM + head", M06.minilm.params, M06.minilm.best.test, M06.minilm.ms],
  ["mpnet + head", M06.mpnet.params, M06.mpnet.best.test, M06.mpnet.ms],
  ["BERT-Banking77", M06.bert.params, M06.bert.test_10, M06.bert.ms],
] as const;
/** Lab: accuracy, size and measured latency of three encoders against a latency budget. */
export function EncoderChoiceLab() {
  const [budget, setBudget] = useState(10);
  const fits = ENC.filter((e) => e[3] <= budget);
  const best = fits.reduce<(typeof ENC)[number] | null>((b, e) => (!b || e[2] > b[2] ? e : b), null);
  return (
    <Panel title="Choosing an encoder by accuracy and latency (measured, 4 CPU threads)">
      <Slider label="Latency budget per query" value={budget} min={1} max={30} onChange={setBudget} format={(v) => `${v} ms`} />
      <DataTable label="Encoders" head={["model", "weights", "test accuracy", "median ms"]} rows={ENC.map((e) => [e[0], fmt(e[1]), pct(e[2], 2), e[3]])} active={best ? ENC.indexOf(best) : undefined} />
      <Status>{best ? `Within ${budget} ms, the most accurate is ${best[0]} (${pct(best[2], 2)}, ${best[3]} ms).` : `Nothing here answers within ${budget} ms.`}</Status>
      <Note>One query at a time, median of 50. Your machine will differ; a GPU or batching changes the ratio.</Note>
    </Panel>
  );
}
