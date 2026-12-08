/** Concept labs for Module 08, lesson 6 (cot). GSM8K problems and their reference solutions (written by people: no
 *  model answered them), and the 8-ticket extraction recordings (Ollama 0.40.18), direct vs reasoning first. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { MODELS, type ModelName } from "../../data/lesson";
import { checkSteps, compareStats, FIELDS, fieldsRight, firstNumber, GSM, lastNumber, pairs, PROMPTS, readAnswer } from "../../data/cot";
import { TICKETS } from "../../data/structured";
import { DataTable, Note, Pick, Status } from "./shared";

const MODEL_OPTIONS = MODELS.map((m) => ({ value: m, label: m }));
const num = (x: number | null) => (x === null ? "none" : String(+x.toFixed(4)));

/** Lab: one GSM8K problem, the prompt in four forms, and its reasoning read and checked (the reasoning can be edited). */
export function StepsLab() {
  const [i, setI] = useState(0);
  const [prompt, setPrompt] = useState<string>("zero-cot");
  const p = GSM[i]!;
  const [edited, setEdited] = useState<{ i: number; text: string } | null>(null);
  const text = edited?.i === i ? edited.text : p.solution;
  const steps = useMemo(() => checkSteps(text), [text]);
  const built = PROMPTS.find((x) => x.id === prompt)!.build(p.question);
  const wrong = steps.filter((s) => !s.ok).length;
  const last = lastNumber(text);
  return (
    <Panel title="Reasoning, read and checked">
      <div className="grid gap-2 sm:grid-cols-2">
        <Slider label="Problem" value={i} min={0} max={GSM.length - 1} onChange={(v) => setI(Math.round(v))} format={(v) => `${v + 1} of ${GSM.length}`} />
        <Pick label="Prompt" value={prompt} options={PROMPTS.map((x) => ({ value: x.id, label: x.label }))} onChange={setPrompt} />
      </div>
      <pre aria-label="Prompt" className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-slate-200">{built}</pre>
      <Note>{built.length.toLocaleString("en-US")} characters. The model would continue from the last line.</Note>
      <label className="mt-3 block text-sm">
        <span className="text-slate-300">Reasoning (GSM8K&apos;s reference solution: edit it to see the checks change)</span>
        <textarea aria-label="Reasoning" value={text} onChange={(e) => setEdited({ i, text: e.target.value })} rows={5}
          className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 p-2 font-mono text-xs text-slate-200" />
      </label>
      {edited?.i === i && edited.text !== p.solution && (
        <button type="button" onClick={() => setEdited(null)} className="mt-1 rounded-lg border border-slate-700 px-2 py-1 text-xs text-slate-200 hover:border-slate-500">
          Restore the reference solution
        </button>
      )}
      <DataTable label="Steps checked" head={["step", "claimed", "computed", ""]}
        rows={steps.length ? steps.map((s) => [s.text, num(s.claimed), num(s.computed), s.ok ? "right" : "wrong"]) : [["no step the pattern can check", "", "", ""]]}
        active={steps.findIndex((s) => !s.ok)} />
      <DataTable label="Reading the answer" head={["reader", "reads", "reference answer"]}
        rows={[
          ["first number", num(firstNumber(text)), p.answer],
          ["last number", num(last), p.answer],
          ["after \"The answer is\" (else last)", num(readAnswer(text)), p.answer],
        ]} />
      <div className="mt-3 grid grid-cols-2 gap-2">
        <Stat label="steps checked" value={String(steps.length)} sub={`${(text.match(/=/g) ?? []).length} "=" signs in the text`} />
        <Stat label="wrong steps" value={String(wrong)} tone={wrong ? "bad" : "good"} />
      </div>
      <Status>
        Problem {i + 1} (GSM8K test {p.index}): {steps.length} steps checked, {wrong} wrong; the last number is {num(last)}, the reference answer {p.answer}.
      </Status>
    </Panel>
  );
}

const COMBOS = [
  { value: "r0f0", label: "no system role, no examples" },
  { value: "r0f1", label: "no system role, 2 examples" },
  { value: "r1f0", label: "system role, no examples" },
  { value: "r1f1", label: "system role, 2 examples" },
];

function Side({ title, out, right, et, ms }: { title: string; out: string; right: boolean[]; et: number; ms: number }) {
  return (
    <div>
      <p className="text-xs text-slate-400">{title}: {right.filter(Boolean).length} of 4 fields right, {et} output tokens, {ms} ms</p>
      <pre aria-label={title} className="mt-1 max-h-56 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-slate-200">{out}</pre>
    </div>
  );
}

/** Lab: a recorded extraction answer without and with reasoning first, same prompt, ticket and sample. */
export function TicketsLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const [changed, setChanged] = useState(false);
  const [i, setI] = useState(0);
  const all = useMemo(() => pairs(model), [model]);
  const list = useMemo(() => (changed ? all.filter((p) => fieldsRight(p.direct.out, p.ticket).join() !== fieldsRight(p.reasoning.out, p.ticket).join()) : all), [all, changed]);
  const stats = useMemo(() => compareStats(model), [model]);
  const p = list[Math.min(i, list.length - 1)];
  const a = p ? fieldsRight(p.direct.out, p.ticket) : [], b = p ? fieldsRight(p.reasoning.out, p.ticket) : [];
  const go = (combo: string, ticket: number, sample: number) => setI(Math.max(0, list.findIndex((x) => x.combo === combo && x.ticket === ticket && x.sample === sample)));
  return (
    <Panel title="Direct or reasoning first">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={(v) => { setModel(v); setI(0); }} />
        <Toggle label="Only pairs where a field changed" checked={changed} onChange={(v) => { setChanged(v); setI(0); }} />
      </div>
      {p ? (
        <>
          <div className="mt-2 grid gap-2 sm:grid-cols-3">
            <Pick label="Prompt" value={p.combo} options={COMBOS} onChange={(c) => go(c, p.ticket, p.sample)} />
            <Pick label="Ticket" value={String(p.ticket)} options={TICKETS.map((t, k) => ({ value: String(k), label: t.id }))} onChange={(t) => go(p.combo, Number(t), p.sample)} />
            <Slider label="Pair" value={Math.min(i, list.length - 1)} min={0} max={list.length - 1} onChange={(v) => setI(Math.round(v))} format={(v) => `${v + 1} of ${list.length}`} />
          </div>
          <Note>
            Ticket {TICKETS[p.ticket]!.id}, sample {p.sample} ({p.sample === 0 ? "temperature 0" : "temperature 0.8"}): {TICKETS[p.ticket]!.text}
          </Note>
          <div className="mt-2 grid gap-2 lg:grid-cols-2">
            <Side title="Direct" out={p.direct.out} right={a} et={p.direct.et} ms={p.direct.ms} />
            <Side title="Reasoning first" out={p.reasoning.out} right={b} et={p.reasoning.et} ms={p.reasoning.ms} />
          </div>
          <DataTable label="Fields in this pair" head={["field", "ticket's answer", "direct", "reasoning first"]}
            rows={FIELDS.map((f, j) => [f, JSON.stringify(TICKETS[p.ticket]!.gold[f]), a[j] ? "right" : "wrong", b[j] ? "right" : "wrong"])} />
        </>
      ) : (
        <Note>No pair changed a field for this model.</Note>
      )}
      <DataTable label="All 128 pairs" head={["field", "right, direct", "right, reasoning first", "gained", "lost"]}
        rows={FIELDS.map((f, j) => [f, stats.fields[j]!.direct, stats.fields[j]!.reasoning, stats.fields[j]!.gained, stats.fields[j]!.lost])} />
      <div className="mt-3 grid grid-cols-2 gap-2">
        <Stat label="output tokens per answer" value={`${Math.round(stats.direct.tokens)} → ${Math.round(stats.reasoning.tokens)}`} sub={`${(stats.reasoning.tokens / stats.direct.tokens).toFixed(1)} times as many`} />
        <Stat label="median time per answer" value={`${stats.direct.ms} → ${stats.reasoning.ms} ms`} />
      </div>
      <Status>
        {p
          ? `${model}, ticket ${TICKETS[p.ticket]!.id}, ${COMBOS.find((c) => c.value === p.combo)!.label}, sample ${p.sample}: direct ${a.filter(Boolean).length} of 4 fields right, reasoning first ${b.filter(Boolean).length} of 4.`
          : `${model}: reasoning first changed no field in any of the 128 pairs.`}
      </Status>
    </Panel>
  );
}
