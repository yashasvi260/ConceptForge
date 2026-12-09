/** Concept labs for Module 08, lesson 7 (self-consistency). The 8-ticket extraction recordings (Ollama 0.40.18): every
 *  prompt and ticket answered once at temperature 0, with token probabilities, and three times at 0.8. */
import { useMemo, useState } from "react";
import { Bar, Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { MODELS, type ModelName } from "../../data/lesson";
import { cases, FIELDS, majority, review, samplesNeeded, signalRows, type Signal, type Value, voteStats } from "../../data/selfConsistency";
import { TICKETS } from "../../data/structured";
import { DataTable, Note, Pick, Status } from "./shared";

const MODEL_OPTIONS = MODELS.map((m) => ({ value: m, label: m }));
const QWEN: ModelName = "qwen2.5-coder:1.5b";
/** "r1f0c1s0" → "system role, no examples, reasoning first, no schema". */
export const comboLabel = (c: string) =>
  [c[1] === "1" ? "system role" : "no role", c[3] === "1" ? "2 examples" : "no examples", c[5] === "1" ? "reasoning first" : "direct", c[7] === "1" ? "schema" : "no schema"].join(", ");
const show = (v: Value | "unreadable" | "no answer") => (v === "unreadable" || v === "no answer" ? v : JSON.stringify(v));
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

/** Lab: one prompt and ticket, its temperature-0 answer and three samples at 0.8, voted field by field. */
export function VoteLab() {
  const [model, setModel] = useState<ModelName>(QWEN);
  const [split, setSplit] = useState(false);
  const [i, setI] = useState(0);
  const all = useMemo(() => cases(model), [model]);
  const list = useMemo(() => (split ? all.filter((c) => c.fields.some((f) => f.agree < 3)) : all), [all, split]);
  const stats = useMemo(() => voteStats(model), [model]);
  const c = list[Math.min(i, list.length - 1)];
  const go = (combo: string, ticket: number) => setI(Math.max(0, list.findIndex((x) => x.combo === combo && x.ticket === ticket)));
  const combos = useMemo(() => Array.from(new Set(all.map((x) => x.combo))), [all]);
  return (
    <Panel title="Four answers, one vote">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={(v) => { setModel(v); setI(0); }} />
        <Toggle label="Only where a sample disagrees with temperature 0" checked={split} onChange={(v) => { setSplit(v); setI(0); }} />
      </div>
      {c ? (
        <>
          <div className="mt-2 grid gap-2 sm:grid-cols-3">
            <Pick label="Prompt" value={c.combo} options={combos.map((x) => ({ value: x, label: comboLabel(x) }))} onChange={(x) => go(x, c.ticket)} />
            <Pick label="Ticket" value={String(c.ticket)} options={TICKETS.map((t, k) => ({ value: String(k), label: t.id }))} onChange={(t) => go(c.combo, Number(t))} />
            <Slider label="Case" value={Math.min(i, list.length - 1)} min={0} max={list.length - 1} onChange={(v) => setI(Math.round(v))} format={(v) => `${v + 1} of ${list.length}`} />
          </div>
          <Note>Ticket {TICKETS[c.ticket]!.id}: {TICKETS[c.ticket]!.text}</Note>
          <DataTable label="Votes" head={["field", "ticket's answer", "temperature 0", "sample 1", "sample 2", "sample 3", "vote of the 3", "samples agreeing with temperature 0"]}
            rows={c.fields.map((f, j) => [FIELDS[j]!, show(f.truth), `${show(f.greedy)}${f.greedyRight ? "" : " ✗"}`, ...f.samples.map(show), `${show(f.vote)}${f.voteRight ? "" : " ✗"}`, f.agree])} />
          <details className="mt-2 text-xs text-slate-300">
            <summary className="cursor-pointer text-slate-400">The four answers as written</summary>
            {c.outs.map((o, k) => (
              <div key={k} className="mt-2">
                <p className="text-slate-400">{k === 0 ? "temperature 0" : `sample ${k}, temperature 0.8`}</p>
                <pre aria-label={k === 0 ? "Temperature 0" : `Sample ${k}`} className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-slate-200">{o}</pre>
              </div>
            ))}
          </details>
        </>
      ) : (
        <Note>Every sample agreed with the temperature-0 answer on every field.</Note>
      )}
      <DataTable label={`All ${all.length} prompts and tickets`} head={["field", "right at temperature 0", "one sample at 0.8 (mean)", "vote of the 3 samples", "vote fixed", "vote broke"]}
        rows={stats.map((s) => [s.field, s.greedy, s.single.toFixed(1), s.vote, s.fixed, s.broken])} />
      <Status>
        {c
          ? `${model}, ticket ${TICKETS[c.ticket]!.id}, ${comboLabel(c.combo)}: temperature 0 got ${c.fields.filter((f) => f.greedyRight).length} of 4 fields right, the vote ${c.fields.filter((f) => f.voteRight).length} of 4.`
          : `${model}: the samples never disagreed with the temperature-0 answer.`}
      </Status>
    </Panel>
  );
}

const KS = [1, 3, 5, 9, 15, 25, 41];

/** Lab: how often a majority of k independent answers is right, and what errors that repeat do to it. */
export function JuryLab() {
  const [p, setP] = useState(0.7);
  const [same, setSame] = useState(0);
  const cap = 1 - same;
  const needed = samplesNeeded(p, 0.95 / cap);
  return (
    <Panel title="When a vote helps">
      <div className="grid gap-2 sm:grid-cols-2">
        <Slider label="Chance one answer is right" value={p} min={0.05} max={0.95} step={0.05} onChange={setP} format={(v) => v.toFixed(2)} />
        <Slider label="Questions it always gets wrong the same way" value={same} min={0} max={0.5} step={0.05} onChange={setSame} format={(v) => `${Math.round(v * 100)}%`} />
      </div>
      <Note>
        Answers to the other questions are independent: each is right with the chance above. On the questions it always gets wrong, every sample
        gives the same wrong answer, so no vote can fix them.
      </Note>
      <div className="mt-3 space-y-1" aria-label="Accuracy by number of answers">
        {KS.map((k) => (
          <Bar key={k} label={`${k} answer${k > 1 ? "s" : ""}`} value={cap * majority(p, k)} max={1} display={pct(cap * majority(p, k))}
            color={majority(p, k) < p ? "var(--color-rose-400)" : "var(--color-sky-400)"} />
        ))}
      </div>
      <div className="mt-3 grid grid-cols-2 gap-2">
        <Stat label="one answer" value={pct(cap * p)} />
        <Stat label="answers for 95%" value={needed === null ? "never" : String(needed)} tone={needed === null ? "bad" : "neutral"}
          sub={needed === null ? (cap < 0.95 ? `the vote can't pass ${pct(cap)}` : "each answer must be right more often than not") : `${needed} times the tokens of one answer`} />
      </div>
      <Status>
        At {p.toFixed(2)} per answer{same ? ` with ${Math.round(same * 100)}% always wrong` : ""}: one answer {pct(cap * p)}, a vote of 5 {pct(cap * majority(p, 5))}, of 41 {pct(cap * majority(p, 41))}.
      </Status>
    </Panel>
  );
}

const SIGNALS: { value: Signal; label: string }[] = [
  { value: "agree", label: "samples agreeing" },
  { value: "prob", label: "token probability" },
];

/** Lab: two ways to pick which temperature-0 fields a person should check, compared at the same review budget. */
export function ReviewLab() {
  const [model, setModel] = useState<ModelName>(QWEN);
  const [budget, setBudget] = useState(100);
  const [signal, setSignal] = useState<Signal>("agree");
  const rows = useMemo(() => signalRows(model), [model]);
  const r = { agree: review(model, "agree", budget), prob: review(model, "prob", budget) };
  const sure = rows.filter((x) => !x.ok && x.prob > 0.9);
  const sent = useMemo(() => rows.map((x, k) => ({ ...x, k })).sort((a, b) => a[signal] - b[signal] || a.k - b.k).slice(0, budget), [rows, signal, budget]);
  return (
    <Panel title="Which answers to check">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Slider label="Fields a person checks" value={budget} min={0} max={rows.length} step={1} onChange={(v) => setBudget(Math.round(v))} format={(v) => `${Math.round(v)} of ${rows.length}`} />
      </div>
      <DataTable label="Both signals at this budget" head={["least confident first, by", "AUC", "wrong fields caught", "missed"]}
        rows={SIGNALS.map((s) => [s.label, r[s.value].auc === null ? "no wrong fields" : r[s.value].auc!.toFixed(3), r[s.value].caught, r[s.value].wrong - r[s.value].caught])} />
      <DataTable label="By agreement" head={["samples agreeing with temperature 0", "fields", "right", "wrong"]}
        rows={[0, 1, 2, 3].map((k) => [k, rows.filter((x) => x.agree === k).length, rows.filter((x) => x.agree === k && x.ok).length, rows.filter((x) => x.agree === k && !x.ok).length])} />
      <div className="mt-3">
        <Segmented label="Show the fields sent first by" value={signal} options={SIGNALS} onChange={setSignal} />
      </div>
      <DataTable label="Sent to review" head={["ticket", "prompt", "field", "answer", "samples agreeing", "probability", ""]}
        rows={sent.slice(0, 8).map((x) => {
          const f = cases(model).find((c) => c.combo === x.combo && c.ticket === x.ticket)!.fields[FIELDS.indexOf(x.field)]!;
          return [TICKETS[x.ticket]!.id, comboLabel(x.combo), x.field, show(f.greedy), x.agree, x.prob < 0 ? "unreadable" : x.prob.toFixed(3), x.ok ? "right" : "wrong"];
        })} />
      <Note>The first {Math.min(8, sent.length)} of {sent.length}. Wrong with a probability over 0.9: {sure.length} fields{sure.length ? `, all ${sure.every((x) => x.combo[5] === "1") ? "from reasoning-first prompts" : "kinds of prompt"}` : ""}.</Note>
      <Status>
        {r.agree.wrong
          ? `${model}, checking ${budget} of ${rows.length} fields: agreement catches ${r.agree.caught} of ${r.agree.wrong} wrong fields, token probability ${r.prob.caught}.`
          : `${model}: none of its ${rows.length} temperature-0 fields is wrong, so there is nothing to catch.`}
      </Status>
    </Panel>
  );
}
