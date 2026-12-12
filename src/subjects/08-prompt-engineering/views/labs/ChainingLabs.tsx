/** Concept labs for Module 08, lesson 8 (chaining). gemma4:12b's recorded two-step chain (Ollama 0.40.18, temperature 0),
 *  the checks between the steps run on every recorded extraction answer, and a search on the game of 24 scored by rules. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { MODELS, type ModelName } from "../../data/lesson";
import { breadth, CHAIN, chainCase, compact, gateStats, PUZZLES, search, showNums, showStep, STEP1_COMBO } from "../../data/chaining";
import { FIELDS } from "../../data/selfConsistency";
import { TICKETS } from "../../data/structured";
import { comboLabel } from "./SelfConsistencyLabs";
import { DataTable, Note, Pick, Status } from "./shared";

const MODEL_OPTIONS = MODELS.map((m) => ({ value: m, label: m }));
const QWEN: ModelName = "qwen2.5-coder:1.5b";
const Pre = ({ label, children }: { label: string; children: React.ReactNode }) => (
  <pre aria-label={label} className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-slate-200">{children}</pre>
);
const verdict = (p: string[] | null) => (p === null ? "not run" : p.length ? p.join(", ") : "pass");

/** Lab: one ticket through extract → checks → reply, with step 1 answered by either model. */
export function ChainLab() {
  const [model, setModel] = useState<ModelName>(CHAIN.model);
  const [ticket, setTicket] = useState(0);
  const c = chainCase(model, ticket);
  const json = c.x ? compact(c.x) : "";
  const [before, after] = c.prompt ? c.prompt.split(json) : ["", ""];
  return (
    <Panel title="Extract, check, reply">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Step 1 answered by" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Pick label="Ticket" value={String(ticket)} options={TICKETS.map((t, k) => ({ value: String(k), label: `${t.id}: ${t.text}` }))} onChange={(v) => setTicket(Number(v))} />
      </div>
      <Note>Step 1 is the extraction prompt with {comboLabel(STEP1_COMBO)}. Step 2 was recorded from {CHAIN.model} only.</Note>
      <section aria-label="Step 1: extract" className="mt-3">
        <h4 className="text-xs font-semibold text-slate-300">Step 1 · {model}, as written</h4>
        <Pre label="Step 1 answer">{c.out}</Pre>
        <p className="mt-1 text-xs text-slate-300">
          Read: <span className="font-mono">{c.x ? json : "can't be read"}</span>
          {c.wrong.length ? <span className="text-rose-300"> · wrong: {c.wrong.join(", ")}</span> : <span className="text-emerald-300"> · all four fields right</span>}
        </p>
      </section>
      <section aria-label="Checks after step 1" className="mt-2">
        <h4 className="text-xs font-semibold text-slate-300">Checks · can it be read, are its amount and currency in the message?</h4>
        <p className={`mt-1 text-sm ${c.problems.length ? "text-amber-300" : "text-emerald-300"}`}>{c.problems.length ? `Stopped: ${c.problems.join(", ")}. A person gets the ticket.` : "Pass: on to step 2."}</p>
      </section>
      {c.prompt && (
        <section aria-label="Step 2: reply" className="mt-2">
          <h4 className="text-xs font-semibold text-slate-300">Step 2 · its prompt, with step 1's values written back as JSON</h4>
          <Pre label="Step 2 prompt">{before}<mark className="rounded bg-sky-500/25 text-sky-100">{json}</mark>{after}</Pre>
          {c.reply ? (
            <>
              <Pre label="Step 2 reply">{c.reply}</Pre>
              <p className="mt-1 text-xs text-slate-300">Checks on the reply (repeats the amount, no number of its own, two sentences): {verdict(c.replyProblems)}</p>
              {model !== CHAIN.model && <Note>The same prompt {CHAIN.model}'s own step 1 produced, so this is the reply it recorded.</Note>}
            </>
          ) : (
            <Note>Not recorded: this prompt differs from the one {CHAIN.model}'s step 1 produced, and no model answered it. The reply would be written from these values{c.wrong.length ? `, including the wrong ${c.wrong.join(" and ")}` : ""}.</Note>
          )}
        </section>
      )}
      {c.tokens && c.ms && (
        <div className="mt-3 grid grid-cols-3 gap-2">
          <Stat label="step 1 tokens in / out" value={`${c.tokens[0]} / ${c.tokens[1]}`} />
          <Stat label="step 2 tokens in / out" value={`${c.tokens[2]} / ${c.tokens[3]}`} />
          <Stat label="both steps" value={`${c.ms[0] + c.ms[1]} ms`} sub={`${c.ms[0]} + ${c.ms[1]}`} />
        </div>
      )}
      <Status>
        {`${c.ticket.id}, step 1 by ${model}: ${c.wrong.length ? `${c.wrong.length} field${c.wrong.length > 1 ? "s" : ""} wrong` : "right"}; ${c.problems.length ? "stopped by the checks" : c.reply ? `reply ${verdict(c.replyProblems) === "pass" ? "passes its checks" : verdict(c.replyProblems)}` : "passes the checks, reply not recorded"}.`}
      </Status>
    </Panel>
  );
}

/** Lab: the checks between the steps, and lesson 7's agreement, as a gate on every recorded temperature-0 answer. */
export function GateLab() {
  const [model, setModel] = useState<ModelName>(QWEN);
  const [checks, setChecks] = useState(true);
  const [agree, setAgree] = useState(false);
  const s = useMemo(() => gateStats(model, { checks, agreement: agree }), [model, checks, agree]);
  const passedWrong = s.rows.filter((r) => !r.stop && r.wrong);
  const missed = FIELDS.map((f) => passedWrong.filter((r) => r.wrongFields.includes(f)).length);
  return (
    <Panel title="What the checks stop">
      <div className="grid gap-2 sm:grid-cols-3">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Toggle label="Checks: readable, amount and currency in the message" checked={checks} onChange={setChecks} />
        <Toggle label="Also stop where samples at 0.8 disagree (lesson 7)" checked={agree} onChange={setAgree} />
      </div>
      <DataTable label="Gate" head={["", "right answers", "wrong answers"]}
        rows={[["stopped (to a person)", s.rightStopped, s.wrongStopped], ["passed on to step 2", s.rightPassed, s.wrongPassed]]} />
      <Note>{s.answers} temperature-0 answers: 16 prompts × 8 tickets. An answer is wrong if any of its four fields is.</Note>
      {passedWrong.length > 0 && (
        <>
          <DataTable label="Wrong fields that got through" head={FIELDS as unknown as string[]} rows={[missed]} />
          <DataTable label="Wrong answers passed on" head={["ticket", "prompt", "wrong fields"]}
            rows={passedWrong.slice(0, 8).map((r) => [TICKETS[r.ticket]!.id, comboLabel(r.combo), r.wrongFields.join(", ")])} />
          <Note>The first {Math.min(8, passedWrong.length)} of {passedWrong.length}.</Note>
        </>
      )}
      <Status>
        {s.wrong
          ? `${model}: ${s.wrongStopped} of ${s.wrong} wrong answers stopped, ${s.rightStopped} right answers stopped with them; ${s.wrongPassed} wrong answers reach step 2.`
          : `${model}: none of its ${s.answers} answers is wrong${s.rightStopped ? `, but ${s.rightStopped} were stopped` : ", and the gate stopped none"}.`}
      </Status>
    </Panel>
  );
}

const NUMS = Array.from({ length: 13 }, (_, k) => ({ value: String(k + 1), label: String(k + 1) }));
const BS = [1, 2, 3, 5, 10];

/** Lab: a breadth-limited search on the game of 24: score every new state, keep the b best, three steps. */
export function SearchLab() {
  const [nums, setNums] = useState([1, 2, 4, 7]);
  const [b, setB] = useState(1);
  const r = useMemo(() => search(nums, b), [nums, b]);
  const all = useMemo(() => search(nums, 10_000), [nums]);
  const [curveOn, setCurveOn] = useState(false);
  return (
    <Panel title="Branch, score, keep the best">
      <div className="grid grid-cols-4 gap-2">
        {nums.map((n, k) => (
          <Pick key={k} label={`Number ${k + 1}`} value={String(n)} options={NUMS} onChange={(v) => setNums(nums.map((m, j) => (j === k ? Number(v) : m)))} />
        ))}
      </div>
      <div className="mt-2">
        <Slider label="States kept per step (b)" value={b} min={1} max={10} step={1} onChange={(v) => setB(Math.round(v))} format={(v) => String(Math.round(v))} />
      </div>
      <Note>Each step replaces two numbers by their sum, difference, product or quotient. The scorer stands in for the model's judgement: with two numbers left it checks whether they can make 24; with three it only prefers a number near 24.</Note>
      {r.levels.map((lv, s) => (
        <DataTable key={s} label={`Step ${s + 1}`} head={[`step ${s + 1}: ${lv.length} new states scored`, "numbers left", "score", ""]}
          rows={lv.slice(0, b + 2).map((c) => [c.path.map(showStep).join(", "), showNums(c.nums), Number.isInteger(c.value) ? c.value : c.value.toFixed(2), c.kept ? "kept" : "pruned"])} />
      ))}
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="result" value={r.path ? "24" : "not found"} tone={r.path ? "good" : "bad"} sub={r.path ? r.path.map(showStep).join(", ") : all.path ? "a wider search finds one" : "these numbers can't make 24"} />
        <Stat label="states scored" value={String(r.scored)} sub="each one a model call in tree of thoughts" />
        <Stat label="every state, no pruning" value={String(all.scored)} sub={all.path ? "finds 24" : "no way to 24"} />
      </div>
      <div className="mt-3">
        <Toggle label={`Run every one of the ${PUZZLES().length.toLocaleString("en")} puzzles`} checked={curveOn} onChange={setCurveOn} />
      </div>
      {curveOn && (
        <DataTable label="All puzzles" head={["b", "solved", "share", "states scored per puzzle"]}
          rows={[...new Set([...BS, b])].sort((p, q) => p - q).map((k) => {
            const x = breadth(k);
            return [k, x.solved, `${((100 * x.solved) / PUZZLES().length).toFixed(1)}%`, x.scored.toFixed(1)];
          })} />
      )}
      <Status>
        {`${showNums(nums)}, keeping ${b} per step: ${r.path ? `24 by ${r.path.map(showStep).join(", ")}` : "no way to 24 found"}, ${r.scored} states scored.`}
      </Status>
    </Panel>
  );
}
