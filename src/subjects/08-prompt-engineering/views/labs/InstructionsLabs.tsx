/** Concept labs for Module 08, lesson 2 (instructions). Every answer is recorded from Ollama at temperature 0
 *  (scripts/record-m08-instructions.mjs); parsing and scoring run here with the lesson's rules. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { answers, byIntent, compare, guardRow, LABELS, labelCounts, ladder, ORDER_VARIANT, promptText, run, stability, TRUTH } from "../../data/instructions";
import { M08, MODELS, ORDERS, type ModelName, type OrderName, type Variant } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const MODEL_OPTIONS = MODELS.map((m) => ({ value: m, label: m }));
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const N = TRUTH.length;

const LADDER = ["bare", "names", "descriptions"] as const;
type Rung = (typeof LADDER)[number];

/** Lab: bare → names → descriptions, with an exact or a lenient parser, and every answer readable. */
export function SpecificLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const [kind, setKind] = useState<Rung>("bare");
  const [lenient, setLenient] = useState(true);
  const [q, setQ] = useState(0);
  const rows = LADDER.map((k) => ({ k, ...ladder(model, k) }));
  const sel = rows.find((r) => r.k === kind)!;
  const n = lenient ? sel.parsed : sel.exact;
  const out = run(model, kind).out[q]!;
  const got = answers(model, kind, "test", lenient)[q];
  return (
    <Panel title="From vague to specific">
      <div className="grid gap-2 sm:grid-cols-3">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Segmented label="Prompt" value={kind} options={LADDER.map((k) => ({ value: k, label: k }))} onChange={setKind} />
        <Segmented label="Parser" value={lenient ? "lenient" : "exact"} options={[{ value: "exact", label: "exact match" }, { value: "lenient", label: "lenient" }]} onChange={(v) => setLenient(v === "lenient")} />
      </div>
      <DataTable
        label="Prompts compared"
        head={["prompt", "prompt tokens", "answer is only a category", "right"]}
        rows={rows.map((r) => [r.k, r.promptTokens.toFixed(1), r.onlyCategory, lenient ? r.parsed : r.exact])}
        active={LADDER.indexOf(kind)}
      />
      <div className="mt-3">
        <Slider label="Test query" value={q} min={0} max={N - 1} onChange={(v) => setQ(Math.round(v))} format={(i) => `#${i}`} hint={`right category: ${TRUTH[q]}`} />
      </div>
      <pre aria-label="Prompt sent" className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-slate-300">{promptText(kind, q)}</pre>
      <pre aria-label="Answer" className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-amber-200">{out}</pre>
      <p className="mt-1 text-xs text-slate-300">
        Parsed as <span className="font-mono">{got ?? "nothing"}</span>: {got === TRUTH[q] ? "right" : "wrong"}.
      </p>
      <Status>
        {model}, {kind} prompt, {lenient ? "lenient" : "exact-match"} parser: {n} of {N} right; {sel.onlyCategory} answers were a category alone.
      </Status>
      <Note>The lenient parser takes the category named first, as a whole word, ignoring case and spaces for underscores. Recorded from Ollama {M08.instructions.ollama} at temperature 0.</Note>
    </Panel>
  );
}

const ORDER_OPTIONS = [...ORDERS.map((o) => ({ value: o as string, label: o === "original" ? "original order" : o })), { value: "message-first", label: "message first" }];

/** Lab: the descriptions prompt in five category orders, and with the message first. */
export function OrderLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const [order, setOrder] = useState("original");
  const v: Variant = order === "message-first" ? "message-first" : ORDER_VARIANT[order as OrderName];
  const list = M08.instructions.orders[order === "message-first" ? "original" : (order as OrderName)];
  const pred = answers(model, v);
  const counts = labelCounts(pred);
  const c = compare(answers(model, "descriptions"), pred);
  const s = useMemo(() => stability(model), [model]);
  const acc = pred.filter((p, i) => p === TRUTH[i]).length / N;
  return (
    <Panel title="Same words, another order">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Pick label="Arrangement" value={order} options={ORDER_OPTIONS} onChange={setOrder} />
      </div>
      <div aria-label="Answers per category" className="mt-3 grid gap-1">
        {list.map((li, pos) => (
          <div key={li} className="flex items-center gap-2 text-xs">
            <span className="w-40 shrink-0 font-mono text-slate-300">{pos + 1}. {LABELS[li]}</span>
            <span className="relative h-3 flex-1 overflow-hidden rounded bg-slate-800">
              <span className={`absolute inset-y-0 left-0 rounded ${counts[li]! > 60 ? "bg-amber-400" : "bg-sky-400"}`} style={{ width: `${Math.min(100, (counts[li]! / 120) * 100)}%` }} />
              <span className="absolute inset-y-0 border-l border-slate-300/70" style={{ left: `${(40 / 120) * 100}%` }} />
            </span>
            <span className="w-8 shrink-0 text-right font-mono text-slate-400">{counts[li]}</span>
          </div>
        ))}
      </div>
      <Note>Categories in the order the prompt lists them. Each category has 40 test queries (the line); a bar far past it is a category the model over-uses.</Note>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="accuracy" value={pct(acc)} />
        <Stat label="answers changed" value={String(c.changed)} sub="against the original order" />
        <Stat label="became right / wrong" value={`${c.gained} / ${c.lost}`} tone={c.gained >= c.lost ? "good" : "bad"} />
      </div>
      <Status>
        {model}, {order === "message-first" ? "message first" : order === "original" ? "original order" : order}: {pct(acc)} accurate, {c.changed} answers differ from the original order ({c.gained} became right, {c.lost} wrong).
      </Status>
      <Note>
        Over the five category orders {model} scored {pct(s.lowest)} to {pct(s.highest)}; it gave the same answer in all five for {s.agree} of {N} queries, was right in all five for {s.allRight} and right at least once for {s.anyRight}.
      </Note>
    </Panel>
  );
}

/** Lab: the none guard on in-scope and out-of-scope queries. */
export function GuardLab() {
  const [model, setModel] = useState<ModelName>("gemma4:12b");
  const [on, setOn] = useState(true);
  const v = on ? "guard" : "descriptions";
  const g = guardRow(model, v);
  const intents = byIntent(model, v).sort((a, b) => b.total - b.none - (a.total - a.none) || a.intent.localeCompare(b.intent));
  const allCaught = intents.filter((r) => r.none === r.total).length;
  return (
    <Panel title="The none guard">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Toggle label="Guard: “If the message fits none of the categories, answer none.”" checked={on} onChange={setOn} />
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="in scope: right" value={pct(g.accuracy)} sub={`${g.inNone} answered none`} />
        <Stat label="out of scope: answered none" value={`${g.oosNone} of ${g.oos}`} tone={g.oosNone > g.oos / 2 ? "good" : "bad"} />
        <Stat label="out of scope: given a category" value={String(g.oosLabelled)} tone="warn" />
      </div>
      <div className="max-h-72 overflow-auto">
        <DataTable
          label="Out-of-scope intents"
          head={["intent", "answered none", "slipped through as"]}
          rows={intents.map((r) => [r.intent, `${r.none} of ${r.total}`, r.answers.join(", ") || "—"])}
        />
      </div>
      <Status>
        {model}, guard {on ? "on" : "off"}: {pct(g.accuracy)} right in scope, {g.oosNone} of {g.oos} out-of-scope queries answered none; all three caught for {allCaught} of {intents.length} intents.
      </Status>
      <Note>Out of scope: 3 test queries from each of the 67 BANKING77 intents outside our ten, chosen by a seeded shuffle before any model ran.</Note>
    </Panel>
  );
}
