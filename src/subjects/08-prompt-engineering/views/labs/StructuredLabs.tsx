/** Concept labs for Module 08, lesson 5 (structured). Answers and token probabilities are the 8-ticket extraction
 *  recordings (Ollama 0.40.18); reading, checking and the schema's mask are computed in the browser. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { MODELS, type ModelName } from "../../data/lesson";
import { answers, COMBO_LABEL, fieldsRight, GROUPS, groupStats, mask, overrides, problems, readJson, schemaFor, stepRuns, TICKETS, X, type GroupId } from "../../data/structured";
import { DataTable, Note, Pick, Status } from "./shared";

const MODEL_OPTIONS = MODELS.map((m) => ({ value: m, label: m }));
const FIELDS = ["category", "amount", "currency", "urgent"] as const;
const comboName = (c: string) => `${c[1] === "1" ? "system role, " : ""}${c[3] === "1" ? "2 examples" : "no examples"}`;

/** Lab: one recorded answer read three ways and checked against the schema; the group's counts beside it. */
export function ReadLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const [group, setGroup] = useState<GroupId>("c0s0");
  const [broken, setBroken] = useState(false);
  const [i, setI] = useState(0);
  const all = useMemo(() => answers(model, group), [model, group]);
  const list = useMemo(() => (broken ? all.filter((a) => problems(readJson(a.out).value).length) : all), [all, broken]);
  const s = useMemo(() => groupStats(model, group), [model, group]);
  const a = list[Math.min(i, list.length - 1)];
  const read = a ? readJson(a.out) : null;
  const found = read ? problems(read.value) : [];
  const right = a && read ? fieldsRight(read.value, TICKETS[a.ticket]!.gold) : [];
  const gold = a ? TICKETS[a.ticket]!.gold : null;
  return (
    <Panel title="What came back">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={(v) => { setModel(v); setI(0); }} />
        <Segmented label="Prompt" value={group} options={GROUPS.map((g) => ({ value: g.id, label: g.label }))} onChange={(v) => { setGroup(v); setI(0); }} />
      </div>
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        <Toggle label="Only answers that break the schema" checked={broken} onChange={(v) => { setBroken(v); setI(0); }} />
        {list.length > 1 && <Slider label="Answer" value={Math.min(i, list.length - 1)} min={0} max={list.length - 1} onChange={(v) => setI(Math.round(v))} format={(v) => `${v + 1} of ${list.length}`} />}
      </div>
      {a && read && gold ? (
        <>
          <Note>
            Ticket {TICKETS[a.ticket]!.id}, {comboName(a.combo)}, sample {a.sample} ({a.sample === 0 ? "temperature 0" : "temperature 0.8"}): {TICKETS[a.ticket]!.text}
          </Note>
          <pre aria-label="Answer as recorded" className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-slate-200">{a.out}</pre>
          <DataTable
            label="Reading the answer"
            head={["reader", "finds JSON"]}
            rows={[
              ["JSON.parse as written", read.how === "as written" ? "yes" : "no"],
              ["after removing a ``` fence", read.how === "as written" || read.how === "fence removed" ? "yes" : "no"],
              ["last {…} block", read.how ? "yes" : "no"],
            ]}
          />
          <DataTable
            label="Fields"
            head={["field", "answer", "ticket's answer", ""]}
            rows={FIELDS.map((f, j) => [f, found.length ? "—" : JSON.stringify((read.value as Record<string, unknown>)[f]), JSON.stringify(gold[f]), found.length ? "" : right[j] ? "right" : "wrong"])}
          />
          {found.length > 0 && <Note>Breaks the schema: {found.join("; ")}.</Note>}
        </>
      ) : (
        <Note>No answer in this group breaks the schema.</Note>
      )}
      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="JSON as written" value={`${s.asWritten} of ${s.n}`} />
        <Stat label="after any reader" value={`${s.found} of ${s.n}`} />
        <Stat label="fit the schema" value={`${s.valid} of ${s.n}`} tone={s.valid === s.n ? "good" : "warn"} />
        <Stat label="fields right, temperature 0" value={`${s.right0} of 128`} sub={`${s.tokens} output tokens per answer`} />
      </div>
      <Status>
        {model}, {GROUPS.find((g) => g.id === group)!.label}: JSON found in {s.found} of {s.n} answers ({s.asWritten} as written), {s.valid} fit the schema; {s.right0} of 128 fields right at temperature 0, {s.rightAll} of 512 over all samples.
      </Status>
    </Panel>
  );
}

const show = (t: string) => JSON.stringify(t).slice(1, -1);
const pct = (p: number) => (p < 0.0005 ? "<0.001" : p.toFixed(3));

/** Lab: a recorded run replayed token by token, with the model's own top 5 and what the schema allows. */
export function MaskLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const runs = stepRuns(model);
  const [key, setKey] = useState("r0f1c0s1:x7");
  const run = runs.includes(key) ? key : runs[0]!;
  const steps = X.steps[model][run]!;
  const over = useMemo(() => overrides(model, run), [model, run]);
  const [i, setI] = useState(over[0] ?? 0);
  const at = Math.min(i, steps.length - 1);
  const prefix = steps.slice(0, at).map((s) => s[0]).join("");
  const [tok, lp, top] = steps[at]!;
  const rows = mask(prefix, top, schemaFor(run));
  const next = over.find((o) => o > at) ?? over[0];
  const pick = (m: ModelName, k: string) => { setModel(m); setKey(k); setI(overrides(m, k)[0] ?? 0); };
  return (
    <Panel title="The mask, token by token">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={(m) => pick(m, stepRuns(m).includes(run) ? run : stepRuns(m)[0]!)} />
        <Pick label="Recorded run (temperature 0)" value={run} options={runs.map((k) => ({ value: k, label: `${COMBO_LABEL[k.split(":")[0]!]}, ticket ${k.split(":")[1]}` }))} onChange={(k) => pick(model, k)} />
      </div>
      <div className="mt-2 grid items-end gap-2 sm:grid-cols-[1fr_auto]">
        <Slider label="Token" value={at} min={0} max={steps.length - 1} onChange={(v) => setI(Math.round(v))} format={(v) => `${v + 1} of ${steps.length}`} />
        {over.length > 0 && (
          <button type="button" onClick={() => setI(next!)} className="rounded-lg bg-cyan-500 px-3 py-1.5 text-sm font-semibold text-slate-950 hover:bg-cyan-400">
            Next override
          </button>
        )}
      </div>
      <pre aria-label="Answer so far" className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-slate-200">
        {prefix}
        <span className={over.includes(at) ? "rounded bg-rose-500/30 text-rose-100" : "rounded bg-sky-500/30 text-sky-100"}>{tok}</span>
      </pre>
      <DataTable
        label="The model's top 5 at this token"
        head={["token", "model's probability", "schema allows", "share of the allowed shown"]}
        rows={rows.map((r) => [show(r.token) + (r.token === tok ? "  ← written" : ""), pct(r.p), r.allowed ? "yes" : "no", r.allowed ? pct(r.renormalised) : "—"])}
        active={rows.findIndex((r) => r.token === tok)}
      />
      {!rows.some((r) => r.token === tok) && <Note>The written token, {JSON.stringify(tok)} (model&apos;s probability {pct(Math.exp(lp))}), isn&apos;t among the model&apos;s top 5: everything the model preferred was ruled out.</Note>}
      <div className="mt-3 grid grid-cols-2 gap-2">
        <Stat label="overrides in this run" value={String(over.length)} tone={over.length > 1 ? "warn" : undefined} sub={over.map((o) => `#${o + 1}`).join(", ")} />
        <Stat label="written token, model's own probability" value={pct(Math.exp(lp))} tone={over.includes(at) ? "bad" : "good"} />
      </div>
      <Status>
        {model}, {COMBO_LABEL[run.split(":")[0]!]}, ticket {run.split(":")[1]}, token {at + 1}: {over.includes(at)
          ? `the schema ruled out the model's choice ${JSON.stringify(top[0]![0])} and ${JSON.stringify(tok)} was written instead.`
          : tok === top[0]![0]
            ? `the model's own top choice, ${JSON.stringify(tok)}, was allowed.`
            : `Ollama wrote ${JSON.stringify(tok)} instead of the model's choice ${JSON.stringify(top[0]![0])}, which this schema test allows: runtimes differ on whitespace.`}
      </Status>
      <Note>
        Probabilities are the model&apos;s own, recorded before the mask. The last column shares out only the allowed tokens among these five, so it
        overstates each one&apos;s share whenever allowed tokens outside the top 5 carry probability too. The schema&apos;s test is the exercise&apos;s;
        Ollama&apos;s grammar agreed with it on every recorded token except one newline (qwen, reasoning first, ticket x3, token 79).
      </Note>
    </Panel>
  );
}
