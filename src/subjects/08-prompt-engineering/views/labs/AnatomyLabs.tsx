/** Concept labs for Module 08, lesson 1 (what the model actually reads). Template renderings and token lists are
 *  recorded from the models' own tokenizers; Ollama's numbers are Module 06's recorded runs. */
import { useMemo, useState } from "react";
import { Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { cost, partCounts, partsOf, promptFor, render, SPECIAL } from "../../data/anatomy";
import { KINDS, M08, MODELS, PARTS, type ModelName, type PartName, type PromptKind } from "../../data/lesson";
import { DataTable, Note, Pick, Status } from "./shared";

const MODEL_OPTIONS = MODELS.map((m) => ({ value: m, label: m }));
const KIND_LABEL: Record<PromptKind, string> = { names: "category names", descriptions: "names with descriptions", letters: "lettered descriptions", fewshot: "lettered, 20 examples" };
const KIND_OPTIONS = KINDS.map((k) => ({ value: k, label: `${k}: ${KIND_LABEL[k]}` }));
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const show = (s: string) => s.replace(/\n/g, "↵\n");

/** A rendered prompt with the template's special tokens picked out. */
export function Rendered({ text, label }: { text: string; label: string }) {
  return (
    <pre aria-label={label} className="mt-2 max-h-72 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs text-slate-200">
      {show(text).split(SPECIAL).map((piece, i) => (i % 2 ? <span key={i} className="rounded bg-amber-500/20 text-amber-200">{piece}</span> : <span key={i}>{piece}</span>))}
    </pre>
  );
}

/** Lab: the same conversation through each model's template, recorded cases or your own messages. */
export function TemplateLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const cases = M08.templates.models[model].cases;
  const [caseId, setCaseId] = useState("system-user");
  const [own, setOwn] = useState(false);
  const [system, setSystem] = useState("You route bank messages.");
  const [withSystem, setWithSystem] = useState(true);
  const [user, setUser] = useState("My card has not arrived.");
  const [thinking, setThinking] = useState(false);
  const c = cases.find((x) => x.id === caseId) ?? cases[0]!;
  const content = c.content_tokens.reduce((s, n) => s + n, 0);
  const ownText = render(model, [...(withSystem ? [{ role: "system" as const, content: system }] : []), { role: "user" as const, content: user }], true, thinking && model === "gemma4:12b");
  return (
    <Panel title="What the model reads">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={(m) => setModel(m)} />
        <Segmented label="Messages" value={own ? "own" : "recorded"} options={[{ value: "recorded", label: "recorded cases" }, { value: "own", label: "write your own" }]} onChange={(v) => setOwn(v === "own")} />
      </div>
      {!own ? (
        <>
          <div className="mt-2">
            <Pick label="Conversation" value={c.id} options={cases.map((x) => ({ value: x.id, label: x.label }))} onChange={setCaseId} />
          </div>
          <DataTable label="Messages sent" head={["role", "content"]} rows={c.messages.map((m) => [m.role, JSON.stringify(m.content)])} />
          <Rendered text={c.text} label="Rendered prompt" />
          <div aria-label="Tokens" className="mt-2 flex flex-wrap gap-1">
            {c.tokens.map((t, i) => (
              <span key={i} data-testid="token-chip" className={`rounded border px-1 font-mono text-[11px] ${SPECIAL.test(t) ? "border-amber-500/50 text-amber-200" : "border-slate-700 text-slate-300"}`}>{show(t).replace(/ /g, "·")}</span>
            ))}
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2">
            <Stat label="tokens" value={String(c.tokens.length)} />
            <Stat label="from your messages" value={String(content)} />
            <Stat label="added by the template" value={String(c.tokens.length - content)} tone="warn" />
          </div>
          <Status>
            {model}, {c.label}: {c.tokens.length} tokens, {c.tokens.length - content} of them added by the template.
          </Status>
        </>
      ) : (
        <>
          <div className="mt-2 grid gap-2">
            <Toggle label="Send a system message" checked={withSystem} onChange={setWithSystem} />
            {withSystem && <textarea aria-label="System message" value={system} onChange={(e) => setSystem(e.target.value)} rows={2} className="w-full rounded-md border border-slate-700 bg-slate-950 p-2 text-sm text-slate-200" />}
            <textarea aria-label="User message" value={user} onChange={(e) => setUser(e.target.value)} rows={2} className="w-full rounded-md border border-slate-700 bg-slate-950 p-2 text-sm text-slate-200" />
            {model === "gemma4:12b" && <Toggle label="Thinking on" checked={thinking} onChange={setThinking} />}
          </div>
          <Rendered text={ownText} label="Rendered prompt" />
          <Status>{model}: {ownText.length} characters after templating, {(withSystem ? system.length : 0) + user.length} of them yours.</Status>
          <Note>Rendered in your browser by the templates you write in the exercise, which match the official ones. Counting tokens needs the model&apos;s tokenizer, so token counts are shown for the recorded cases only.</Note>
        </>
      )}
      <Note>↵ marks a newline. Highlighted pieces are special tokens: each is one token in the model&apos;s vocabulary ({M08.templates.models[model].vocab.toLocaleString("en-US")} tokens).</Note>
    </Panel>
  );
}

const PART_COLOUR: Record<PartName, string> = {
  instruction: "text-sky-300", categories: "text-emerald-300", format: "text-violet-300", examples: "text-slate-400",
  message: "text-amber-200", "output indicator": "text-rose-300", template: "text-slate-500",
};

/** Lab: Module 06's prompts split into their parts, with each part's tokens for one test query. */
export function PartsLab() {
  const [model, setModel] = useState<ModelName>("gemma4:12b");
  const [kind, setKind] = useState<PromptKind>("descriptions");
  const [q, setQ] = useState(0);
  const content = promptFor(kind, q);
  const spans = partsOf(content);
  const counts = partCounts(model, kind, q);
  const total = PARTS.reduce((s, p) => s + (counts[p] ?? 0), 0);
  const ollama = M08.m06.runs[model][kind].pt[q]!;
  return (
    <Panel title="The parts of a prompt">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Tokenizer" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Pick label="Prompt" value={kind} options={KIND_OPTIONS} onChange={(k) => setKind(k as PromptKind)} />
      </div>
      <div className="mt-2">
        <Slider label="Test query" value={q} min={0} max={M08.m06.test.texts.length - 1} onChange={(v) => setQ(Math.round(v))} format={(i) => `#${i}`} hint={`“${M08.m06.test.texts[q]}”`} />
      </div>
      <pre aria-label="Prompt by part" className="mt-2 max-h-72 overflow-auto whitespace-pre-wrap rounded-md border border-slate-800 bg-slate-950 p-2 font-mono text-xs">
        {spans.map((s) => <span key={s.part} className={PART_COLOUR[s.part]}>{content.slice(s.start, s.end)}</span>)}
      </pre>
      <DataTable label="Tokens per part" head={["part", "tokens", "share"]} rows={PARTS.filter((p) => counts[p] !== undefined).map((p) => [p, counts[p]!, pct(counts[p]! / total)])} />
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="tokens, Hugging Face template" value={String(total)} />
        <Stat label="tokens, Ollama reported" value={String(ollama)} tone={ollama === total ? "good" : "bad"} />
        <Stat label="message" value={pct((counts.message ?? 0) / total)} sub="the only part that changes" />
      </div>
      <Status>
        {model}, {kind} prompt, query #{q}: {total} tokens, {counts.message} from the message; Ollama counted {ollama}.
      </Status>
      <Note>A token counts in the part holding its first character. The template part is everything outside the user&apos;s text: special tokens, role names{model === "qwen2.5-coder:1.5b" ? " and Qwen's default system prompt" : ""}.</Note>
    </Panel>
  );
}

/** Lab: tokens, time and accuracy of each prompt over Module 06's 400 test queries. */
export function CostLab() {
  const [n, setN] = useState(10000);
  const rows = useMemo(() => MODELS.flatMap((m) => KINDS.map((k) => ({ m, k, ...cost(m, k) }))), []);
  const [pick, setPick] = useState("gemma4:12b|fewshot");
  const sel = rows.find((r) => `${r.m}|${r.k}` === pick)!;
  const base = rows.find((r) => r.m === sel.m && r.k === "names")!;
  return (
    <Panel title="What each part costs (recorded, Ollama)">
      <DataTable
        label="Cost per prompt"
        head={["model", "prompt", "prompt tokens", "output tokens", "outside the message", "median time", "accuracy"]}
        rows={rows.map((r) => [r.m, r.k, r.promptTokens.toFixed(1), r.outputTokens.toFixed(2), pct(r.outsideMessage), `${r.medianMs} ms`, pct(r.accuracy)])}
        active={rows.indexOf(sel)}
      />
      <div className="mt-3 grid gap-2 sm:grid-cols-2">
        <Pick label="Prompt" value={pick} options={rows.map((r) => ({ value: `${r.m}|${r.k}`, label: `${r.m}, ${r.k}` }))} onChange={setPick} />
        <Slider label="Requests" value={n} min={1000} max={100000} step={1000} onChange={(v) => setN(Math.round(v))} format={(v) => v.toLocaleString("en-US")} />
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="prompt tokens" value={Math.round(sel.promptTokens * n).toLocaleString("en-US")} sub={`for ${n.toLocaleString("en-US")} requests`} />
        <Stat label="against the names prompt" value={`×${(sel.promptTokens / base.promptTokens).toFixed(2)}`} />
        <Stat label="accuracy change" value={`${((sel.accuracy - base.accuracy) * 100).toFixed(1)} points`} tone={sel.accuracy >= base.accuracy ? "good" : "bad"} />
      </div>
      <Status>
        {sel.m}, {sel.k}: {sel.promptTokens.toFixed(1)} prompt tokens per request ({pct(sel.outsideMessage)} of them the same in every request), {pct(sel.accuracy)} accurate against {pct(base.accuracy)} for the names prompt.
      </Status>
      <Note>Means over Module 06&apos;s 400 test queries, as recorded from Ollama {M08.m06.ollama} at temperature 0. Times are each request&apos;s total duration on the recording machine; Ollama counted the template&apos;s tokens in every prompt.</Note>
    </Panel>
  );
}
