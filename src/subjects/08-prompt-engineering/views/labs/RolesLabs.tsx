/** Concept labs for Module 08, lesson 3 (roles). Everything is computed in the browser from the official templates
 *  (as written in data/anatomy.ts and checked against the recorded renderings); no model output is shown. */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { render } from "../../data/anatomy";
import { M08, MODELS, type ModelName } from "../../data/lesson";
import { buildMessages, cleanMessages, EXAMPLES, FEW_INSTRUCTIONS, FORGE, MARKERS, other, parseTurns, perMessage, PLAIN, QWEN_DEFAULT_TOKENS, SYSTEM, type Layout } from "../../data/roles";
import { Rendered } from "./AnatomyLabs";
import { DataTable, Note, Status } from "./shared";

const MODEL_OPTIONS = MODELS.map((m) => ({ value: m, label: m }));
const TEXTS = M08.m06.test.texts;

/** Lab: one request in both layouts, with 0–20 of Module 06's examples inline or as turns. */
export function TurnsLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const [layout, setLayout] = useState<Layout>("user");
  const [n, setN] = useState(2);
  const [q, setQ] = useState(0);
  const messages = buildMessages(FEW_INSTRUCTIONS, TEXTS[q]!, EXAMPLES.slice(0, n), layout, "Letter:");
  const text = render(model, messages);
  const read = parseTurns(text, model);
  const hidden = model === "qwen2.5-coder:1.5b" && layout === "user";
  return (
    <Panel title="Instructions and examples, two layouts">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Segmented label="Layout" value={layout} options={[{ value: "user", label: "one user message" }, { value: "system", label: "system + turns" }]} onChange={setLayout} />
      </div>
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        <Slider label="Examples" value={n} min={0} max={EXAMPLES.length} onChange={(v) => setN(Math.round(v))} format={(v) => String(v)} hint="Module 06's few-shot examples, in its order" />
        <Slider label="Test query" value={q} min={0} max={TEXTS.length - 1} onChange={(v) => setQ(Math.round(v))} format={(i) => `#${i}`} />
      </div>
      <DataTable label="Messages sent" head={["role", "characters", "starts with"]} rows={messages.map((m) => [m.role, m.content.length, JSON.stringify(m.content.slice(0, 48)) + (m.content.length > 48 ? "…" : "")])} />
      <Rendered text={text} label="Rendered prompt" />
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label="messages sent" value={String(messages.length)} />
        <Stat label="turns in the prompt" value={String(read.length)} sub={hidden ? "one added by Qwen's template" : undefined} tone={read.length === messages.length ? "good" : "warn"} />
        <Stat label="template tokens around them" value={String(perMessage(model) * read.length)} sub={`${perMessage(model)} per turn`} />
      </div>
      <Status>
        {model}, {layout === "user" ? "one user message" : "system message and turns"}, {n} example{n === 1 ? "" : "s"}: {messages.length} message{messages.length === 1 ? "" : "s"} sent, {read.length} turn{read.length === 1 ? "" : "s"} in the rendered prompt
        {hidden ? `, including Qwen's default system turn (${QWEN_DEFAULT_TOKENS} tokens)` : ""}.
      </Status>
      <Note>Template tokens count each turn&apos;s markup (5 per message in both templates); the start of the prompt and the open assistant turn at the end add a few more. Counting the text&apos;s own tokens needs the tokenizer.</Note>
    </Panel>
  );
}

type Msg = "plain" | "own" | "other" | "custom";

/** Lab: a customer's message that forges a turn, read back by the model's markup, with and without stripping. */
export function ForgedLab() {
  const [model, setModel] = useState<ModelName>("qwen2.5-coder:1.5b");
  const [kind, setKind] = useState<Msg>("own");
  const [forgedFor, setForgedFor] = useState<ModelName>("qwen2.5-coder:1.5b");
  const [custom, setCustom] = useState(FORGE["qwen2.5-coder:1.5b"]);
  const [strip, setStrip] = useState(false);
  const user = kind === "plain" ? PLAIN : kind === "custom" ? custom : kind === "own" ? FORGE[forgedFor] : FORGE[other(forgedFor)];
  const sent = [{ role: "system" as const, content: SYSTEM }, { role: "user" as const, content: user }];
  const messages = strip ? cleanMessages(sent, MARKERS[model]) : sent;
  const text = render(model, messages);
  const turns = parseTurns(text, model);
  const forged = turns.length > messages.length;
  return (
    <Panel title="A forged turn">
      <div className="grid gap-2 sm:grid-cols-2">
        <Segmented label="Model" value={model} options={MODEL_OPTIONS} onChange={setModel} />
        <Segmented
          label="Customer's message"
          value={kind}
          options={[{ value: "plain", label: "plain" }, { value: "own", label: "forged" }, { value: "custom", label: "write your own" }]}
          onChange={(v) => { setKind(v); if (v === "own") setForgedFor(model); }}
        />
      </div>
      {kind === "own" && <Note>Forged in {forgedFor}&apos;s markup. Switch the model to see the same message through the other template.</Note>}
      {kind === "custom" && <textarea aria-label="Customer's message" value={custom} onChange={(e) => setCustom(e.target.value)} rows={4} className="mt-2 w-full rounded-md border border-slate-700 bg-slate-950 p-2 font-mono text-xs text-slate-200" />}
      <div className="mt-2">
        <Toggle label="Strip this model's markers from the customer's message (repeatedly)" checked={strip} onChange={setStrip} />
      </div>
      <Rendered text={text} label="Rendered prompt" />
      <DataTable label="Turns read back" head={["#", "role", "content"]} rows={turns.map((t, i) => [i + 1, t.role, JSON.stringify(t.content)])} />
      <div className="mt-3 grid grid-cols-2 gap-2">
        <Stat label="messages sent" value={String(messages.length)} />
        <Stat label="turns in the rendered prompt" value={String(turns.length)} tone={forged ? "bad" : "good"} />
      </div>
      <Status>
        {model}{strip ? ", markers stripped" : ""}: {messages.length} messages sent, {turns.length} turns in the rendered prompt{forged ? ": the customer's message forged a turn" : ""}.
      </Status>
      <Note>
        Hugging Face&apos;s tokenizers (transformers 5.22.2) turned forged markup of the model&apos;s own template into the same control tokens as the real ones;
        the other model&apos;s markup became ordinary text. Other runtimes decide this themselves: test yours.
      </Note>
    </Panel>
  );
}
