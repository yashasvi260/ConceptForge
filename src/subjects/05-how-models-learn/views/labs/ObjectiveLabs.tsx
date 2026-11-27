/** Concept labs for Module 05, step 1 (the next-token objective). GPT-2 numbers are real; curves are computed in the page. */
import { useState } from "react";
import { Bar, Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { TRAIN, fmt, show } from "../../data/training";

const OBJ = TRAIN.objective;
const BASE = TRAIN.baselines;
const pct = (p: number) => `${(100 * p).toFixed(p < 0.01 ? 2 : 1)}%`;
/** Perplexity from a loss: whole numbers once it passes 100 (the stored losses are rounded to 4 decimals). */
const ppl = (loss: number) => {
  const v = Math.exp(loss);
  return v > 100 ? fmt(Math.round(v)) : v.toFixed(1);
};

/* ------------------------------------------------------------------ the text is its own label */

/** Lab: one real sentence becomes 25 (context → next token) examples; GPT-2's real probability for each target. */
export function ShiftTargetsLab() {
  const rows = OBJ.rows;
  const [t, setT] = useState(15);
  const r = rows[t]!;
  return (
    <Panel title="Inputs and targets: the same text, shifted by one">
      <Slider label="Position" value={t} min={0} max={rows.length - 1} onChange={setT} format={(v) => `${v + 1} of ${rows.length}`} />
      <div className="mt-3 flex flex-wrap gap-1" aria-label="Tokens">
        {OBJ.tokens.map((tok, k) => (
          <span
            key={k}
            className={`rounded px-1.5 py-0.5 font-mono text-xs ${k <= t ? "bg-sky-500/25 text-sky-100" : k === t + 1 ? "bg-amber-500/30 text-amber-100 ring-1 ring-amber-400" : "bg-slate-800 text-slate-500"}`}
          >
            {tok.replace(/ /g, "␣")}
          </span>
        ))}
      </div>
      <table className="mt-3 w-full text-left text-xs">
        <caption className="sr-only">Inputs and targets</caption>
        <tbody className="font-mono">
          <tr>
            <th className="pr-2 font-normal text-slate-500">input</th>
            {rows.slice(Math.max(0, t - 3), t + 1).map((x, k) => (
              <td key={k} className="px-1 text-sky-200">{show(x.input)}</td>
            ))}
          </tr>
          <tr>
            <th className="pr-2 font-normal text-slate-500">target</th>
            {rows.slice(Math.max(0, t - 3), t + 1).map((x, k) => (
              <td key={k} className="px-1 text-amber-200">{show(x.target)}</td>
            ))}
          </tr>
        </tbody>
      </table>
      <p role="status" className="mt-2 text-sm text-slate-100">
        Example {t + 1}: from the {t + 1} blue tokens, predict {show(r.target)}. GPT-2 gave it {pct(r.p_target)} (rank {r.rank}), loss {r.loss.toFixed(3)}.
      </p>
      <p className="mt-1 text-xs text-slate-400">
        {OBJ.tokens.length} tokens give {rows.length} examples, all scored in one forward pass because the causal mask hides the future. A full {fmt(BASE.tokens)}-token window gives {fmt(BASE.predictions)}. Their mean, {OBJ.hf_loss.toFixed(3)}, is what Hugging Face returns for <code>labels=input_ids</code>.
      </p>
    </Panel>
  );
}

/* ------------------------------------------------------------------ cross-entropy: −ln p */

const W = 300;
const H = 140;
const PMIN = 1e-4;
const LMAX = -Math.log(PMIN);
const xOf = (p: number) => 28 + ((Math.log10(p) + 4) / 4) * (W - 36);
const yOf = (l: number) => 8 + (1 - l / LMAX) * (H - 28);

/** Lab: the loss curve −ln p, with GPT-2's 25 real predictions on it. */
export function CeCurveLab() {
  const [e, setE] = useState(-1);
  const p = 10 ** e;
  const loss = -Math.log(p);
  const curve = Array.from({ length: 81 }, (_, k) => 10 ** (-4 + k / 20)).map((q) => `${xOf(q).toFixed(1)},${yOf(-Math.log(q)).toFixed(1)}`).join(" ");
  return (
    <Panel title="Cross-entropy: the cost of the probability given to the right token">
      <Slider label="p(right token)" value={e} min={-4} max={0} step={0.05} onChange={setE} format={() => p.toPrecision(3)} />
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 w-full" role="img" aria-label="Loss −ln p against p on a log scale">
        <polyline points={curve} fill="none" stroke="var(--color-slate-400)" strokeWidth={1.5} />
        {OBJ.rows.map((r, k) => (
          <circle key={k} cx={xOf(Math.max(r.p_target, PMIN))} cy={yOf(r.loss)} r={2.5} fill="var(--color-amber-400)" opacity={0.8} />
        ))}
        <circle cx={xOf(p)} cy={yOf(loss)} r={5} fill="none" stroke="var(--color-sky-300)" strokeWidth={2} />
        {[1e-4, 1e-3, 1e-2, 0.1, 1].map((q) => (
          <text key={q} x={xOf(q)} y={H - 4} fontSize={9} textAnchor="middle" fill="var(--color-slate-500)">{q}</text>
        ))}
        {[0, 2, 4, 6, 8].map((v) => (
          <text key={v} x={20} y={yOf(v) + 3} fontSize={9} textAnchor="end" fill="var(--color-slate-500)">{v}</text>
        ))}
      </svg>
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="loss (nats)" value={loss.toFixed(3)} tone={loss < 1 ? "good" : loss < 4 ? "warn" : "bad"} />
        <Stat label="loss (bits)" value={(loss / Math.LN2).toFixed(3)} />
        <Stat label="vs p = 0.5" value={`${(loss / Math.LN2).toFixed(1)}×`} sub="cost of a coin flip" />
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        p = {p.toPrecision(3)} → loss {loss.toFixed(3)} nats ({(loss / Math.LN2).toFixed(3)} bits).
      </p>
      <p className="mt-1 text-xs text-slate-400">Curve computed in the page; amber dots are GPT-2&apos;s 25 real predictions on the sentence. Halving p always adds ln 2 = 0.693, wherever you start.</p>
    </Panel>
  );
}

/* ------------------------------------------------------------------ baselines */

const LADDER = [
  { key: "uniform", label: "Uniform guess", note: `ln ${fmt(TRAIN.config.vocab)}: every token equally likely. Computed, no model.` },
  { key: "untrained", label: "Untrained GPT-2", note: "Same architecture, random weights (std 0.02). Random logits aren't flat, so it does slightly worse than uniform." },
  { key: "shuffled", label: "GPT-2, shuffled text", note: "Trained GPT-2 reading the same 1,024 tokens in random order: it bets on grammar that isn't there." },
  { key: "unigram", label: "Word counts", note: `Each token's frequency in the rest of the book (${fmt(BASE.unigram_total)} tokens, add-one smoothing). No context at all.` },
  { key: "trained", label: "Trained GPT-2", note: "GPT-2 small reading the real text, with up to 1,023 tokens of context." },
] as const;
type Unit = "nats" | "bits" | "ppl";

/** Lab: five real losses on the same 1,023 predictions, in nats, bits or perplexity. */
export function LossBaselinesLab() {
  const [unit, setUnit] = useState<Unit>("nats");
  const [sel, setSel] = useState<(typeof LADDER)[number]["key"]>("trained");
  const conv = (l: number) => (unit === "nats" ? l : unit === "bits" ? l / Math.LN2 : Math.exp(l));
  const disp = (l: number) => (unit === "ppl" ? ppl(l) : conv(l).toFixed(3));
  const max = conv(BASE.untrained);
  const item = LADDER.find((x) => x.key === sel)!;
  const l = BASE[sel];
  return (
    <Panel title={`Five losses on the first ${fmt(BASE.tokens)} tokens of Pride and Prejudice`}>
      <Segmented label="Unit" value={unit} options={[{ value: "nats", label: "nats / token" }, { value: "bits", label: "bits / token" }, { value: "ppl", label: "perplexity" }]} onChange={setUnit} />
      <div className="mt-3 space-y-1.5">
        {LADDER.map((x) => (
          <button key={x.key} type="button" aria-pressed={x.key === sel} onClick={() => setSel(x.key)} className="block w-full text-left">
            <Bar label={x.label} value={conv(BASE[x.key])} max={max} display={disp(BASE[x.key])} dim={x.key !== sel} color={x.key === "trained" ? "var(--color-emerald-400)" : "var(--color-sky-400)"} />
          </button>
        ))}
      </div>
      <p role="status" className="mt-2 text-sm text-slate-100">
        {item.label}: {BASE[sel].toFixed(3)} nats per token, perplexity {ppl(l)}.
      </p>
      <p className="mt-1 text-xs text-slate-400">{item.note}</p>
    </Panel>
  );
}

/* ------------------------------------------------------------------ per token vs per character */

/** Lab: the same GPT-2 losses per token and per character; only per-character numbers compare across tokenizers. */
export function PerCharLab() {
  const [text, setText] = useState<"page" | "sentence">("page");
  const [model, setModel] = useState<"trained" | "unigram" | "uniform">("trained");
  const predictions = text === "page" ? BASE.predictions : OBJ.rows.length;
  const chars = text === "page" ? BASE.chars - BASE.first_tokens[0]!.length : OBJ.rows.reduce((s, r) => s + r.target.length, 0);
  const perToken = text === "page" ? BASE[model] : model === "trained" ? OBJ.hf_loss : model === "uniform" ? BASE.uniform : null;
  const total = perToken === null ? null : perToken * predictions;
  const perChar = total === null ? null : total / chars;
  return (
    <Panel title="Per token or per character?">
      <div className="grid gap-3 sm:grid-cols-2">
        <Segmented label="Text" value={text} options={[{ value: "page", label: `first ${fmt(BASE.tokens)} tokens` }, { value: "sentence", label: "first sentence" }]} onChange={setText} />
        <Segmented label="Model" value={model} options={[{ value: "trained", label: "GPT-2" }, { value: "unigram", label: "word counts" }, { value: "uniform", label: "uniform" }]} onChange={setModel} />
      </div>
      {perToken === null || perChar === null ? (
        <p role="status" className="mt-3 text-sm text-slate-300">Word counts were only measured on the full page.</p>
      ) : (
        <>
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Stat label="chars / token" value={(chars / predictions).toFixed(2)} />
            <Stat label="perplexity / token" value={ppl(perToken)} />
            <Stat label="bits / char" value={(perChar / Math.LN2).toFixed(3)} tone="good" />
            <Stat label="perplexity / char" value={Math.exp(perChar).toFixed(2)} />
          </div>
          <p role="status" className="mt-2 text-sm text-slate-100">
            {fmt(predictions)} predictions × {perToken.toFixed(3)} nats = {total!.toFixed(1)} nats over {fmt(chars)} characters: {(perChar / Math.LN2).toFixed(3)} bits per character.
          </p>
        </>
      )}
      <p className="mt-1 text-xs text-slate-400">The total surprise is the same however you cut the text; dividing by tokens or by characters only changes the unit. A tokenizer with longer tokens has a higher per-token perplexity for the same model quality.</p>
    </Panel>
  );
}
