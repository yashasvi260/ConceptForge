/** Concept labs for Module 06, step 7 (comparing methods). The live 3-way comparator is ../CompareView. */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { GEMMA, M06, METHODS, Y, acc, fmt, mcnemar, method, pct } from "../../data/lesson";
import { DataTable, METHOD_OPTIONS, Note, Pick, Status } from "./shared";

/** Lab: exact McNemar test between any two recorded methods. */
export function PairedLab() {
  const [a, setA] = useState("minilm");
  const [b, setB] = useState("gemma");
  const pa = method(a).pred;
  const pb = method(b).pred;
  const r = mcnemar(pa, pb);
  const both = Y.test.filter((y, i) => pa[i] === y && pb[i] === y).length;
  return (
    <Panel title="Compare two methods on the same 400 queries">
      <div className="grid gap-3 sm:grid-cols-2">
        <Pick label="Method A" value={a} options={METHOD_OPTIONS} onChange={setA} />
        <Pick label="Method B" value={b} options={METHOD_OPTIONS} onChange={setB} />
      </div>
      <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="both right" value={String(both)} />
        <Stat label="only A right" value={String(r.onlyA)} />
        <Stat label="only B right" value={String(r.onlyB)} />
        <Stat label="both wrong" value={String(400 - both - r.onlyA - r.onlyB)} />
      </div>
      <Status>
        {method(a).label} {pct(acc(pa), 2)} against {method(b).label} {pct(acc(pb), 2)}: {r.onlyA} to {r.onlyB}, p = {r.p.toFixed(4)}. {a === b ? "The same method." : r.p < 0.05 ? "Unlikely to be luck." : "Too close to call on 400 queries."}
      </Status>
      <Note>Exact McNemar test, two-sided. It looks only at the queries where exactly one method is right.</Note>
    </Panel>
  );
}

/** Lab: measured latency turned into machine time, plus a price the learner sets for hosted tokens. */
export function LatencyLab() {
  const [n, setN] = useState(100_000);
  const [price, setPrice] = useState(0.5);
  const g = M06.llm[GEMMA]!["letters/test"]!;
  const hours = (ms: number) => (n * ms) / 3_600_000;
  return (
    <Panel title="From milliseconds to machine hours">
      <div className="grid gap-3 sm:grid-cols-2">
        <Slider label="Messages per day" value={n} min={10_000} max={5_000_000} step={10_000} onChange={setN} format={fmt} />
        <Slider label="Assumed price per million tokens" value={price} min={0} max={5} step={0.05} onChange={setPrice} format={(v) => `$${v.toFixed(2)}`} hint="Your assumption, for a hosted model." />
      </div>
      <DataTable label="Latency and machine time" head={["method", "accuracy", "median ms", "hours per day"]} rows={METHODS.filter((m) => m.id !== "zs").map((m) => [m.label, pct(acc(m.pred), 2), m.ms, hours(m.ms).toFixed(2)])} />
      <Status>
        {fmt(n)} messages one at a time: MiniLM + head {hours(method("minilm").ms).toFixed(2)} hours on 4 CPU threads, gemma4 {hours(g.ms).toFixed(2)} hours on a GPU. At ${price.toFixed(2)} per million tokens, {fmt(g.prompt_tokens + g.output_tokens)} tokens each would cost ${((n * (g.prompt_tokens + g.output_tokens) * price) / 1e6).toFixed(2)} a day.
      </Status>
      <Note>Latencies are measured medians, one query at a time, with no batching. CPU methods ran on 4 threads, gemma4 on an RTX 5080: different hardware. Token counts are gemma4&apos;s own.</Note>
    </Panel>
  );
}

/** Lab: head first, gemma4 below a confidence threshold. */
export function CascadeLab() {
  const [t, setT] = useState(0.4);
  const [split, setSplit] = useState<"val" | "test">("val");
  const P = M06.minilm[`${split}_probs`];
  const g = M06.llm[GEMMA]![`letters/${split}`]!.pred;
  const y = Y[split];
  const head = P.map((r) => r.indexOf(Math.max(...r)));
  const up = P.map((r) => Math.max(...r) < t);
  const share = up.filter(Boolean).length / y.length;
  const mixed = head.map((h, i) => (up[i] ? g[i]! : h));
  const ms = M06.minilm.ms + share * M06.llm[GEMMA]![`letters/${split}`]!.ms;
  return (
    <Panel title="Cascade: the head answers, gemma4 takes the uncertain ones">
      <Segmented label="Split" value={split} options={[{ value: "val", label: "validation (choose here)" }, { value: "test", label: "test (score once)" }]} onChange={setSplit} />
      <Slider label="Confidence threshold" value={t} min={0} max={1} step={0.1} onChange={setT} format={(v) => v.toFixed(1)} />
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="head alone" value={pct(acc(head, y), 2)} />
        <Stat label="cascade" value={pct(acc(mixed, y), 2)} tone="good" />
        <Stat label="gemma4 alone" value={pct(acc(g, y), 2)} />
      </div>
      <Status>
        {split === "val" ? "Validation" : "Test"}, threshold {t.toFixed(1)}: {pct(share)} of queries go to gemma4, accuracy {pct(acc(mixed, y), 2)}, about {ms.toFixed(1)} ms per query on average.
      </Status>
    </Panel>
  );
}
