/** Concept labs for Module 06, step 8 (mini-project). */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat, Toggle } from "../../../../components/ui";
import { IDS, M06, METHODS, Y, acc, confusion, pct, prf, wilson } from "../../data/lesson";
import { DataTable, Note, Status } from "./shared";

/** Lab: every method with its interval and macro F1. */
export function LeaderboardLab() {
  const [by, setBy] = useState<"acc" | "ms">("acc");
  const rows = METHODS.map((m) => {
    const cm = confusion(m.pred);
    const [lo, hi] = wilson(Math.round(acc(m.pred) * 400), 400);
    return { m, a: acc(m.pred), lo, hi, f: IDS.reduce((s, _, k) => s + prf(cm, k).f1, 0) / 10 };
  }).sort((x, y) => (by === "acc" ? y.a - x.a : x.m.ms - y.m.ms));
  return (
    <Panel title="All methods on the same 400 test queries (recorded)">
      <Segmented label="Sort by" value={by} options={[{ value: "acc", label: "accuracy" }, { value: "ms", label: "latency" }]} onChange={setBy} />
      <DataTable label="Leaderboard" head={["method", "accuracy", "95% interval", "macro F1", "ms"]} rows={rows.map((r) => [r.m.label, pct(r.a, 2), `${pct(r.lo)}–${pct(r.hi)}`, r.f.toFixed(3), r.m.ms])} active={0} />
      <Status>First by {by === "acc" ? "accuracy" : "latency"}: {rows[0]!.m.label} ({pct(rows[0]!.a, 2)}, {rows[0]!.m.ms} ms).</Status>
      <Note>BERT-Banking77 was trained by its author on BANKING77&apos;s training data, far more than our 400 queries. Most intervals overlap. gemma4&apos;s time is on a GPU.</Note>
    </Panel>
  );
}

/** Lab: queries several methods get wrong, with the label in the dataset. */
export function ErrorLab() {
  const [n, setN] = useState(METHODS.length);
  const rows = Y.test.map((y, i) => ({ i, y, wrong: METHODS.filter((m) => m.pred[i] !== y).length })).filter((r) => r.wrong >= n);
  return (
    <Panel title="Read the errors: queries most methods get wrong">
      <Slider label="Wrong for at least this many of the 6 methods" value={n} min={1} max={METHODS.length} onChange={setN} />
      <ul className="mt-2 max-h-72 space-y-1 overflow-auto text-sm text-slate-300" tabIndex={0} aria-label="Misclassified queries">
        {rows.slice(0, 12).map(({ i, y }) => (
          <li key={i} className="border-b border-slate-800 py-1">
            “{M06.texts.test[i]}” <span className="font-mono text-xs text-slate-400">dataset label {IDS[y]}; BERT said {IDS[METHODS.find((m) => m.id === "bert")!.pred[i]!]}</span>
          </li>
        ))}
      </ul>
      <Status>{rows.length} of 400 test queries are wrong for at least {n} of the 6 methods.</Status>
      <Note>When every method disagrees with the label, read the label first: some of these look mislabelled or fit two labels.</Note>
    </Panel>
  );
}

/** Lab: automatic answers above a threshold that validation chose, the rest to a person. */
export function PolicyLab() {
  const [target, setTarget] = useState(97);
  const top = (p: number[][], y: number[]) => p.map((r, i) => ({ c: Math.max(...r), ok: r.indexOf(Math.max(...r)) === y[i] }));
  const v = top(M06.minilm.val_probs, Y.val);
  const t = top(M06.minilm.test_probs, Y.test);
  const accAt = (xs: typeof v, th: number) => {
    const k = xs.filter((x) => x.c >= th);
    return k.length ? k.filter((x) => x.ok).length / k.length : 0;
  };
  const good = v.map((x) => x.c).filter((th) => accAt(v, th) >= target / 100);
  const th = good.length ? Math.min(...good) : null;
  const kept = th === null ? [] : t.filter((x) => x.c >= th);
  return (
    <Panel title="A human-review policy: target accuracy in, workload out">
      <Slider label="Target accuracy for automatic answers" value={target} min={92} max={99} onChange={setTarget} format={(x) => `${x}%`} />
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="threshold (from validation)" value={th === null ? "none" : th.toFixed(3)} />
        <Stat label="answered on test" value={pct(kept.length / 400)} />
        <Stat label="accuracy on those" value={th === null ? "–" : pct(accAt(t, th))} tone={th !== null && accAt(t, th) >= target / 100 ? "good" : "warn"} />
      </div>
      <Status>{th === null ? `No threshold reaches ${target}% on validation.` : `Target ${target}%: answer at confidence ${th.toFixed(3)} and above; test accuracy ${pct(accAt(t, th))} on ${kept.length} queries, ${400 - kept.length} to a person.`}</Status>
      <Note>The threshold comes from 200 validation queries, so the test result can land below the target.</Note>
    </Panel>
  );
}

/** Lab: a decision rule that names the evidence behind it. */
export function ChooseLab() {
  const [labels, setLabels] = useState(true);
  const [fast, setFast] = useState(true);
  const [changing, setChanging] = useState(false);
  const [first, why] = changing
    ? ["Prompt an LLM", `labels change often, and a prompt changes without training: gemma4 reaches ${pct(acc(METHODS[5]!.pred), 2)} with no labelled data`]
    : labels
      ? fast
        ? ["MiniLM + head", `${pct(acc(METHODS[2]!.pred), 2)} at ${METHODS[2]!.ms} ms on a CPU`]
        : ["A fine-tuned encoder", `BERT-Banking77 is the most accurate here: ${pct(acc(METHODS[4]!.pred), 2)} at ${METHODS[4]!.ms} ms`]
      : fast
        ? ["Zero-shot embeddings", `${pct(acc(METHODS[1]!.pred), 2)} with no labels, then collect labels from the answers people correct`]
        : ["Prompt an LLM", `${pct(acc(METHODS[5]!.pred), 2)} with no labels, at ${METHODS[5]!.ms} ms on a GPU`];
  return (
    <Panel title="Where to start">
      <div className="grid gap-2 sm:grid-cols-3">
        <Toggle label="Labelled data" checked={labels} onChange={setLabels} description="a few hundred examples or more" />
        <Toggle label="Must be fast" checked={fast} onChange={setFast} description="milliseconds on a CPU" />
        <Toggle label="Labels change often" checked={changing} onChange={setChanging} description="new categories every week" />
      </div>
      <Status>Start with: {first}. Evidence: {why}.</Status>
      <Note>A starting point from one dataset. Whatever you pick, compare it with a TF-IDF baseline on your own validation data.</Note>
    </Panel>
  );
}
