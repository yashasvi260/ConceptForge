/** Concept labs for Module 06, step 4 (zero-shot). The live label-description editor is ../ZeroShotView. */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { IDS, M06, acc, confusion, fmt, pct, prf, type Wording } from "../../data/lesson";
import { DataTable, Note, Status } from "./shared";

/** Lab: three wordings of the same labels. */
export function WordingLab() {
  const [w, setW] = useState<Wording>("descriptions");
  const [m, setM] = useState<"minilm" | "mpnet">("minilm");
  const z = M06.zero_shot[m][w];
  const cm = confusion(z.pred);
  return (
    <Panel title="The wording of the labels is the model (recorded)">
      <Segmented label="Label wording" value={w} options={[{ value: "names", label: "names" }, { value: "template", label: "template" }, { value: "descriptions", label: "descriptions" }]} onChange={setW} />
      <Segmented label="Encoder" value={m} options={[{ value: "minilm", label: "MiniLM" }, { value: "mpnet", label: "mpnet" }]} onChange={setM} />
      <DataTable label="Label texts" head={["label", "text that is embedded", "recall"]} rows={IDS.map((l, k) => [l, z.texts[k]!, prf(cm, k).r.toFixed(2)])} />
      <Status>{m === "minilm" ? "MiniLM" : "mpnet"} with {w}: validation {pct(z.val)}, test {pct(z.test, 2)}.</Status>
      <Note>The descriptions were written once, before any result was seen, and not tuned afterwards.</Note>
    </Panel>
  );
}

/** Lab: what an NLI classifier costs as labels are added. */
export function NliCostLab() {
  const [n, setN] = useState(10);
  const nliMs = (M06.nli.ms / 10) * n;
  return (
    <Panel title="NLI needs one forward pass per label; embeddings need one per message">
      <Slider label="Labels" value={n} min={2} max={77} onChange={setN} />
      <div className="mt-2 grid grid-cols-2 gap-2">
        <Stat label="NLI passes per message" value={String(n)} sub={`≈ ${nliMs.toFixed(0)} ms (scaled from ${M06.nli.ms} ms at 10)`} tone="bad" />
        <Stat label="embedding passes per message" value="1" sub={`${M06.minilm.ms} ms with MiniLM + head (measured)`} tone="good" />
      </div>
      <DataTable
        label="Zero-shot accuracy"
        head={["method", "validation", "test"]}
        rows={[
          ["NLI, label names", pct(M06.nli.names.val), pct(M06.nli.names.test)],
          ["NLI, descriptions", pct(M06.nli.descriptions.val), pct(M06.nli.descriptions.test)],
          ["MiniLM, descriptions", pct(M06.zero_shot.minilm.descriptions.val), pct(M06.zero_shot.minilm.descriptions.test)],
        ]}
      />
      <Status>{n} labels: {n} passes per message, {fmt(400 * n)} for our 400 test queries.</Status>
      <Note>The time at other label counts is proportional scaling, not a measurement. One small NLI model on one task: a larger model or other hypotheses may do far better.</Note>
    </Panel>
  );
}

/** Lab: when does collecting labels beat writing descriptions? */
export function LabelsVsDescriptionsLab() {
  const [k, setK] = useState(2);
  const r = M06.budget[k]!;
  const zs = M06.zero_shot.minilm.descriptions.test;
  return (
    <Panel title="Descriptions or labels? (MiniLM, recorded)">
      <Slider label="Labelled queries per class" value={k} min={0} max={M06.budget.length - 1} onChange={setK} format={(v) => String(M06.budget[v]!.n)} />
      <div className="mt-2 grid grid-cols-2 gap-2">
        <Stat label="zero-shot, 0 labels" value={pct(zs)} tone={zs >= r.minilm.mean ? "good" : "neutral"} />
        <Stat label={`trained head, ${r.n * 10} labels`} value={pct(r.minilm.mean)} tone={zs < r.minilm.mean ? "good" : "neutral"} sub={`${pct(r.minilm.min)} to ${pct(r.minilm.max)} by draw`} />
      </div>
      <Status>{r.n} per class: the head is {r.minilm.mean > zs ? "ahead" : "behind"} by {pct(Math.abs(r.minilm.mean - zs))}. With all 400 labels, class averages alone reach {pct(M06.minilm.centroid.test)} and the head {pct(acc(M06.minilm.test_probs.map((p) => p.indexOf(Math.max(...p)))), 2)}.</Status>
    </Panel>
  );
}
