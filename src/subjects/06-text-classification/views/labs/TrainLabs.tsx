/** Concept labs for Module 06, step 3 (training the head, regularisation, baselines, label budget). */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { LossChart, PALETTE } from "../../../05-how-models-learn/views/labs/LossChart";
import { argmax, predictProba, trainSoftmax, type SoftmaxModel } from "../../classifier";
import { M06, Y, acc, method, pct, vectors } from "../../data/lesson";
import { DataTable, Note, Status } from "./shared";

/** Lab: train the head in the browser on the 400 real training vectors. */
export function GdLab() {
  const [epochs, setEpochs] = useState(100);
  const [lr, setLr] = useState(2);
  const [m, setM] = useState<SoftmaxModel | null>(null);
  const [ran, setRan] = useState("");
  const X = vectors();
  const score = (from: number, y: number[]) => acc(y.map((_, i) => argmax(predictProba(m!, X[from + i]!))), y);
  return (
    <Panel title="Train the head on 400 real MiniLM vectors (runs in your browser)">
      <div className="grid gap-3 sm:grid-cols-2">
        <Slider label="Epochs" value={epochs} min={10} max={300} step={10} onChange={setEpochs} />
        <Slider label="Learning rate" value={lr} min={0.1} max={10} step={0.1} onChange={setLr} />
      </div>
      <button
        type="button"
        onClick={() => {
          setM(trainSoftmax(X.slice(0, 400), Y.train, 10, { epochs, lr }));
          setRan(`${epochs} epochs at lr ${lr}`);
        }}
        className="mt-3 rounded-lg bg-cyan-500 px-3 py-1.5 text-sm font-semibold text-slate-950 hover:bg-cyan-400"
      >
        Train
      </button>
      {m && (
        <>
          <LossChart label="Training loss" xMax={Math.max(1, m.lossHistory.length - 1)} yMin={0} yMax={2.4} xLabel="epoch" series={[{ label: "training loss", points: m.lossHistory.map((l, i) => [i, l] as [number, number]), color: PALETTE[1]! }]} />
          <div className="grid grid-cols-2 gap-2">
            <Stat label="training accuracy" value={pct(score(0, Y.train), 2)} />
            <Stat label="validation accuracy" value={pct(score(400, Y.val), 2)} tone="good" />
          </div>
        </>
      )}
      <Status>{m ? `${ran}: loss ${m.lossHistory[0]!.toFixed(4)} → ${m.lossHistory.at(-1)!.toFixed(4)}.` : "Not trained yet. With zero weights every label gets 10%, so the loss will start at ln 10 = 2.3026."}</Status>
      <Note>Plain gradient descent, all 400 queries in every step. The test split isn&apos;t used here: it is for the end.</Note>
    </Panel>
  );
}

/** Lab: the recorded C sweeps. */
export function SweepLab() {
  const [f, setF] = useState<"minilm" | "tfidf">("minilm");
  const s = M06[f].sweep;
  const best = M06[f].best;
  const line = (k: "train" | "val" | "test") => s.map((r) => [Math.log10(r.C), r[k]] as [number, number]);
  const bestTest = s.reduce((b, r) => (r.test > b.test ? r : b));
  return (
    <Panel title="Regularisation strength against accuracy (recorded)">
      <Segmented label="Features" value={f} options={[{ value: "minilm", label: "MiniLM vectors" }, { value: "tfidf", label: "TF-IDF" }]} onChange={setF} />
      <LossChart
        label="Accuracy against C" xMin={-2} xMax={4} yMin={0.75} yMax={1} xLabel="C (log scale)" xFormat={(v) => `10^${v.toFixed(1)}`}
        series={[
          { label: "train", points: line("train"), color: PALETTE[5]!, dashed: true },
          { label: "validation", points: line("val"), color: PALETTE[0]!, dots: true },
          { label: "test", points: line("test"), color: PALETTE[2]!, dots: true, dim: true },
        ]}
      />
      <Status>Validation picks C = {best.C} ({pct(best.val)}): test {pct(best.test, 2)}. The best test score in the sweep is {pct(bestTest.test, 2)} at C = {bestTest.C}, but you may not choose by it.</Status>
      <Note>C is scikit-learn&apos;s inverse regularisation: a large C means weak regularisation. The grid was extended to 10,000 after TF-IDF&apos;s first choice landed on the edge (1,000).</Note>
    </Panel>
  );
}

/** Lab: where the TF-IDF baseline and the embedding head differ. */
export function BaselineLab() {
  const t = method("tfidf").pred;
  const m = method("minilm").pred;
  const [kind, setKind] = useState<"emb" | "tf">("emb");
  const rows = Y.test.map((y, i) => ({ i, y })).filter(({ i, y }) => (kind === "emb" ? m[i] === y && t[i] !== y : t[i] === y && m[i] !== y));
  return (
    <Panel title="TF-IDF against MiniLM vectors: who gets what">
      <Segmented label="Show queries that" value={kind} options={[{ value: "emb", label: "only MiniLM + head gets right" }, { value: "tf", label: "only TF-IDF gets right" }]} onChange={setKind} />
      <ul className="mt-2 space-y-1 text-sm text-slate-300">
        {rows.slice(0, 8).map(({ i, y }) => (
          <li key={i} className="border-b border-slate-800 py-1">
            “{M06.texts.test[i]}” <span className="font-mono text-xs text-slate-400">{M06.labels[y]!.id}; the other said {M06.labels[(kind === "emb" ? t : m)[i]!]!.id}</span>
          </li>
        ))}
      </ul>
      <Status>{rows.length} of 400 test queries are right only for {kind === "emb" ? "MiniLM + head" : "TF-IDF"}. Overall: TF-IDF {pct(acc(t), 2)}, MiniLM + head {pct(acc(m), 2)}.</Status>
    </Panel>
  );
}

/** Lab: accuracy against the number of labelled examples (20 random draws each). */
export function BudgetLab() {
  const b = M06.budget;
  const [k, setK] = useState(3);
  const r = b[k]!;
  const lx = (n: number) => Math.log2(n);
  return (
    <Panel title="How many labels do you need? (recorded, mean of 20 random draws)">
      <LossChart
        label="Test accuracy against labelled queries per class" xMin={0} xMax={Math.log2(40)} yMin={0.3} yMax={0.9} xLabel="labels per class (log scale)" xFormat={(v) => (2 ** v).toFixed(0)}
        series={[
          { label: "MiniLM + head", points: b.map((x) => [lx(x.n), x.minilm.mean]), color: PALETTE[0]!, dots: true },
          { label: "TF-IDF + head", points: b.map((x) => [lx(x.n), x.tfidf.mean]), color: PALETTE[2]!, dots: true },
          { label: "zero-shot (no labels)", points: [[0, M06.zero_shot.minilm.descriptions.test], [Math.log2(40), M06.zero_shot.minilm.descriptions.test]], color: PALETTE[4]!, dashed: true },
        ]}
      />
      <Slider label="Labelled queries per class" value={k} min={0} max={b.length - 1} onChange={setK} format={(v) => String(b[v]!.n)} />
      <DataTable label="Label budget" head={["method", "mean", "worst draw", "best draw"]} rows={[["MiniLM + head", pct(r.minilm.mean), pct(r.minilm.min), pct(r.minilm.max)], ["TF-IDF + head", pct(r.tfidf.mean), pct(r.tfidf.min), pct(r.tfidf.max)]]} />
      <Status>{r.n} per class ({r.n * 10} labels): MiniLM + head {pct(r.minilm.mean)}, TF-IDF {pct(r.tfidf.mean)}.</Status>
    </Panel>
  );
}
