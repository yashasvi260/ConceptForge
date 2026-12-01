/** Concept labs for Module 06, step 6 (calibration). The live three-method view is ../GenerativeView's ConfidenceView. */
import { useState } from "react";
import { Panel, Segmented, Slider, Stat } from "../../../../components/ui";
import { LossChart, PALETTE } from "../../../05-how-models-learn/views/labs/LossChart";
import { GEMMA, QWEN, Y, bins, ece, nll, pct, probsAt, scores, topOf } from "../../data/lesson";
import { Note, Status } from "./shared";

const SRC = [{ value: "minilm", label: "MiniLM + head" }, { value: GEMMA, label: "gemma4:12b" }, { value: QWEN, label: "qwen 1.5B" }];
const name = (id: string) => SRC.find((s) => s.value === id)!.label;

function Reliability({ id, T, split }: { id: string; T: number; split: "val" | "test" }) {
  const b = bins(topOf(probsAt(scores(id, split), T), Y[split]));
  return (
    <LossChart
      label="Accuracy against confidence" xMin={0} xMax={1} yMin={0} yMax={1} xLabel="confidence" xFormat={(v) => v.toFixed(2)}
      series={[
        { label: "perfect calibration", points: [[0, 0], [1, 1]], color: PALETTE[5]!, dashed: true },
        { label: `${name(id)} (10 bins)`, points: b.map((x) => [x.conf, x.acc]), color: PALETTE[0]!, dots: true },
      ]}
    />
  );
}

/** Lab: reliability diagram on the test split. */
export function ReliabilityLab() {
  const [id, setId] = useState<string>(GEMMA);
  const top = topOf(probsAt(scores(id, "test"), 1), Y.test);
  const conf = top.reduce((a, t) => a + t.conf, 0) / top.length;
  const ac = top.filter((t) => t.ok).length / top.length;
  return (
    <Panel title="Does 90% mean right 9 times in 10? (test split)">
      <Segmented label="Classifier" value={id} options={SRC} onChange={setId} />
      <Reliability id={id} T={1} split="test" />
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="average confidence" value={pct(conf)} />
        <Stat label="accuracy" value={pct(ac)} />
        <Stat label="ECE" value={ece(top).toFixed(3)} tone={ece(top) > 0.05 ? "bad" : "good"} />
      </div>
      <Status>{name(id)}: {pct(conf)} sure on average, right {pct(ac)} of the time: {Math.abs(conf - ac) < 0.02 ? "about calibrated" : conf > ac ? "overconfident" : "underconfident"}.</Status>
      <Note>Points below the dashed line are overconfident, above it underconfident. Small bins jump around.</Note>
    </Panel>
  );
}

/** Lab: temperature scaling, fitted by eye on validation. */
export function TemperatureLab() {
  const [id, setId] = useState<string>(GEMMA);
  const [T, setT] = useState(1);
  const zv = scores(id, "val");
  const pv = probsAt(zv, T);
  const pt = probsAt(scores(id, "test"), T);
  const curve = Array.from({ length: 40 }, (_, i) => 0.3 + i * 0.2).map((t) => [t, nll(probsAt(zv, t), Y.val)] as [number, number]);
  const best = curve.reduce((b, c) => (c[1] < b[1] ? c : b));
  return (
    <Panel title="Temperature scaling: choose T on validation">
      <Segmented label="Classifier" value={id} options={SRC} onChange={setId} />
      <LossChart label="Validation loss against temperature" xMax={8.1} yMin={0} yMax={2.5} xLabel="T" xFormat={(v) => v.toFixed(1)} series={[{ label: "validation NLL", points: curve, color: PALETTE[1]! }, { label: `your T = ${T}`, points: [[T, 0], [T, 2.5]], color: PALETTE[2]!, dashed: true }]} />
      <Slider label="Temperature T" value={T} min={0.3} max={8} step={0.1} onChange={setT} />
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="validation NLL" value={nll(pv, Y.val).toFixed(3)} />
        <Stat label="test ECE" value={ece(topOf(pt, Y.test)).toFixed(3)} />
        <Stat label="test accuracy" value={pct(topOf(pt, Y.test).filter((t) => t.ok).length / 400)} sub="T never changes it" />
      </div>
      <Status>{name(id)} at T = {T}: validation NLL {nll(pv, Y.val).toFixed(3)}; on this grid the lowest is near T = {best[0].toFixed(1)}.</Status>
    </Panel>
  );
}

/** Lab: answer only when confident (risk-coverage). */
export function CoverageLab() {
  const [id, setId] = useState("minilm");
  const [t, setT] = useState(0.7);
  const top = topOf(probsAt(scores(id, "test"), 1), Y.test);
  const order = [...top].sort((a, b) => b.conf - a.conf);
  let ok = 0;
  const pts = order.map((x, i) => [((ok += Number(x.ok)), (i + 1) / order.length), ok / (i + 1)] as [number, number]);
  const kept = top.filter((x) => x.conf >= t);
  const a = kept.filter((x) => x.ok).length / (kept.length || 1);
  return (
    <Panel title="Answer only when confident (test split)">
      <Segmented label="Classifier" value={id} options={SRC} onChange={setId} />
      <LossChart label="Accuracy against coverage" xMax={1} yMin={0.5} yMax={1} xLabel="share answered, most confident first" xFormat={(v) => v.toFixed(2)} series={[{ label: name(id), points: pts.slice(9), color: PALETTE[0]! }]} />
      <Slider label="Confidence threshold" value={t} min={0} max={1} step={0.01} onChange={setT} format={(v) => v.toFixed(2)} />
      <Status>Threshold {t.toFixed(2)}: {name(id)} answers {kept.length} of 400 ({pct(kept.length / 400)}) and is right on {kept.length ? pct(a) : "none"}; {400 - kept.length} go to a person.</Status>
      <Note>To pick a threshold for use, choose it on validation. This view shows the test split only so you can see the shape of the trade-off.</Note>
    </Panel>
  );
}
