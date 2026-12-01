import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { Stage } from "../../Stage";
import { GEMMA, METHODS, QWEN, Y, acc, bins, ece, mcnemar, method, nll, probsAt, scores, topOf, vectors, wilson } from "../../data/lesson";
import { content } from "../../deep";
import { steps } from "../../steps";

const open = (view: string) => render(<Stage step={{ ...steps[0]!, view }} stepIndex={0} />);
const status = () => screen.getByRole("status");
const slide = (name: string, value: number) => fireEvent.change(screen.getByRole("slider", { name }), { target: { value: String(value) } });
const pick = (name: string, value: string) => userEvent.selectOptions(screen.getByRole("combobox", { name }), value);

describe("Module 06 arithmetic agrees with the Python analysis", () => {
  it("accuracies", () => {
    expect(METHODS.map((m) => acc(m.pred))).toEqual([0.8075, 0.76, 0.8775, 0.9025, 0.9325, 0.885]);
  });
  it("ECE and temperature scaling", () => {
    expect(ece(topOf(probsAt(scores(GEMMA, "test"), 1), Y.test))).toBeCloseTo(0.1095, 3);
    expect(ece(topOf(probsAt(scores(GEMMA, "test"), 3.666), Y.test))).toBeCloseTo(0.0394, 3);
    expect(ece(topOf(probsAt(scores("minilm", "test"), 1), Y.test))).toBeCloseTo(0.0326, 2);
    expect(ece(topOf(probsAt(scores(QWEN, "test"), 1), Y.test))).toBeCloseTo(0.1862, 3);
    expect(nll(probsAt(scores(GEMMA, "test"), 1), Y.test)).toBeCloseTo(1.063, 2);
    expect(bins([{ conf: 1, ok: true }])).toHaveLength(1);
  });
  it("exact McNemar and Wilson", () => {
    expect(mcnemar(method("minilm").pred, method("gemma").pred)).toMatchObject({ onlyA: 27, onlyB: 30 });
    expect(mcnemar(method("minilm").pred, method("gemma").pred).p).toBeCloseTo(0.7914, 4);
    expect(mcnemar(method("bert").pred, method("minilm").pred).p).toBeCloseTo(0.0016, 4);
    expect(wilson(351, 400)[0]).toBeCloseTo(0.8417, 4);
  });
  it("decodes 1,000 unit vectors", () => {
    const v = vectors();
    expect(v).toHaveLength(1000);
    for (const i of [0, 500, 999]) expect(Math.hypot(...v[i]!)).toBeCloseTo(1, 1);
  });
});

describe("every view a lesson names exists", () => {
  const views = [...steps.map((s) => s.view), ...Object.values(content.lessons).flatMap((l) => l.concept.flatMap((c) => (c.lab ? [c.lab.view] : [])))];
  const live = ["zeroshot", "generative", "confidence", "compare"]; // covered by views.test.tsx, they need the Ollama provider
  it.each([...new Set(views)].filter((v) => !live.includes(v)))("%s renders", (v) => {
    const { container } = open(v);
    expect(container.textContent!.length).toBeGreaterThan(40);
  });
});

describe("Module 06 labs", () => {
  it("confusion matrix: 8 unknown_payment queries predicted as compromised", async () => {
    open("confusion");
    expect(status()).toHaveTextContent("MiniLM + head: 351 of 400 right (87.8%). Biggest confusion: 8 unknown_payment queries predicted as compromised.");
    await pick("Method", "gemma");
    expect(status()).toHaveTextContent("Biggest confusion: 11 unknown_payment queries predicted as compromised.");
  });
  it("precision and recall of one label", async () => {
    open("prf");
    expect(status()).toHaveTextContent("compromised: precision 34/44 = 0.773, recall 34/40 = 0.850, F1 0.810.");
    await pick("Label", "5");
    expect(status()).toHaveTextContent("declined: precision 38/38 = 1.000, recall 38/40 = 0.950");
  });
  it("base rate: at 1% three of four alerts are false", () => {
    open("base-rate");
    expect(status()).toHaveTextContent("At 10% of traffic, compromised alerts are right 77.3%");
    slide("Share of real traffic", 1);
    expect(status()).toHaveTextContent("right 23.6% of the time: of 10,000 messages, 85 true and 275 false alarms.");
  });
  it("interval", () => {
    open("interval");
    expect(status()).toHaveTextContent("351 of 400 right = 87.75%; 95% interval 84.2% to 90.6%");
  });
  it("head query, size, ready-made and encoder choice", async () => {
    const a = open("head-query");
    expect(status()).toHaveTextContent("Predicted lost_card at 52.0%; true label arrival. Wrong.");
    a.unmount();
    const b = open("head-size");
    expect(status()).toHaveTextContent("384 × 10 + 10 = 3,850 weights.");
    b.unmount();
    const c = open("ready-made");
    expect(status()).toHaveTextContent("373 of 400 right");
    await pick("Labels it may answer with", "77");
    expect(status()).toHaveTextContent("362 of 400 right");
    c.unmount();
    open("encoder-choice");
    expect(status()).toHaveTextContent("Within 10 ms, the most accurate is MiniLM + head");
    slide("Latency budget per query", 18);
    expect(status()).toHaveTextContent("the most accurate is BERT-Banking77");
  });
  it("trains in the browser from ln 10", async () => {
    open("gd");
    slide("Epochs", 300);
    await userEvent.click(screen.getByRole("button", { name: "Train" }));
    // The NumPy exercise ends at 0.3673 AFTER 299 updates too: the loss is recorded before each step.
    expect(status()).toHaveTextContent("300 epochs at lr 2: loss 2.3026 → 0.3673.");
    expect(screen.getByText("89.00%")).toBeInTheDocument();
  }, 30_000);
  it("sweep, baseline and label budget", async () => {
    const a = open("sweep");
    expect(status()).toHaveTextContent("Validation picks C = 100 (91.5%): test 87.75%. The best test score in the sweep is 88.50% at C = 1");
    await userEvent.click(screen.getByRole("radio", { name: "TF-IDF" }));
    expect(status()).toHaveTextContent("Validation picks C = 10000 (85.5%): test 80.75%. The best test score in the sweep is 84.00% at C = 100");
    a.unmount();
    const b = open("baseline");
    expect(status()).toHaveTextContent("48 of 400 test queries are right only for MiniLM + head.");
    b.unmount();
    open("budget");
    expect(status()).toHaveTextContent("8 per class (80 labels): MiniLM + head 81.7%, TF-IDF 63.5%.");
  });
  it("zero-shot wording, NLI cost and labels or descriptions", async () => {
    const a = open("wording");
    expect(status()).toHaveTextContent("MiniLM with descriptions: validation 75.0%, test 76.00%.");
    await userEvent.click(screen.getByRole("radio", { name: "template" }));
    expect(status()).toHaveTextContent("test 68.50%");
    a.unmount();
    const b = open("nli-cost");
    slide("Labels", 77);
    expect(status()).toHaveTextContent("77 labels: 77 passes per message, 30,800 for our 400 test queries.");
    b.unmount();
    open("labels-vs-descriptions");
    expect(status()).toHaveTextContent("4 per class: the head is behind by 0.6%.");
  });
  it("prompts, first tokens, answer bias and Flan-T5", async () => {
    const a = open("prompts");
    expect(status()).toHaveTextContent("gemma4:12b, names: 300 of 400 right, 0 answers");
    await userEvent.click(screen.getByRole("radio", { name: "few-shot" }));
    expect(status()).toHaveTextContent("355 of 400 right");
    a.unmount();
    const b = open("first-token");
    expect(status()).toHaveTextContent("“not” begins 2 different labels.");
    await pick("First token", "lost");
    expect(status()).toHaveTextContent("“lost” begins 1 different label.");
    b.unmount();
    const c = open("letter-bias");
    expect(status()).toHaveTextContent("most answered is J (pending_transfer), 150 times; each letter is right exactly 40 times. Accuracy 57.50%.");
    c.unmount();
    open("t5");
    await userEvent.click(screen.getByRole("radio", { name: "flan-t5-small" }));
    expect(status()).toHaveTextContent("google/flan-t5-small: 15 of 400 answers match no label; 21 different answers");
  });
  it("reliability, temperature and coverage", async () => {
    const a = open("reliability");
    expect(status()).toHaveTextContent("gemma4:12b: 99.4% sure on average, right 88.5% of the time: overconfident.");
    await userEvent.click(screen.getByRole("radio", { name: "qwen 1.5B" }));
    expect(status()).toHaveTextContent("underconfident");
    a.unmount();
    const b = open("temperature");
    expect(status()).toHaveTextContent(/lowest is near T = 3\.[57]\./);
    b.unmount();
    open("coverage");
    expect(status()).toHaveTextContent("Threshold 0.70: MiniLM + head answers 346 of 400 (86.5%) and is right on 93.1%; 54 go to a person.");
  });
  it("paired test, latency and cascade", async () => {
    const a = open("paired");
    expect(status()).toHaveTextContent("27 to 30, p = 0.7914. Too close to call on 400 queries.");
    await pick("Method B", "bert");
    expect(status()).toHaveTextContent("12 to 34, p = 0.0016. Unlikely to be luck.");
    a.unmount();
    const b = open("latency");
    expect(status()).toHaveTextContent("gemma4 3.57 hours on a GPU");
    expect(status()).toHaveTextContent("233 tokens each would cost $11.65 a day.");
    b.unmount();
    open("cascade");
    expect(status()).toHaveTextContent("Validation, threshold 0.4: 1.5% of queries go to gemma4, accuracy 92.00%");
    await userEvent.click(screen.getByRole("radio", { name: "test (score once)" }));
    slide("Confidence threshold", 0.7);
    expect(status()).toHaveTextContent("Test, threshold 0.7: 13.5% of queries go to gemma4, accuracy 91.50%");
  });
  it("leaderboard, errors, policy and choice", async () => {
    const a = open("leaderboard");
    expect(status()).toHaveTextContent("First by accuracy: BERT-Banking77 (93.25%");
    a.unmount();
    const b = open("errors");
    expect(status()).toHaveTextContent(/\d+ of 400 test queries are wrong for at least 6 of the 6 methods/);
    b.unmount();
    const c = open("policy");
    expect(status()).toHaveTextContent("Target 97%: answer at confidence 0.888 and above; test accuracy 95.8% on 283 queries, 117 to a person.");
    c.unmount();
    open("choose");
    expect(status()).toHaveTextContent("Start with: MiniLM + head.");
    await userEvent.click(screen.getByRole("switch", { name: /Labels change often/ }));
    expect(status()).toHaveTextContent("Start with: Prompt an LLM.");
  });
});
