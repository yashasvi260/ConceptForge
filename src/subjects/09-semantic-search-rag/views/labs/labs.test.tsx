import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Stage } from "../../Stage";
import {
  averagePrecision, FEATURED, ndcgAt, overlap, precisionAt, QUERIES, randomExpected, recallAt, reciprocalRank, wilson, type TieMode,
} from "../../data/lesson";
import { content } from "../../deep";
import { steps } from "../../steps";

const open = (view: string) => render(<Stage step={{ ...steps[0]!, view }} stepIndex={0} />);
const status = () => screen.getByRole("status");
const lesson = content.lessons["search-task"]!;
const table = (prefix: string) => {
  const t = lesson.worked.find((w) => w.kind === "table" && w.caption.startsWith(prefix));
  if (!t || t.kind !== "table") throw new Error(`no worked table ${prefix}`);
  return t.rows;
};
const r3 = (x: number) => Math.round(x * 1000) / 1000;

describe("Module 09 lesson data", () => {
  it("has 500 questions over 343 paragraphs, and the featured questions exist", () => {
    expect(QUERIES).toHaveLength(500);
    expect(FEATURED[0]).toBe(QUERIES.findIndex((q) => q.q.startsWith("What year did King Sigismund")));
  });
  it("gold ranks agree with the tie counts", () => {
    for (const q of QUERIES) {
      expect(q.goldRank).toBeGreaterThan(q.above);
      expect(q.goldRank).toBeLessThanOrEqual(q.above + q.tied);
    }
  });
});

describe("the labs' metrics reproduce the worked tables", () => {
  it("one question, two judgments", () => {
    const w = QUERIES[FEATURED[0]!]!;
    const ranked = (grades: Map<number, number>) => Array.from({ length: Math.max(...grades.keys()) }, (_, i) => grades.get(i + 1) ?? 0);
    const strict = ranked(new Map([[w.goldRank, 1]]));
    const graded = ranked(new Map([[w.goldRank, 2], ...w.looseRanks.map((r) => [r, 1] as [number, number])]));
    const judged = [2, ...w.loose.map(() => 1)];
    const row = (g: number[], total: number, grades: number[]) => [
      g[0]! > 0 ? 1 : 0, r3(recallAt(g, 10, total)), r3(precisionAt(g, 10)), r3(reciprocalRank(g)), r3(averagePrecision(g, total)), r3(ndcgAt(g, 10, grades)),
    ];
    const want = table("One question");
    expect(row(strict, 1, [1])).toEqual(want.map((r) => r[1]));
    expect(row(graded, judged.length, judged)).toEqual(want.map((r) => r[2]));
  });
  it("five rankings of the 500 questions", () => {
    const rows = table("Five rankings");
    const asRow = (s: { hitAt: number; mrr: number; ndcg10: number }, hit1: number) => [r3(hit1), r3(s.hitAt), r3(s.mrr), r3(s.ndcg10)];
    const r = randomExpected(10);
    expect(asRow(r, randomExpected(1).hitAt)).toEqual(rows[0]!.slice(1));
    (["against", "shuffle", "for"] as TieMode[]).forEach((m, i) => expect(asRow(overlap(m, 10), overlap(m, 1).hitAt)).toEqual(rows[i + 1]!.slice(1)));
  });
  it("the Wilson interval quoted in the lesson", () => {
    const [lo, hi] = wilson(471, 500);
    expect([r3(lo), r3(hi)]).toEqual([0.918, 0.959]);
  });
});

describe("Module 09 labs", () => {
  it("ranking lab: the Warsaw question puts the gold paragraph second", () => {
    open("task-ranking");
    expect(status()).toHaveTextContent("The gold paragraph (Warsaw ¶7) is at rank 2");
    expect(status()).toHaveTextContent("1 of them ranked above the gold one");
  });
  it("metrics lab: the default ranking and a click", () => {
    open("task-metrics");
    // ranks 1 (grade 1) and 2 (grade 2) relevant, one more relevant never retrieved
    expect(status()).toHaveTextContent("2 of 3 relevant documents are in the top 10");
    fireEvent.click(screen.getByRole("button", { name: "rank 1: grade 1" }));
    fireEvent.click(screen.getByRole("button", { name: "rank 1: grade 2" }));
    expect(status()).toHaveTextContent("1 of 2 relevant documents are in the top 10");
    fireEvent.click(screen.getByRole("button", { name: "rank 2: grade 2" }));
    expect(status()).toHaveTextContent("0 of 1 relevant documents are in the top 10");
  });
  it("rankers lab: tie rules move the score", () => {
    open("task-rankers");
    expect(status()).toHaveTextContent("471 of 500 questions: recall@10 0.942, 95% interval 0.918–0.959");
    expect(status()).toHaveTextContent("between 0.898 and 0.984");
    fireEvent.click(screen.getByRole("radio", { name: "for the gold" }));
    expect(status()).toHaveTextContent("recall@10 0.984");
  });
});
