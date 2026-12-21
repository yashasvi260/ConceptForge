import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Stage } from "../../Stage";
import {
  averagePrecision, FEATURED, ndcgAt, overlap, precisionAt, QUERIES, randomExpected, recallAt, reciprocalRank, wilson, type TieMode,
} from "../../data/lesson";
import { AVGDL, BM25, bm25Scores, cell, INDEX, rankOf, rankOrder } from "../../data/bm25";
import { BM25_RANKS, DENSE, DENSE_RANKS, denseScores, vectors } from "../../data/dense";
import { ARTICLES, CHUNKING, cutCount, hitAt, SETTING, settingLabel, within } from "../../data/chunking";
import { allowedFor, exactTop, filterAgg, GOLD, graph, hnswSearch, INDEX as VINDEX, sweepRow } from "../../data/vectorIndex";
import { goldRanks, HYBRID, mcnemarExact, summarise } from "../../data/hybrid";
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

describe("BM25 in the browser matches the Python recording", () => {
  it("every question's gold rank and top 10 at the defaults", () => {
    QUERIES.forEach((q, i) => {
      const s = bm25Scores(q.q);
      const row = BM25.rows[i]!;
      expect(rankOf(s, q.gold), q.q).toBe(row.goldRank);
      expect(rankOrder(s).slice(0, 10), q.q).toEqual(row.top);
    });
  });
  it.each([[0, 0.75], [1.2, 0], [5, 1]] as const)("grid cell k1 = %s, b = %s", (k1, b) => {
    const ranks = QUERIES.map((q) => rankOf(bm25Scores(q.q, k1, b), q.gold));
    const c = cell(k1, b);
    expect(ranks.filter((r) => r === 1).length).toBe(c.all.hit1);
    expect(ranks.filter((r) => r <= 10).length).toBe(c.all.hit10);
    expect(ranks.reduce((s, r) => s + 1 / r, 0)).toBeCloseTo(c.all.rr, 5);
  });
  it("index statistics", () => {
    expect(INDEX.size).toBe(BM25.nTerms);
    expect(AVGDL).toBeCloseTo(BM25.avgdl, 9);
  });
});

describe("Module 09 BM25 labs", () => {
  it("terms lab: Hobson goes from 3rd to 1st, and a typed query works", () => {
    open("bm25-terms");
    expect(status()).toHaveTextContent("rank 1 with BM25, rank 3 with lesson 1's word overlap");
    fireEvent.change(screen.getByRole("textbox", { name: "Your own query" }), { target: { value: "independance of the colonies" } });
    expect(status()).toHaveTextContent("2 query terms after stop words; 1 appear in no paragraph");
  });
  it("curves lab: default saturation", () => {
    open("bm25-curves");
    expect(status()).toHaveTextContent("a second occurrence adds 0.38");
  });
  it("grid lab: tuned on A, reported on B", () => {
    open("bm25-grid");
    expect(status()).toHaveTextContent("Chosen on half A, k1 = 1.5, b = 0.75 scores 0.865 on half B; the defaults score 0.864 there.");
  });
});

describe("dense search in the browser matches the Python recording", () => {
  it("every question's gold rank and top 10 from the stored vectors", () => {
    QUERIES.forEach((q, i) => {
      const s = denseScores(i);
      const row = DENSE.rows[i]!;
      expect(rankOf(s, q.gold), q.q).toBe(row.goldRank);
      expect(rankOrder(s).slice(0, 10), q.q).toEqual(row.top);
      expect(Math.round(s[row.top[0]!]! * 1e4) / 1e4, q.q).toBe(row.topScores[0]);
    });
  });
  it("decodes unit vectors for 343 paragraphs, 500 questions and 100 unanswerable ones", () => {
    const v = vectors();
    expect([v.docs.length, v.queries.length, v.noAnswer.length]).toEqual([343, 500, 100]);
    for (const r of v.docs) expect(Math.hypot(...r)).toBeCloseTo(1, 9);
  });
  it("reproduces the worked comparison table", () => {
    const dense = content.lessons.dense!;
    const t = dense.worked.find((w) => w.kind === "table" && w.caption === "Dense against BM25 on 500 questions");
    if (!t || t.kind !== "table") throw new Error("no table");
    const row = (ranks: number[]) => [r3(ranks.filter((r) => r === 1).length / 500), r3(ranks.filter((r) => r <= 10).length / 500), r3(ranks.reduce((s, r) => s + 1 / r, 0) / 500)];
    expect(t.rows[1]!.slice(1)).toEqual(row(BM25_RANKS));
    expect(t.rows[2]!.slice(1)).toEqual(row(DENSE_RANKS));
    expect(t.rows[3]!.slice(1)).toEqual(row(DENSE_RANKS.map((d, i) => Math.min(d, BM25_RANKS[i]!))));
  });
});

describe("Module 09 dense labs", () => {
  it("search lab: Norman is 1st with dense and 305th with BM25; the model loads only when asked", () => {
    open("dense-search");
    expect(status()).toHaveTextContent("Gold paragraph (Normans ¶3): rank 1 with dense, rank 305 with BM25.");
    expect(screen.getByRole("button", { name: /Try your own query/ })).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "Your own query" })).toBeNull();
  });
  it("compare lab: who is ahead, by word overlap", () => {
    open("dense-compare");
    expect(screen.getByText("62")).toBeInTheDocument();
    expect(screen.getByText("107")).toBeInTheDocument();
    expect(screen.getByText("496/500")).toBeInTheDocument();
    const mrr = screen.getByRole("table", { name: "MRR by word overlap" });
    expect(mrr).toHaveTextContent("under 1/3 of its words310.2380.564");
    fireEvent.click(screen.getByRole("radio", { name: "both miss the top 10" }));
    expect(status()).toHaveTextContent("4 questions defeat both rankers.");
  });
  it("unanswerable lab: refusing below the median unanswerable top score", () => {
    open("dense-unanswerable");
    const cut = [...DENSE.noAnswer.map((r) => r.topScores[0]!)].sort((a, b) => a - b)[50]!;
    expect(cut).toBeCloseTo(0.515, 3);
    fireEvent.change(screen.getByRole("slider", { name: "Refuse below this top cosine" }), { target: { value: "0.52" } });
    expect(status()).toHaveTextContent(/Refusing below 0\.52 turns away \d+ of 100 unanswerable questions and \d+ of 500 answerable ones/);
  });
});

describe("chunking in the browser matches the Python recording", () => {
  it("10 articles with the recorded word counts", () => {
    expect(ARTICLES.map((a) => a.text.split(/\s+/).filter(Boolean).length)).toEqual(CHUNKING.articles.map((a) => a.words));
  });
  it.each(CHUNKING.settings.filter((s) => !s.titled && s.kind !== "articles").map((s) => [s.id, s] as const))("%s: chunk and cut counts", (_id, s) => {
    const kind = s.kind as "fixed" | "sentences" | "paragraphs";
    expect(cutCount(kind, s.size ?? 0, s.overlap)).toEqual({ cut: s.cut, nChunks: s.nChunks });
  });
  it("reproduces the worked budget table", () => {
    const t = content.lessons.chunking!.worked.find((w) => w.kind === "table" && w.caption === "Hit@5 against hits within a 512-word budget");
    if (!t || t.kind !== "table") throw new Error("no table");
    for (const row of t.rows) {
      const s = CHUNKING.settings.find((x) => !x.titled && settingLabel(x) === row[0])!;
      expect(row.slice(1), String(row[0])).toEqual([r3(hitAt(s.bm25, 5)), r3(hitAt(s.dense, 5)), r3(within(s.bm25, 512)), r3(within(s.dense, 512))]);
    }
  });
});

describe("Module 09 chunking labs", () => {
  it("chunk view: the norm answer is cut at 64 words without overlap and whole with 25%", () => {
    open("chunk-view");
    expect(status()).toHaveTextContent("No chunk holds the whole answer: it is cut in two. Over all 500 questions this setting makes 640 chunks and cuts 10 answers.");
    fireEvent.change(screen.getByRole("slider", { name: "Overlap" }), { target: { value: "0.25" } });
    expect(status()).toHaveTextContent("1 chunk holds the whole answer. Over all 500 questions this setting makes 849 chunks and cuts 0 answers.");
  });
  it("budget lab: the winner changes with the measure", () => {
    open("chunk-budget");
    expect(status()).toHaveTextContent("Best by answers within 512 words with dense search: 32 words, 50% overlap (0.920).");
    fireEvent.click(screen.getByRole("radio", { name: "hit@5" }));
    expect(status()).toHaveTextContent("Best by hit@5 with dense search: whole articles (0.962).");
    expect(SETTING.get("article")!.dense.every((r) => r[4] === 0)).toBe(true);
  });
  it("shape lab lists every untitled setting", () => {
    open("chunk-shape");
    expect(screen.getByRole("table", { name: "Settings" }).querySelectorAll("tbody tr")).toHaveLength(17);
  });
});

describe("vector index search in the browser matches the Python recording", () => {
  it.each(VINDEX.Ms.map((M) => [M] as const))("M = %i: every ef of the sweep, and greedy search alone", (M) => {
    for (const [ef, hits, comps, gold] of VINDEX.sweep[String(M)]!) expect([ef, ...sweepRow(M, ef)]).toEqual([ef, hits, comps, gold]);
    let top1 = 0;
    for (let qi = 0; qi < GOLD.length; qi++) top1 += hnswSearch(graph(M), qi, 1, { k: 1 }).ids[0] === exactTop(qi)[0] ? 1 : 0;
    expect(top1).toBe(VINDEX.greedyTop1[String(M)]);
  });
  it("every filter, method and ef", () => {
    for (const f of ["article", "random10", "random3"] as const)
      for (const ef of VINDEX.filterEfs)
        for (const m of ["pre", "post", "keep", "drop"] as const) expect([f, ef, m, ...filterAgg(f, ef, m)]).toEqual([f, ef, m, ...VINDEX.filters[f][String(ef)]![m]]);
  });
  it("the article filter is about 10% of the paragraphs", () => {
    const mean = GOLD.reduce((n, _g, qi) => n + allowedFor("article", qi).size, 0) / GOLD.length;
    expect(mean).toBeCloseTo(36, 0);
  });
});

describe("Module 09 vector index labs", () => {
  it("walk lab: ef = 10 finds the norm question's nearest paragraph, greedy search doesn't", () => {
    open("index-walk");
    expect(status()).toHaveTextContent("70 comparisons out of 343 paragraphs; found 8 of the exact top 10. The nearest paragraph was found.");
    fireEvent.change(screen.getByRole("slider", { name: "ef (results kept while searching)" }), { target: { value: "1" } });
    expect(status()).toHaveTextContent(/found 0 of the exact top 1\. The nearest paragraph was missed: the walk stopped at a local best\./);
  });
  it("trade-off lab: recall and cost per setting", () => {
    open("index-tradeoff");
    expect(status()).toHaveTextContent(/M = 8, ef = 10: 94\.4% of the exact top 10 in 83 comparisons per question, 4\.\d× fewer than exact search\./);
    fireEvent.click(screen.getByRole("radio", { name: "32" }));
    expect(status()).toHaveTextContent("M = 8, ef = 32: 99.4% of the exact top 10 in 150 comparisons per question");
  });
  it("filter lab: post-filtering starves under a random filter", () => {
    open("index-filter");
    expect(status()).toHaveTextContent("Post-filtering returns 0.86 of 10 results on average with this filter; exact search of the allowed paragraphs returns all 10 in 34 comparisons.");
    fireEvent.click(screen.getByRole("radio", { name: "the question's own article" }));
    expect(status()).toHaveTextContent("Post-filtering returns 8.30 of 10 results");
  });
});

const r6 = (x: number) => Math.round(x * 1e6) / 1e6;
describe("hybrid fusion in the browser matches the Python recording", () => {
  it("every question's gold rank under each fusion at α = 0.5 and k = 60", () => {
    for (const m of ["raw", "minmax", "z", "rrf"] as const) expect(goldRanks(m), m).toEqual(HYBRID.ranks[m]);
  });
  it("every weight of the sweep, all three rescalings", () => {
    HYBRID.alphas.forEach((a, i) => {
      for (const n of ["raw", "minmax", "z"] as const) {
        const [h1, h10, rr] = summarise(goldRanks(n, a));
        expect([h1, h10, r6(rr)], `${n} α = ${a}`).toEqual(HYBRID.sweep[n][i]!.all);
      }
    });
  });
  it("every k of RRF", () => {
    HYBRID.ks.forEach((k, i) => {
      const [h1, h10, rr] = summarise(goldRanks("rrf", 0.5, k));
      expect([h1, h10, r6(rr)], `k = ${k}`).toEqual(HYBRID.rrfK[i]!.all);
    });
  });
  it("exact McNemar p equals the worked table's", () => {
    expect(mcnemarExact(21, 2)).toBeCloseTo(6.604194641113281e-5, 15);
    expect(mcnemarExact(25, 40)).toBeCloseTo(0.08168153394154005, 12);
    expect(mcnemarExact(0, 0)).toBe(1);
  });
});

describe("Module 09 hybrid labs", () => {
  it("scores lab: RRF moves the Acre gold paragraph to 2nd, z-score keeps it 1st", () => {
    open("hybrid-scores");
    expect(status()).toHaveTextContent("Gold paragraph (Normans ¶27): rank 2 fused; rank 1 with BM25 and 5 with dense search.");
    fireEvent.click(screen.getByRole("radio", { name: "z-score" }));
    expect(status()).toHaveTextContent("rank 1 fused");
  });
  it("sweep lab: z-score peaks near the middle; RRF below BM25 at hit@1", () => {
    open("hybrid-sweep");
    expect(status()).toHaveTextContent("all 500, MRR: BM25 alone 0.874, dense alone 0.804, RRF (k = 60) 0.870; z-score fusion peaks at α = 0.60 with 0.912.");
    fireEvent.click(screen.getByRole("radio", { name: "hit@1" }));
    expect(status()).toHaveTextContent("hit@1: BM25 alone 0.822, dense alone 0.716, RRF (k = 60) 0.792");
  });
  it("paired lab: z-score against BM25, then RRF", () => {
    open("hybrid-paired");
    expect(status()).toHaveTextContent("At hit@1, z-score, α = 0.5 alone is right on 21 questions and BM25 alone on 2: exact McNemar p = 0.000066.");
    fireEvent.change(screen.getByRole("combobox", { name: "Ranking" }), { target: { value: "rrf" } });
    expect(status()).toHaveTextContent("RRF, k = 60 alone is right on 25 questions and BM25 alone on 40: exact McNemar p = 0.082.");
  });
});
