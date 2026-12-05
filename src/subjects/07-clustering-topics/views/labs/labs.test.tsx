import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { OllamaProvider } from "../../../../llm/OllamaContext";
import { Stage } from "../../Stage";
import { agreementByQuery, pairSims, tfidfVectors } from "../../data/embed";
import { runKmeans } from "../../data/kmeans";
import { nearest, spreadFor } from "../../data/reduce";
import { edges, knnGraph } from "../../data/umapGraph";
import { cutRun, defaultTree, hdbscanRun } from "../../data/hdbscanLab";
import { ctfidfFor, docSimilarities, mmrPicks, nameRanks, topicWords } from "../../data/topicWords";
import { topicNamePrompt } from "../../deep/names";
import { freshByCentroid, majorityMatch, reassignOutliers, spread, verdict } from "../../data/recap";
import type { NameVariant } from "../../data/lesson";
import namesFile from "../../data/recordings/topic-names.json";
import { IDS, KMEANS, M07, ari, contingency } from "../../data/lesson";
import { content } from "../../deep";
import { steps } from "../../steps";

const open = (view: string) =>
  render(
    <OllamaProvider>
      <Stage step={{ ...steps[0]!, view }} stepIndex={0} />
    </OllamaProvider>,
  );
const status = () => screen.getByRole("status");

describe("Module 07 arithmetic agrees with the Python analysis", () => {
  it("ARI of the default BERTopic run equals scikit-learn's", () => {
    expect(ari(M07.topics.assign)).toBeCloseTo(M07.topics.score.ari, 4);
  });
  it("purity from the contingency table equals the recorded purity", () => {
    const { table } = contingency(M07.topics.assign);
    expect(table.reduce((s, r) => s + Math.max(...r), 0) / M07.y.length).toBeCloseTo(M07.topics.score.purity, 4);
  });
  it("540 queries, 18 intents of 30", () => {
    expect(M07.y).toHaveLength(540);
    expect(IDS.map((_, j) => M07.y.filter((y) => y === j).length)).toEqual(new Array(18).fill(30));
  });
});

describe("lesson 2 arithmetic agrees with the Python exercises", () => {
  const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
  it("10-NN agreement: MiniLM 0.9372 from the stored vectors, TF-IDF 0.6598 from the texts", () => {
    expect(mean(agreementByQuery("minilm"))).toBeCloseTo(0.9372, 4);
    expect(tfidfVectors().vocab).toHaveLength(634);
    expect(mean(agreementByQuery("tfidf"))).toBeCloseTo(0.6598, 4);
  });
  it("pair similarities match the worked table", () => {
    const m = pairSims("minilm");
    expect([m.same.length, m.diff.length]).toEqual([7830, 137700]);
    expect(mean(m.same)).toBeCloseTo(0.614, 3);
    expect(mean(m.diff)).toBeCloseTo(0.167, 3);
    expect(mean(pairSims("tfidf").same)).toBeCloseTo(0.196, 3);
  });
});

describe("every view a lesson names exists", () => {
  const views = [...new Set(Object.values(content.lessons).flatMap((l) => l.concept.flatMap((c) => (c.lab ? [c.lab.view] : []))))];
  it.each(views)("%s renders", (view) => {
    const { container } = open(view);
    expect(container.textContent!.length, view).toBeGreaterThan(20);
  });
});

describe("lesson 1 labs", () => {
  it("k-means from k = 18 to 180: purity rises, ARI falls", () => {
    open("goal-scores");
    const k = screen.getByRole("slider", { name: "k (number of clusters)" });
    expect(status().textContent).toMatch(/^18 clusters: purity 0\.931, ARI 0\.877/);
    fireEvent.change(k, { target: { value: String(KMEANS.length - 1) } });
    expect(status().textContent).toMatch(/^180 clusters: purity 0\.991, ARI 0\.233/);
    expect(status().textContent).toMatch(/cut into pieces/);
  });
  it("a fixed grouping can be picked", async () => {
    open("goal-scores");
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Grouping" }), "singletons");
    expect(status().textContent).toMatch(/^540 clusters: purity 1\.000, ARI 0\.000/);
  });
  it("the contingency table names the merged and split intents", () => {
    open("goal-table");
    expect(status().textContent).toMatch(/delivery_time/);
    expect(status().textContent).toMatch(/5 queries are outliers/);
  });
  it("silhouette and ARI peak at different k", () => {
    open("goal-silhouette");
    expect(status().textContent).toMatch(/Best silhouette at k = 16 .* best ARI at k = 18/);
  });
});

describe("lesson 2 labs", () => {
  it("neighbours switch from MiniLM to TF-IDF and report both agreements", async () => {
    open("embed-neighbours");
    expect(status().textContent).toMatch(/share the intent \(top_up_failed\).*all 540 queries: 0\.937/);
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Embedding" }), "tfidf");
    expect(status().textContent).toMatch(/all 540 queries: 0\.660/);
  });
  it("delivery_time has the weakest neighbours", async () => {
    open("embed-neighbours");
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Intent" }), String(IDS.indexOf("delivery_time")));
    expect(status().textContent).toMatch(/Agreement for this intent: 0\.770/);
  });
  it("pair histograms give the worked-table means", () => {
    open("embed-pairs");
    expect(status().textContent).toMatch(/^MiniLM: same-intent pairs average 0\.614, different-intent pairs 0\.167/);
  });
  it("the comparison ranks bge-small first on both scores", async () => {
    open("embed-compare");
    expect(status().textContent).toMatch(/bge-small-en-v1\.5 > all-mpnet-base-v2 > all-MiniLM-L6-v2 > TF-IDF\.$/);
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Score" }), "ari");
    expect(status().textContent).toMatch(/bge-small-en-v1\.5 > all-MiniLM-L6-v2 > all-mpnet-base-v2 > TF-IDF\.$/);
  });
});

describe("lesson 3 k-means in TypeScript", () => {
  it("inertia never rises and every run converges", () => {
    for (const start of ["random", "kmeans++", "greedy"] as const) {
      for (const seed of [0, 1, 2]) {
        const steps = runKmeans(start, seed);
        for (let i = 1; i < steps.length; i++) expect(steps[i]!.inertia).toBeLessThanOrEqual(steps[i - 1]!.inertia + 1e-9);
        expect(steps[steps.length - 1]!.moved).toBe(0);
      }
    }
  });
  it("greedy starts begin lower than random ones (10 seeds)", () => {
    const start = (s: "random" | "greedy") => [...Array(10).keys()].reduce((a, seed) => a + runKmeans(s, seed)[0]!.inertia, 0) / 10;
    expect(start("greedy")).toBeLessThan(start("random") - 40);
  });
});

describe("lesson 3 labs", () => {
  it("the iteration lab reports a converged run", () => {
    open("kmeans-steps");
    expect(status().textContent).toMatch(/converges after \d+ iterations at inertia \d+\.\d and ARI 0\.\d{3}/);
  });
  it("the k lab shows the silhouette and ARI peaks", () => {
    open("kmeans-k");
    expect(status().textContent).toMatch(/^k = 18: inertia 197\.6 \(down 10\.3\).*Best silhouette at k = 16, best ARI at k = 18\./);
  });
  it("the forced-to-belong lab opens on the farthest query and reports the held-back match", () => {
    open("kmeans-far");
    expect(status().textContent).toMatch(/mostly charged_twice\): farthest member at distance 1\.132.*92\.8% of the 180 held-back queries/);
  });
});

describe("lesson 4 geometry agrees with the recordings", () => {
  it("our queries: contrast 2.42 and 10th neighbour at 0.607 of the median", () => {
    const s = spreadFor("queries");
    expect(s.contrast).toBeCloseTo(M07.concentration.minilm_384, 2);
    expect(s.coreRatio).toBeCloseTo(M07.reduce.spaces.raw_384!.core_ratio, 3);
  });
  it("uniform points concentrate as dimensions grow", () => {
    const r = [2, 10, 384].map((d) => spreadFor(d).coreRatio);
    expect(r[0]!).toBeLessThan(r[1]!);
    expect(r[1]!).toBeLessThan(r[2]!);
    expect(r[2]!).toBeGreaterThan(0.9);
  });
  it("10-NN kept by UMAP 5 and its same-intent rate match the recorded geometry", () => {
    let kept = 0, same = 0;
    for (let i = 0; i < M07.y.length; i++) {
      const raw = new Set(nearest("raw", i).map((n) => n.j));
      const um = nearest("umap5", i);
      kept += um.filter((n) => raw.has(n.j)).length;
      same += um.filter((n) => M07.y[n.j] === M07.y[i]).length;
    }
    expect(kept / 5400).toBeCloseTo(M07.reduce.spaces.umap_5!.keep10, 2);
    expect(same / 5400).toBeCloseTo(M07.reduce.spaces.umap_5!.agree10, 2);
  });
});

describe("lesson 4 labs", () => {
  it("the distance lab opens on our queries", () => {
    open("reduce-curse");
    expect(status().textContent).toMatch(/^our 540 queries \(384-D\).*sits at 0\.607 of the median/);
  });
  it("the spaces lab opens on PCA 5 with HDBSCAN's recorded result", () => {
    open("reduce-spaces");
    expect(status().textContent).toMatch(/^PCA 5: keeps 54\.8% .* HDBSCAN finds 11 clusters with 22\.6% noise \(ARI 0\.326\)/);
  });
  it("the neighbourhood lab compares 384-D and UMAP 5-D for one query", () => {
    open("reduce-neighbours");
    expect(status().textContent).toMatch(/^In 384-D the 10th neighbour is at \d\.\d{3} of the median distance; in UMAP 5-D at 0\.0\d{2}\. UMAP keeps \d+ of the 10/);
  });
});

describe("lesson 5 graph agrees with umap-learn", () => {
  it("rho and sigma equal umap-learn's for every query (n_neighbors 15)", () => {
    const g = knnGraph(15);
    g.rho.forEach((r, i) => expect(r).toBeCloseTo(M07.umap_graph.rho[i]!, 4));
    g.sigma.forEach((s, i) => expect(Math.abs(s - M07.umap_graph.sigma[i]!)).toBeLessThan(2e-4));
  });
  it("the fuzzy union's weights add up to umap-learn's graph", () => {
    const pairs = new Map<string, number>();
    for (let i = 0; i < M07.y.length; i++) for (const e of edges(i, 15)) pairs.set(`${Math.min(i, e.j)}:${Math.max(i, e.j)}`, e.union);
    const sum = 2 * [...pairs.values()].reduce((a, b) => a + b, 0); // the symmetric matrix holds each pair twice
    expect(Math.abs(sum - M07.umap_graph.sum)).toBeLessThan(0.1);
  });
  it("query 13's row matches the worked table", () => {
    const row = edges(13, 15);
    expect(row[0]!.union).toBeCloseTo(1, 6);
    expect(row.filter((e) => e.back === 0)).toHaveLength(10);
    expect(row[1]!.out).toBeCloseTo(0.573, 3);
  });
});

describe("lesson 5 labs", () => {
  it("the graph lab opens on query 13", () => {
    open("umap-graph");
    expect(status().textContent).toMatch(/^Query #13: ρ = 0\.444, σ = \d\.\d{3}\..* 10 of its 14 edges run one way only/);
  });
  it("the settings lab opens on BERTopic's defaults", () => {
    open("umap-settings");
    expect(status().textContent).toMatch(/^n_neighbors 15, min_dist 0, 5 dimensions: trustworthiness 0\.9900; HDBSCAN finds 18 clusters with 0\.9% noise, ARI 0\.910 with seed 42, 0\.863 on average over seeds 0–4 \(0\.834–0\.878\)/);
  });
  it("the map lab runs UMAP and HDBSCAN when asked", async () => {
    open("umap-map");
    expect(status().textContent).toMatch(/press Run/);
    fireEvent.click(screen.getByRole("button", { name: /Run UMAP/ }));
    await screen.findByText(/HDBSCAN finds \d+ clusters/, undefined, { timeout: 20000 });
    expect(screen.getAllByTestId("doc-point")).toHaveLength(540);
  }, 30000);
});

describe("lesson 6 HDBSCAN agrees with the recordings", () => {
  it("the exact spanning tree weighs what the hdbscan library's exact tree weighs", () => {
    const total = defaultTree().edges.reduce((a, e) => a + e.w, 0);
    expect(Math.abs(total - M07.hdbscan_ref.tree_exact)).toBeLessThan(1e-3);
  });
  it("a single cut at 0.55 gives 17 clusters and 4.1% noise, as in the worked table", () => {
    const r = cutRun(0.55);
    expect(r.clusters).toBe(17);
    expect(r.noise).toBeCloseTo(0.0407, 3);
    expect(r.ari).toBeCloseTo(0.848, 3);
  });
  it("live HDBSCAN reproduces the recorded sweep and the library's labels", () => {
    for (const row of M07.hdbscan_sweep.filter((r) => r.min_cluster_size <= 30)) {
      const r = hdbscanRun(row.min_cluster_size);
      expect(r.clusters).toBe(row.eom.clusters);
      expect(r.noise).toBeCloseTo(row.eom.noise, 3);
      expect(Math.abs(r.ari - row.eom.ari)).toBeLessThan(0.002);
    }
    const lib = M07.hdbscan_ref.labels;
    const run = hdbscanRun(10);
    expect(run.labels.map((l, i) => (l < 0) === (lib[i]! < 0)).every(Boolean)).toBe(true);
  });
});

describe("lesson 6 labs", () => {
  it("the cut lab opens at 0.55 and compares with HDBSCAN", () => {
    open("hdbscan-cut");
    expect(status().textContent).toMatch(/^Cut at 0\.55: 17 clusters, 4\.1% noise, ARI 0\.848\. HDBSCAN.*18 clusters, 0\.9% noise, ARI 0\.910/);
  });
  it("the size lab opens at 10 with the seed mean", () => {
    open("hdbscan-size");
    expect(status().textContent).toMatch(/^min_cluster_size 10: 18 clusters, 0\.9% noise, ARI 0\.910 \(mean 0\.863 over five UMAP seeds\)/);
  });
  it("the noise lab lists the noise queries among the top GLOSH scores", () => {
    open("hdbscan-noise");
    expect(status().textContent).toMatch(/^5 of 540 queries are noise \(0\.9%\); all 5 are among the \d+ highest GLOSH scores\. k-means \(k = 18\) put them in \d+ different clusters\./);
  });
});

describe("lesson 7 topic words agree with BERTopic", () => {
  it("c-TF-IDF in TypeScript gives every topic's recorded top-10 weights", () => {
    const { classes, vocab } = ctfidfFor(true);
    expect(classes).toContain(-1);
    expect(vocab).not.toContain("the");
    let worst = 0;
    for (const [t, top] of Object.entries(M07.topics.ctfidf_top)) {
      const rows = topicWords(Number(t), true, 1000);
      for (const [w, s] of top) worst = Math.max(worst, Math.abs(rows.find((r) => r.word === w)!.weight - s));
    }
    expect(worst).toBeLessThan(1e-4);
  });
  it("A is 116 and topic 0's anatomy matches the worked table", () => {
    expect(ctfidfFor(true).A).toBe(116);
    const top = topicWords(0, true, 3);
    expect(top.map((r) => [r.word, r.count, r.total])).toEqual([["card", 42, 79], ["new", 14, 18], ["arrive", 6, 6]]);
    expect(top[2]!.weight).toBeCloseTo(0.1095, 4);
  });
  it("MMR at diversity 0.3 picks BERTopic's recorded words for every topic", () => {
    for (const [t, words] of Object.entries(M07.topics.representations.mmr.words)) {
      expect(new Set(mmrPicks(Number(t), 0.3).map((p) => p.word)), `topic ${t}`).toEqual(new Set(words));
    }
  });
});

describe("lesson 7 labs", () => {
  it("the c-TF-IDF lab opens on topic 0 with stop words removed", () => {
    open("words-ctfidf");
    expect(status().textContent).toBe("Topic 0 (card_arrival), stop words removed: card, new, arrive, long, received.");
  });
  it("the MMR lab opens on topic 4 at diversity 0.3", () => {
    open("words-mmr");
    expect(status().textContent).toMatch(/^Topic 4, diversity 0\.3: exchanges, rates, weekends, interbank, basis, .*Not in the diversity-0 list: /);
  });
  it("the representations lab shows KeyBERTInspired's off-topic words for topic 4", () => {
    open("words-reps");
    expect(status().textContent).toBe("Topic 4 is 97% exchange_rate. KeyBERTInspired: problem, rate, solution, transfer, pulled; c-TF-IDF: exchange, rates, rate, determined, foreign.");
  });
});

describe("lesson 8 agrees with the recordings", () => {
  it("the TypeScript prompt builder rebuilds all 54 prompts sent to gemma4:12b", () => {
    expect(namesFile.items).toHaveLength(54);
    for (const it of namesFile.items) {
      const [, v, t] = it.key.split(":") as [string, NameVariant, string];
      expect(topicNamePrompt(v, M07.topics.representations.stopwords.words[t]!, M07.topics.representative_docs[t]!), it.key).toBe(it.prompt);
    }
  });
  it("BERTopic's representative documents are among each topic's most similar (ties may swap)", () => {
    for (const [t, docs] of Object.entries(M07.topics.representative_docs)) {
      const rows = docSimilarities(Number(t));
      const cut = rows[docs.length - 1]!.sim;
      for (const d of docs) expect(rows.find((r) => r.text === d)!.sim, `topic ${t}: ${d}`).toBeGreaterThanOrEqual(cut - 1e-9);
    }
  });
  it("the judge counts match the worked table", () => {
    const hits = (s: keyof typeof M07.name_sims.judges.minilm.sims) => nameRanks(M07.name_sims.judges.minilm.sims[s]).filter((r) => r.rank === 1).length;
    expect([hits("ctfidf5"), hits("gemma_both"), hits("flan"), hits("keybert5")]).toEqual([16, 15, 9, 8]);
  });
});

describe("lesson 8 labs", () => {
  it("the prompt lab opens on change_pin, keywords only", () => {
    open("names-prompt");
    expect(screen.getAllByRole("status").at(-1)!.textContent).toBe("Topic 9 (change_pin), keywords only: gemma4:12b named it “PIN and Vacation Inquiries”.");
  });
  it("the documents lab opens on topic 6 and reports the tie", () => {
    open("names-docs");
    expect(status().textContent).toBe("Topic 6 (age_limit): 30 documents; the third most similar scores 0.5710, and 4 documents tie there, so which of them BERTopic keeps is arbitrary.");
  });
  it("the judge lab opens on gemma's names from both prompts", () => {
    open("names-judge");
    expect(status().textContent).toMatch(/^gemma4:12b, keywords and documents, judged by all-MiniLM-L6-v2: 15 of 18 closest to their own intent, mean rank 1\.28\. Misses: mobile_wallet → .*age_limit → close_account; wrong_rate → exchange_rate\.$/);
  });
});

describe("lesson 9 agrees with the recordings", () => {
  it("the embeddings strategy reassigns every noise query as BERTopic's reduce_outliers did", () => {
    expect(reassignOutliers(M07.topics.assign)).toEqual(M07.outliers.default.after.embeddings.labels);
  });
  it("held-back queries: transform() 92.2%, nearest topic embedding 93.9%, agreeing on 174 of 180", () => {
    expect(majorityMatch(M07.fresh.assigned)).toBeCloseTo(M07.fresh.majority_match, 4);
    const near = freshByCentroid();
    expect(majorityMatch(near)).toBeCloseTo(0.9389, 4);
    expect(near.filter((t, i) => t === M07.fresh.assigned[i]).length).toBe(174);
  });
  it("seed spreads and verdicts match the recorded summaries and the worked table", () => {
    const S = M07.pipeline_swaps;
    for (const s of Object.values(S)) expect(spread(s.rows.map((r) => r.ari)).mean).toBeCloseTo(s.summary.ari.mean, 4);
    const base = S.default.rows.map((r) => r.ari);
    const v = (k: keyof typeof S) => verdict(S[k].rows.map((r) => r.ari), base);
    expect([v("bge_small"), v("mpnet"), v("pca5"), v("no_reduction"), v("kmeans18")]).toEqual(["better", "overlap", "worse", "worse", "overlap"]);
  });
});

describe("lesson 9 labs", () => {
  it("the swaps lab opens on bge-small", () => {
    open("recap-swaps");
    expect(status().textContent).toBe("embedder: bge-small-en-v1.5: ARI 0.931 on average (0.929–0.933), 18.0 topics, 0.1% noise; against the defaults (0.863): better.");
  });
  it("the outliers lab lists the default run's noise", () => {
    open("recap-outliers");
    expect(status().textContent).toMatch(/^Default run: ARI 0\.910 before, 0\.9\d\d \(c-tf-idf\), 0\.916 \(embeddings\), 0\.916 \(distributions\) after\. In the default run all three strategies put \d of the 5 noise queries in a topic of their own intent\.$/);
  });
  it("the held-back lab compares both routes", () => {
    open("recap-fresh");
    expect(status().textContent).toMatch(/^Query #0 \(\w+\): transform\(\) → .*Over all 180: 92\.2% and 93\.9% land in a topic of their own intent\.$/);
  });
});
