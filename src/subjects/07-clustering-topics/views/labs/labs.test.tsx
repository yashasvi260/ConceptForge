import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { Stage } from "../../Stage";
import { agreementByQuery, pairSims, tfidfVectors } from "../../data/embed";
import { runKmeans } from "../../data/kmeans";
import { nearest, spreadFor } from "../../data/reduce";
import { IDS, KMEANS, M07, ari, contingency } from "../../data/lesson";
import { content } from "../../deep";
import { steps } from "../../steps";

const open = (view: string) => render(<Stage step={{ ...steps[0]!, view }} stepIndex={0} />);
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
