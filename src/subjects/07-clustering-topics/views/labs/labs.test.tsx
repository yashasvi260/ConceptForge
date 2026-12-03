import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { Stage } from "../../Stage";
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
