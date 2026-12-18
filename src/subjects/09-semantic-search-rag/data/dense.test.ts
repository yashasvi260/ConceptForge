// @vitest-environment node
/** The page embeds a typed query with the real MiniLM model (src/ml/embeddings.ts). It must land where the stored
 *  question vectors do, so a typed question is ranked exactly like the 500 test questions. Also pins the lesson's
 *  Bismark / Bismarck claim, which comes from live embeddings rather than the stored ones. */
import { describe, expect, it } from "vitest";
import { loadEmbedder } from "../../../ml/embeddings";
import { cosines, DENSE, rankOf, vectors } from "./dense";
import { QUERIES } from "./lesson";

describe("live MiniLM embeddings match the stored ones", () => {
  it("typed questions get the stored vector's direction and the recorded gold rank", async () => {
    const e = await loadEmbedder();
    const picks = [0, 1, 2, 3, 4, 100, 250, 499];
    // One at a time, as the page embeds a query: batching pads shorter texts, which shifts the q8 model's output.
    const live: Float32Array[] = [];
    for (const i of picks) live.push((await e.embedSentences([QUERIES[i]!.q]))[0]!);
    picks.forEach((i, k) => {
      const stored = vectors().queries[i]!;
      const cos = stored.reduce((s, x, j) => s + x * live[k]![j]!, 0);
      expect(cos, QUERIES[i]!.q).toBeGreaterThan(0.995);
      expect(rankOf(cosines(live[k]!), QUERIES[i]!.gold), QUERIES[i]!.q).toBe(DENSE.rows[i]!.goldRank);
    });
  }, 120_000);

  it("a misspelt name moves the gold paragraph from rank 3 to rank 38", async () => {
    const e = await loadEmbedder();
    const gold = QUERIES.find((q) => q.q.startsWith("Who influenced Bismark"))!.gold;
    const [bad] = await e.embedSentences(["Who influenced Bismark besides his neighbors?"]);
    const [good] = await e.embedSentences(["Who influenced Bismarck besides his neighbors?"]);
    expect(rankOf(cosines(bad!), gold)).toBe(38);
    expect(rankOf(cosines(good!), gold)).toBe(3);
  }, 120_000);
});
