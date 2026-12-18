import emb from "../data/embeddings.json";
import m09 from "../data/lesson.json";

/** Data injected into Python as DATA, keyed by Exercise.data. Computed by scripts/make-m09-lesson-data.py from squad.json;
 *  `emb` holds the MiniLM vectors (scripts/make-m09-embeddings.mjs) for lesson 3. */
export const deepData: Record<string, unknown> = { m09: { ...m09, emb } };
