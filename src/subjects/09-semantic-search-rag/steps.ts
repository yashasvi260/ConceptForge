import type { LessonStep } from "../../core/types";

/** Curriculum v2, Module 09 (plan: docs/research/module09-coverage.md). Every step is a deep lesson on the SQuAD 2.0
 *  subset in data/squad.json; lessons are added here as they are built. */
export const steps: LessonStep[] = [
  {
    id: "search-task",
    deep: true,
    title: "What search is measured on",
    summary: "A search system returns a ranking. Measure it against judged questions with recall@K, MRR and nDCG, next to a random baseline, and read what the judgments missed.",
    body: [
      "Our test collection is 343 Wikipedia paragraphs and 500 SQuAD questions, each judged by the paragraph it was written from. **Recall@K** says whether the answer reaches the prompt; **MRR** and **nDCG** say how high it sits.",
      "A ranker that only counts shared words finds the gold paragraph in the top 10 for 94.2% of questions (random: 2.9%), because SQuAD's questions reuse the paragraph's words. Breaking its ties differently moves that from 89.8% to 98.4%.",
    ],
    tryIt: "Open the Warsaw question: the top paragraph answers it, but SQuAD's judgment calls it a miss.",
    keyTakeaway: "Report recall@K and MRR with a baseline, a fixed tie rule and an interval, and read the misses: judgments are incomplete.",
    callout: "MRR = mean of 1 / rank of the first relevant document",
    view: "task-ranking",
  },
];
