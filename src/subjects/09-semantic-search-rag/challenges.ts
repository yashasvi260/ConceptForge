import type { ChallengeItem } from "../../core/types";

export const challenges: ChallengeItem[] = [
  {
    id: "rag-recall",
    prompt: "A RAG assistant puts the top 5 retrieved passages into its prompt. Which search score best predicts whether the answer can reach the model?",
    options: ["Precision@1", "Recall@5", "MRR over the top 1,000", "How fast the index answers"],
    correctIndex: 1,
    hint: "What does the model actually get to read?",
    explanation: "The model only sees the top 5. Recall@5 is the share of questions whose relevant passage is among them.",
    relatedStepId: "search-task",
  },
  {
    id: "map-mrr",
    prompt: "Each question in your test set has exactly one relevant document. Your report shows MAP and MRR. What should you expect?",
    options: ["MAP is always lower", "They are equal", "MAP is always higher", "MAP can't be computed"],
    correctIndex: 1,
    hint: "Write out average precision when there's only one relevant rank.",
    explanation: "With one relevant document, AP = precision at its rank = 1 / rank, which is the reciprocal rank. ranx gives 0.780 for both on SQuAD dev.",
    relatedStepId: "search-task",
  },
  {
    id: "unjudged",
    prompt: "Your new ranker returns a paragraph that answers the question, but the test set never judged it. How is it scored?",
    options: ["As relevant", "As not relevant: unjudged documents count as misses", "It is skipped", "As half relevant"],
    correctIndex: 1,
    hint: "Think of Warsaw ¶3.",
    explanation: "Standard scoring treats unjudged documents as not relevant, so incomplete judgments can understate a ranker that finds new correct documents. Read the misses.",
    relatedStepId: "search-task",
  },
  {
    id: "bm25-length",
    prompt: "Two paragraphs each mention a query word 3 times. One is 100 words long, the other 300. With b = 0.75, which scores higher for that word?",
    options: ["The 300-word one: more text, more evidence", "The 100-word one: BM25 divides by length relative to the average", "They score the same", "Neither: tf doesn't matter in BM25"],
    correctIndex: 1,
    hint: "What does b do?",
    explanation: "The length factor 1 − b + b·|d|/avgdl is larger for the long paragraph, so the same tf earns less. With b = 0 they would tie.",
    relatedStepId: "bm25",
  },
  {
    id: "bm25-mismatch",
    prompt: "BM25 ranks the right paragraph 305th for \"What is the original meaning of the word Norman?\". Why?",
    options: ["k1 is too low", "The paragraph says Normans and Northman, never norman: no shared term, no score", "The paragraph is too long", "idf is negative"],
    correctIndex: 1,
    hint: "Look at the postings of each query word.",
    explanation: "Lexical search only matches identical terms. Different word forms and synonyms need stemming, or meaning-based (dense) retrieval, which is lesson 3.",
    relatedStepId: "bm25",
  },
];
