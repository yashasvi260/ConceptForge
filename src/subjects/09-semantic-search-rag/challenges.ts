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
];
