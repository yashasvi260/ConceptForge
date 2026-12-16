import { Search } from "lucide-react";
import { PART_TITLES } from "../../core/track";
import { lazyStage } from "../../core/lazyStage";
import type { SubjectModule } from "../../core/types";
import { challenges } from "./challenges";
import { steps } from "./steps";

const subject: SubjectModule = {
  id: "09-semantic-search-rag",
  title: "Semantic Search and Retrieval-Augmented Generation",
  shortTitle: "Search & RAG",
  tagline: "Find the passages that answer a question, measured on 500 real SQuAD questions, then ground an LLM's answer in them with citations.",
  category: PART_TITLES[2],
  part: 2,
  moduleNumber: 9,
  bridge: {
    buildsOn: "Module 02's cosine similarity and Module 06's sentence vectors for search, Module 08's prompts and paired tests for grounded answers.",
    leadsTo: "Module 10 lets the model decide when to search: agents call tools, retrieval among them, in a loop.",
  },
  difficulty: "intermediate",
  estimatedMinutes: 50,
  icon: Search,
  accent: "sky",
  steps,
  challenges,
  loadDeep: () => import("./deep").then((m) => m.content),
  Stage: lazyStage(() => import("./Stage")),
};

export default subject;
