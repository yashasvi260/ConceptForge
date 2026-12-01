import { Tags } from "lucide-react";
import { PART_TITLES } from "../../core/track";
import { lazyStage } from "../../core/lazyStage";
import type { SubjectModule } from "../../core/types";
import { challenges } from "./challenges";
import { steps } from "./steps";

const subject: SubjectModule = {
  id: "06-text-classification",
  title: "Text Classification",
  shortTitle: "Classification",
  tagline: "Route real bank queries four ways (a head, zero-shot, prompting, fine-tuned BERT), then measure, calibrate and compare them honestly.",
  category: PART_TITLES[2],
  part: 2,
  moduleNumber: 6,
  bridge: {
    buildsOn: "Module 01's representation vs generative models, Module 02's sentence embeddings, Module 04's token probabilities and Module 05's cross-entropy and validation sets, now put to work on a real task.",
    leadsTo: "Module 07 drops the labels: clustering the same kind of vectors to discover what topics exist.",
  },
  difficulty: "intermediate",
  estimatedMinutes: 45,
  icon: Tags,
  accent: "sky",
  steps,
  challenges,
  loadDeep: () => import("./deep").then((m) => m.content),
  Stage: lazyStage(() => import("./Stage")),
};

export default subject;
