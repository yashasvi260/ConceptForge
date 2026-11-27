import { TrendingDown } from "lucide-react";
import { lazyStage } from "../../core/lazyStage";
import { PART_TITLES } from "../../core/track";
import type { SubjectModule } from "../../core/types";
import { challenges } from "./challenges";
import { steps } from "./steps";

const subject: SubjectModule = {
  id: "05-how-models-learn",
  title: "How Models Learn",
  shortTitle: "Learning",
  tagline: "Where the weights come from: the next-token loss, gradients and backpropagation, optimisers, batches and overfitting, training memory and scaling laws.",
  category: PART_TITLES[1],
  part: 1,
  moduleNumber: 5,
  bridge: {
    buildsOn: "Module 04's logits and loss. The same −ln p that scores a prediction is what training pushes down.",
    leadsTo: "Part II puts trained models to work, starting with classifying text (Module 06). Part III comes back to training when you fine-tune them.",
  },
  difficulty: "intermediate",
  estimatedMinutes: 30,
  icon: TrendingDown,
  accent: "emerald",
  steps,
  challenges,
  loadDeep: () => import("./deep").then((m) => m.content),
  Stage: lazyStage(() => import("./Stage")),
};

export default subject;
