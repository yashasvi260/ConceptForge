import type { StageProps } from "../../core/types";
import { MetricsLab, RankersLab, RankingLab } from "./views/labs/SearchTaskLabs";

/** Concept labs of the deep lessons, by view key. */
const LABS: Record<string, () => React.JSX.Element> = {
  "task-ranking": RankingLab, "task-metrics": MetricsLab, "task-rankers": RankersLab,
};

export function Stage({ step }: StageProps) {
  const Lab = LABS[step.view];
  return Lab ? <Lab /> : null;
}
