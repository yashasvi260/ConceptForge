import type { StageProps } from "../../core/types";
import { CurvesLab, GridLab, TermsLab } from "./views/labs/Bm25Labs";
import { BudgetLab, ChunkViewLab, ShapeLab } from "./views/labs/ChunkingLabs";
import { CompareLab, SearchLab, UnanswerableLab } from "./views/labs/DenseLabs";
import { PairedLab, ScoresLab, SweepLab } from "./views/labs/HybridLabs";
import { MetricsLab, RankersLab, RankingLab } from "./views/labs/SearchTaskLabs";
import { FilterLab, IndexWalkLab, TradeoffLab } from "./views/labs/VectorIndexLabs";

/** Concept labs of the deep lessons, by view key. */
const LABS: Record<string, () => React.JSX.Element> = {
  "task-ranking": RankingLab, "task-metrics": MetricsLab, "task-rankers": RankersLab,
  "bm25-terms": TermsLab, "bm25-curves": CurvesLab, "bm25-grid": GridLab,
  "dense-search": SearchLab, "dense-compare": CompareLab, "dense-unanswerable": UnanswerableLab,
  "chunk-view": ChunkViewLab, "chunk-budget": BudgetLab, "chunk-shape": ShapeLab,
  "index-walk": IndexWalkLab, "index-tradeoff": TradeoffLab, "index-filter": FilterLab,
  "hybrid-scores": ScoresLab, "hybrid-sweep": SweepLab, "hybrid-paired": PairedLab,
};

export function Stage({ step }: StageProps) {
  const Lab = LABS[step.view];
  return Lab ? <Lab /> : null;
}
