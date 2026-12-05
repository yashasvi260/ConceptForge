import { useCallback, useState } from "react";
import type { StageProps } from "../../core/types";
import { DEFAULT_PARAMS, usePipeline, type ExtraDoc, type Params } from "./usePipeline";
import { AddDoc, DensityView, HdbscanView, KeywordsView, NamesView, RecapView } from "./views/ClusterViews";
import { CurseView, EmbedView, IntroView, UmapView } from "./views/MapViews";
import { CompareLab, NeighboursLab, PairsLab } from "./views/labs/EmbedLabs";
import { ScoresLab, SilhouetteLab, TableLab } from "./views/labs/GoalLabs";
import { ChooseKLab, FarLab, StepsLab } from "./views/labs/KmeansLabs";
import { CurseLab, NeighbourhoodLab, SpacesLab } from "./views/labs/ReduceLabs";
import { GraphLab, MapLab, SettingsLab } from "./views/labs/UmapLabs";
import { CutLab, NoiseLab, SizeLab } from "./views/labs/HdbscanLabs";
import { CtfidfLab, MmrLab, RepsLab } from "./views/labs/WordsLabs";
import { DocsLab, JudgeLab, PromptLab } from "./views/labs/NamesLabs";
import { FreshLab, OutliersLab, SwapsLab } from "./views/labs/RecapLabs";

/** Concept labs of the deep lessons: recorded results, no live pipeline. */
const LABS: Record<string, () => React.JSX.Element> = {
  "goal-scores": ScoresLab, "goal-table": TableLab, "goal-silhouette": SilhouetteLab,
  "embed-neighbours": NeighboursLab, "embed-pairs": PairsLab, "embed-compare": CompareLab,
  "kmeans-steps": StepsLab, "kmeans-k": ChooseKLab, "kmeans-far": FarLab,
  "reduce-curse": CurseLab, "reduce-spaces": SpacesLab, "reduce-neighbours": NeighbourhoodLab,
  "umap-graph": GraphLab, "umap-map": MapLab, "umap-settings": SettingsLab,
  "hdbscan-cut": CutLab, "hdbscan-size": SizeLab, "hdbscan-noise": NoiseLab,
  "words-ctfidf": CtfidfLab, "words-mmr": MmrLab, "words-reps": RepsLab,
  "names-prompt": PromptLab, "names-docs": DocsLab, "names-judge": JudgeLab,
  "recap-swaps": SwapsLab, "recap-outliers": OutliersLab, "recap-fresh": FreshLab,
};

export function Stage({ step }: StageProps) {
  // One pipeline shared by every step, so a setting changed on one step carries to the next.
  const [params, setParams] = useState<Params>(DEFAULT_PARAMS);
  const [extras, setExtras] = useState<ExtraDoc[]>([]);
  const set = useCallback((p: Partial<Params>) => setParams((old) => ({ ...old, ...p })), []);
  const add = useCallback((d: ExtraDoc) => setExtras((old) => [...old, d]), []);
  const run = usePipeline(params, extras);
  switch (step.view) {
    case "intro":
      return <IntroView />;
    case "embed":
      return <EmbedView />;
    case "curse":
      return <CurseView />;
    case "umap":
      return <UmapView xy={run.xy} docs={run.docs} nNeighbors={params.nNeighbors} minDist={params.minDist} set={set} />;
    case "density":
      return <DensityView run={run} minClusterSize={params.minClusterSize} />;
    case "hdbscan":
      return (
        <>
          <HdbscanView run={run} params={params} set={set} />
          <div className="mt-3">
            <AddDoc onAdd={add} />
          </div>
        </>
      );
    case "keywords":
      return <KeywordsView run={run} />;
    case "names":
      return <NamesView run={run} onAdd={add} />;
    case "recap":
      return <RecapView />;
    default: {
      const Lab = LABS[step.view];
      return Lab ? <Lab /> : null;
    }
  }
}
