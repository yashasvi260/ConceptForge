import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import type { StageProps } from "../../core/types";
import { LABELS, TEST_TICKETS } from "./model";
import { CompareView } from "./views/CompareView";
import { ConfidenceView, GenerativeView } from "./views/GenerativeView";
import { CascadeLab, LatencyLab, PairedLab } from "./views/labs/CompareLabs";
import { CoverageLab, ReliabilityLab, TemperatureLab } from "./views/labs/ConfidenceLabs";
import { FirstTokenLab, LetterBiasLab, PromptLab, T5Lab } from "./views/labs/GenLabs";
import { EncoderChoiceLab, HeadQueryLab, HeadSizeLab, ReadyMadeLab } from "./views/labs/HeadLabs";
import { BaseRateLab, ConfusionLab, IntervalLab, PrfLab } from "./views/labs/MetricsLabs";
import { ChooseLab, ErrorLab, LeaderboardLab, PolicyLab } from "./views/labs/RecapLabs";
import { BaselineLab, BudgetLab, GdLab, SweepLab } from "./views/labs/TrainLabs";
import { LabelsVsDescriptionsLab, NliCostLab, WordingLab } from "./views/labs/ZeroLabs";
import { TrainView } from "./views/TrainView";
import { ZeroShotView, type Descriptions } from "./views/ZeroShotView";

const DEFAULT_DESCRIPTIONS: Descriptions = Object.fromEntries(LABELS.map((l) => [l.id, l.description]));

const LABS: Record<string, () => React.JSX.Element> = {
  confusion: ConfusionLab, prf: PrfLab, "base-rate": BaseRateLab, interval: IntervalLab,
  "head-query": HeadQueryLab, "head-size": HeadSizeLab, "ready-made": ReadyMadeLab, "encoder-choice": EncoderChoiceLab, train: TrainView,
  gd: GdLab, sweep: SweepLab, baseline: BaselineLab, budget: BudgetLab,
  wording: WordingLab, "nli-cost": NliCostLab, "labels-vs-descriptions": LabelsVsDescriptionsLab,
  prompts: PromptLab, "first-token": FirstTokenLab, "letter-bias": LetterBiasLab, t5: T5Lab,
  reliability: ReliabilityLab, temperature: TemperatureLab, coverage: CoverageLab,
  paired: PairedLab, latency: LatencyLab, cascade: CascadeLab,
  leaderboard: LeaderboardLab, errors: ErrorLab, policy: PolicyLab, choose: ChooseLab,
};

export function Stage({ step }: StageProps) {
  // Shared by the live views: the ticket under study and the zero-shot label descriptions.
  const [ticketId, setTicketId] = useState(TEST_TICKETS[0]!.id);
  const [descriptions, setDescriptions] = useState<Descriptions>(DEFAULT_DESCRIPTIONS);
  const shared = { ticketId, setTicketId };
  const view = (() => {
    switch (step.view) {
      case "zeroshot":
        return <ZeroShotView {...shared} descriptions={descriptions} setDescriptions={setDescriptions} />;
      case "generative":
        return <GenerativeView {...shared} />;
      case "confidence":
        return <ConfidenceView {...shared} descriptions={descriptions} />;
      case "compare":
        return <CompareView {...shared} descriptions={descriptions} />;
      default: {
        const Lab = LABS[step.view];
        return Lab ? <Lab /> : null;
      }
    }
  })();
  return (
    <AnimatePresence mode="wait">
      <motion.div key={step.view} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.18 }} className="min-w-0 space-y-4">
        {view}
      </motion.div>
    </AnimatePresence>
  );
}
