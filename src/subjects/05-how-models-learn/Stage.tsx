import { AnimatePresence, motion } from "framer-motion";
import type { StageProps } from "../../core/types";
import { AdamStreamsLab, OptimizersLab, ScheduleLab, WeightDecayLab } from "./views/labs/AdamLabs";
import { BatchSizeLab, EarlyStopLab, GradAccumLab, OverfitLab } from "./views/labs/BatchLabs";
import { ActivationsLab, BytesPerParamLab, Gpt2MemoryLab, PrecisionLab } from "./views/labs/MemoryLabs";
import { BatchNoiseLab, DescentLab, LrSweepLab, MomentumLab } from "./views/labs/DescentLabs";
import { BackpropNetLab, ChainLab, PMinusYLab, SlopeLab } from "./views/labs/GradientLabs";
import { CeCurveLab, LossBaselinesLab, PerCharLab, ShiftTargetsLab } from "./views/labs/ObjectiveLabs";

export function Stage({ step }: StageProps) {
  const view = (() => {
    switch (step.view) {
      case "shift-targets":
        return <ShiftTargetsLab />;
      case "ce-curve":
        return <CeCurveLab />;
      case "loss-baselines":
        return <LossBaselinesLab />;
      case "per-char":
        return <PerCharLab />;
      case "slope":
        return <SlopeLab />;
      case "chain":
        return <ChainLab />;
      case "p-minus-y":
        return <PMinusYLab />;
      case "backprop-net":
        return <BackpropNetLab />;
      case "descent":
        return <DescentLab />;
      case "lr-sweep":
        return <LrSweepLab />;
      case "batch-noise":
        return <BatchNoiseLab />;
      case "momentum":
        return <MomentumLab />;
      case "adam-streams":
        return <AdamStreamsLab />;
      case "optimizers":
        return <OptimizersLab />;
      case "weight-decay":
        return <WeightDecayLab />;
      case "schedule":
        return <ScheduleLab />;
      case "batch-size":
        return <BatchSizeLab />;
      case "grad-accum":
        return <GradAccumLab />;
      case "overfit":
        return <OverfitLab />;
      case "early-stop":
        return <EarlyStopLab />;
      case "bytes-per-param":
        return <BytesPerParamLab />;
      case "gpt2-memory":
        return <Gpt2MemoryLab />;
      case "activations":
        return <ActivationsLab />;
      case "precision":
        return <PrecisionLab />;
      default:
        return null;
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
