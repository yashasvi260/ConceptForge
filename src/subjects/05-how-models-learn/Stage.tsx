import { AnimatePresence, motion } from "framer-motion";
import type { StageProps } from "../../core/types";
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
