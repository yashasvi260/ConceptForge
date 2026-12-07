import { useState } from "react";
import type { StageProps } from "../../core/types";
import { TICKETS, type Combo } from "./prompts";
import type { ModelChoice } from "./useExperiment";
import { InspectorView } from "./views/BuilderViews";
import { ChainView, CompareView, RecapView } from "./views/LessonViews";
import { CostLab, PartsLab, TemplateLab } from "./views/labs/AnatomyLabs";
import { GuardLab, OrderLab, SpecificLab } from "./views/labs/InstructionsLabs";
import { ForgedLab, TurnsLab } from "./views/labs/RolesLabs";

/** Concept labs of the deep lessons: recorded results. */
const LABS: Record<string, () => React.JSX.Element> = {
  "anatomy-template": TemplateLab, "anatomy-parts": PartsLab, "anatomy-cost": CostLab,
  "instructions-specific": SpecificLab, "instructions-order": OrderLab, "instructions-guard": GuardLab,
  "roles-turns": TurnsLab, "roles-forged": ForgedLab,
};

const OFF: Combo = { role: false, fewShot: false, cot: false, schema: false };

export function Stage({ step }: StageProps) {
  const [ticketId, setTicketId] = useState(TICKETS[0]!.id);
  const [model, setModel] = useState<ModelChoice>("gemma");
  const t = { ticketId, setTicketId, model, setModel };
  const Lab = step.view ? LABS[step.view] : undefined;
  if (Lab) return <Lab />;
  switch (step.view) {
    case "fewshot":
      return <CompareView a={OFF} b={{ ...OFF, fewShot: true }} labels={["Zero-shot", "Few-shot (2 examples)"]} {...t} />;
    case "cot":
      return <CompareView a={OFF} b={{ ...OFF, cot: true }} labels={["Direct answer", "Chain-of-thought"]} {...t} />;
    case "schema":
      return <CompareView a={OFF} b={{ ...OFF, schema: true }} labels={["Format in words", "JSON schema enforced"]} {...t} />;
    case "inspector":
      return <InspectorView combo={OFF} {...t} />;
    case "chain":
      return <ChainView ticketId={ticketId} setTicketId={setTicketId} />;
    case "recap":
      return <RecapView />;
    default:
      return null;
  }
}
