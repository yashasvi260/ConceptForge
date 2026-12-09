import { useState } from "react";
import type { StageProps } from "../../core/types";
import { TICKETS } from "./prompts";
import { ChainView, RecapView } from "./views/LessonViews";
import { CostLab, PartsLab, TemplateLab } from "./views/labs/AnatomyLabs";
import { GuardLab, OrderLab, SpecificLab } from "./views/labs/InstructionsLabs";
import { ForgedLab, TurnsLab } from "./views/labs/RolesLabs";
import { EffectLab, SelectLab } from "./views/labs/FewShotLabs";
import { MaskLab, ReadLab } from "./views/labs/StructuredLabs";
import { StepsLab, TicketsLab } from "./views/labs/CotLabs";
import { JuryLab, ReviewLab, VoteLab } from "./views/labs/SelfConsistencyLabs";

/** Concept labs of the deep lessons: recorded results. */
const LABS: Record<string, () => React.JSX.Element> = {
  "anatomy-template": TemplateLab, "anatomy-parts": PartsLab, "anatomy-cost": CostLab,
  "instructions-specific": SpecificLab, "instructions-order": OrderLab, "instructions-guard": GuardLab,
  "roles-turns": TurnsLab, "roles-forged": ForgedLab,
  "fewshot-effect": EffectLab, "fewshot-select": SelectLab,
  "structured-read": ReadLab, "structured-mask": MaskLab,
  "cot-steps": StepsLab, "cot-tickets": TicketsLab,
  "sc-vote": VoteLab, "sc-jury": JuryLab, "sc-review": ReviewLab,
};

export function Stage({ step }: StageProps) {
  const [ticketId, setTicketId] = useState(TICKETS[0]!.id);
  const Lab = step.view ? LABS[step.view] : undefined;
  if (Lab) return <Lab />;
  switch (step.view) {
    case "chain":
      return <ChainView ticketId={ticketId} setTicketId={setTicketId} />;
    case "recap":
      return <RecapView />;
    default:
      return null;
  }
}
