import type { StageProps } from "../../core/types";
import { CostLab, PartsLab, TemplateLab } from "./views/labs/AnatomyLabs";
import { GuardLab, OrderLab, SpecificLab } from "./views/labs/InstructionsLabs";
import { ForgedLab, TurnsLab } from "./views/labs/RolesLabs";
import { EffectLab, SelectLab } from "./views/labs/FewShotLabs";
import { MaskLab, ReadLab } from "./views/labs/StructuredLabs";
import { StepsLab, TicketsLab } from "./views/labs/CotLabs";
import { JuryLab, ReviewLab, VoteLab } from "./views/labs/SelfConsistencyLabs";
import { ChainLab, GateLab, SearchLab } from "./views/labs/ChainingLabs";
import { PairLab, RanksLab, WinnerLab } from "./views/labs/EvaluateLabs";

/** Concept labs of the deep lessons: recorded results. */
const LABS: Record<string, () => React.JSX.Element> = {
  "anatomy-template": TemplateLab, "anatomy-parts": PartsLab, "anatomy-cost": CostLab,
  "instructions-specific": SpecificLab, "instructions-order": OrderLab, "instructions-guard": GuardLab,
  "roles-turns": TurnsLab, "roles-forged": ForgedLab,
  "fewshot-effect": EffectLab, "fewshot-select": SelectLab,
  "structured-read": ReadLab, "structured-mask": MaskLab,
  "cot-steps": StepsLab, "cot-tickets": TicketsLab,
  "sc-vote": VoteLab, "sc-jury": JuryLab, "sc-review": ReviewLab,
  "chain-run": ChainLab, "chain-gate": GateLab, "chain-search": SearchLab,
  "eval-ranks": RanksLab, "eval-pair": PairLab, "eval-winner": WinnerLab,
};

export function Stage({ step }: StageProps) {
  const Lab = step.view ? LABS[step.view] : undefined;
  return Lab ? <Lab /> : null;
}
