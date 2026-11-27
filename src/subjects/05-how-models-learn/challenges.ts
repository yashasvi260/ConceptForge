import type { ChallengeItem } from "../../core/types";

/** Practice Check for Module 05 (grows as lessons are added). */
export const challenges: ChallengeItem[] = [
  {
    id: "labels-from-text",
    prompt: "A bank wants to pre-train a small language model on 2 million of its own (anonymised) support emails. Who has to label them first?",
    options: [
      "Analysts must tag each email's intent",
      "Nobody: the targets are the emails themselves, shifted by one token",
      "A larger model must write a summary for each email",
      "Customers must rate each reply",
    ],
    correctIndex: 1,
    hint: "What is the right answer at each position of a text?",
    explanation: "Next-token prediction is self-supervised: at every position the real next token is the target, so raw text is enough. Labels come back only for fine-tuning.",
    relatedStepId: "next-token-loss",
  },
  {
    id: "loss-above-uniform",
    prompt: "You start training a model with a 32,000-token vocabulary and the first logged loss is 10.6. What should you conclude?",
    options: [
      "Training is going well: 10.6 is low",
      "Something is off: a uniform guess scores ln 32,000 ≈ 10.37, so the model starts worse than guessing",
      "Nothing: the first loss is always about 10",
      "The learning rate is too small",
    ],
    correctIndex: 1,
    hint: "Work out the loss of giving every token the same probability.",
    explanation: "A uniform guess costs ln V. A fresh model should start near that (untrained GPT-2 scores 11.07 against ln 50,257 = 10.82, because random logits aren't perfectly flat). Far above ln V at step 0 usually means a bug, such as bad initialisation or targets that aren't shifted.",
    relatedStepId: "next-token-loss",
  },
  {
    id: "grad-sign",
    prompt: "At one position GPT-2 gives the real next token \" fortune\" a probability of 0.137. What is the gradient of the loss with respect to that token's logit, and what will a training step do to it?",
    options: [
      "+0.137: the logit goes down",
      "−0.863: the logit goes up, because a step moves against the gradient",
      "0: the token was already the top guess",
      "−1: every target logit gets the same push",
    ],
    correctIndex: 1,
    hint: "The gradient at the logits is p − y.",
    explanation: "p − y = 0.137 − 1 = −0.863. Gradient descent subtracts the gradient, so the logit of \" fortune\" rises; every other token's logit (gradient +p) falls a little.",
    relatedStepId: "gradients",
  },
];
