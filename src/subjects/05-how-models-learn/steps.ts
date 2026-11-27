import type { LessonStep } from "../../core/types";

/** Curriculum v2, Module 05. Deep lessons use real GPT-2 small recordings (data/training.json) or numbers computed in the page. */
export const steps: LessonStep[] = [
  {
    id: "next-token-loss",
    deep: true,
    title: "The next-token objective and cross-entropy",
    summary: "Pre-training needs no labels: every position of real text is a question whose answer is the next token, and cross-entropy scores how much probability the model gave that answer.",
    body: [
      "Shift a text by one token and you have inputs and targets. A decoder predicts all of them at once, so a 1,024-token window gives 1,023 training examples, and the loss is the average of −ln p(the real next token).",
      "Baselines tell you what a loss means: a uniform guess over GPT-2's vocabulary scores ln 50,257 = 10.82, the book's own word counts score 6.31, and trained GPT-2 scores 3.05 on the first page of *Pride and Prejudice*.",
    ],
    tryIt: "Shift a real sentence into inputs and targets, see where GPT-2's loss comes from, and compare it with four baselines.",
    keyTakeaway: "Training objective = mean over positions of −ln p(actual next token); below ln V means the model has learned something.",
    callout: "loss = −(1/N) Σₜ ln p(xₜ₊₁ | x₁…xₜ)",
    view: "shift-targets",
  },
  {
    id: "gradients",
    deep: true,
    title: "Gradients and backpropagation",
    summary: "A gradient says how the loss changes when each weight moves a little; backpropagation computes all of them in one backward pass with the chain rule.",
    body: [
      "For one weight, the gradient is the slope of the loss. The **chain rule** multiplies local slopes along the path from the weight to the loss, and **backpropagation** does that for every weight at once, reusing the work from the layer above.",
      "At the output the result is strikingly simple: the gradient of cross-entropy with respect to the logits is p − y. One backward pass through GPT-2 gives a gradient for all 124 million parameters, at about twice the cost of the forward pass.",
    ],
    tryIt: "Read a slope off a loss curve, push numbers backwards through a small graph, and check p − y against GPT-2's real autograd gradient.",
    keyTakeaway: "Backprop = the chain rule, applied from the loss back to every weight; at the logits it gives p − y.",
    callout: "∂L/∂z = softmax(z) − onehot(y)",
    view: "slope",
  },
];
