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
  {
    id: "gradient-descent",
    deep: true,
    title: "Gradient descent and the learning rate",
    summary: "Training repeats one move: step every weight a little against its gradient. The learning rate sets the step size, and it decides whether training crawls, works or blows up.",
    body: [
      "**Gradient descent** updates w ← w − η·∇L. Too small an η crawls; past a limit set by the steepest direction, each step overshoots more than the last and the loss explodes.",
      "Real training estimates the gradient on a small random **mini-batch**, which is noisy but cheap, and adds **momentum** to keep moving along shallow directions.",
    ],
    tryIt: "Step down a toy ravine at different learning rates, then compare real training runs of a tiny GPT at six learning rates.",
    keyTakeaway: "SGD = w ← w − η·g on mini-batches; the largest stable η is set by the steepest direction; momentum speeds up the shallow ones.",
    callout: "w ← w − η · ∇L(w)",
    view: "descent",
  },
  {
    id: "adam-schedules",
    deep: true,
    title: "Adam, weight decay and schedules",
    summary: "Adam gives every weight its own step size from running averages of its gradient; AdamW adds weight decay outside those averages; warm-up and cosine decay shape the learning rate over the run.",
    body: [
      "**Adam** divides a momentum average of the gradient by the square root of an average of its square, so each weight moves about η per step whatever its gradient's scale. **AdamW** shrinks the weights directly instead of adding decay to the gradient.",
      "Nearly every LLM is trained with AdamW, a short linear **warm-up** and a **cosine decay**: GPT-3, Llama 2 and Llama 3 all publish settings of this shape.",
    ],
    tryIt: "Compare SGD and Adam steps on real gradients, race the optimisers on the tiny GPT, and see what warm-up does at a high learning rate.",
    keyTakeaway: "AdamW + warm-up + cosine decay is the default recipe; Adam's step is ≈ η per weight, whatever the gradient's size.",
    callout: "w ← w − η · m̂ / (√v̂ + ε) − η·λ·w",
    view: "adam-streams",
  },
  {
    id: "batches-overfitting",
    deep: true,
    title: "Batches, epochs and overfitting",
    summary: "How the data is cut into steps changes how fast a model learns; seeing the same data too many times makes it memorise instead of generalise.",
    body: [
      "The **batch size** trades the number of steps against their accuracy, and **gradient accumulation** builds a large batch from small pieces when memory is short. An **epoch** is one pass over the training data.",
      "Train long enough on too little data and training loss keeps falling while **validation loss** on unseen text turns up: the model is memorising. Watch the validation loss, regularise, and keep the best checkpoint.",
    ],
    tryIt: "Compare three batch sizes on the same data, check gradient accumulation, and overfit the tiny GPT on a slice of the book.",
    keyTakeaway: "Effective batch = per-device × accumulation × devices; validation loss, not training loss, tells you when to stop.",
    callout: "effective batch = per_device × accumulation × devices",
    view: "batch-size",
  },
  {
    id: "training-memory",
    deep: true,
    title: "The memory cost of training",
    summary: "Training holds far more than the weights: gradients, Adam's two averages and every activation the backward pass needs. Mixed precision and gradient checkpointing are how it fits.",
    body: [
      "With Adam, weights + gradients + optimiser state cost about **16 bytes per parameter**, whether in 32-bit or in **mixed precision**. Activations come on top and grow with the batch and the sequence length.",
      "**Gradient checkpointing** keeps only a few activations and recomputes the rest during the backward pass, trading compute for memory.",
    ],
    tryIt: "Add up GPT-2's real training memory, measure its activations at four sequence lengths, and see what fits on a 16 GB GPU.",
    keyTakeaway: "Training ≈ 16 bytes per parameter + activations; inference in 16-bit ≈ 2 bytes per parameter.",
    callout: "memory ≈ 16 · N bytes + activations(batch, sequence length)",
    view: "bytes-per-param",
  },
];
