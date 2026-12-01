import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const recap: DeepLesson = {
  why: [
    "You've now seen every part of a training step on its own. The loss is the average surprise at the real next token. Backpropagation turns it into a gradient for every weight. The optimiser takes a small step against that gradient, AdamW in practice, with a learning rate that warms up and then decays. Batches, epochs and a validation set decide how the data is used. Memory and compute decide what you can afford. This mini-project puts all of it into one program you write and run yourself.",
    "You'll train a small character-level language model on Pride and Prejudice, in NumPy, in your browser. It reads the previous 8 characters and predicts the next. There's no autograd: you write the backward pass by hand, starting from step 2's p − y, and the optimiser loop with step 3's clipping and step 4's AdamW, warm-up and cosine decay. The validation loss on chapters the model never trains on starts at ln 82 = 4.407, as it must for 82 equally likely characters, and ends at about 2.11 after 2,000 steps, well below the 3.074 you'd get from character frequencies alone.",
    "The \"Run it locally\" listing then checks your work against PyTorch. Autograd agrees with the hand-written gradients to within 10⁻¹⁶, and torch.optim.AdamW with the same settings gives the same validation loss to three decimals. After this, a training script holds no mysteries. Hugging Face's Trainer runs exactly this loop, and the lab shows which TrainingArguments setting controls each part.",
  ],
  worked: [
    {
      kind: "text",
      text: "The module in seven measurements, each from a step you can revisit:",
    },
    {
      kind: "table",
      caption: "Module 05 in seven measurements",
      columns: ["measurement", "value"],
      rows: [
        ["loss on Pride and Prejudice's first page: GPT-2 vs a uniform guess (step 1)", "3.0487 vs 10.8249"],
        ["largest gap between p − y and autograd at GPT-2's logits (step 2)", "1.73e-18"],
        ["tiny GPT with plain SGD: lr 1.0 vs lr 3.0 (step 3)", "1.9218 vs diverged at step 6"],
        ["same 1,500 steps: SGD lr 1.0 vs Adam lr 0.003 (step 4)", "1.9218 vs 1.4518"],
        ["20,000 characters for 307 epochs: best vs final validation (step 5)", "1.9588 vs 4.7964"],
        ["GPT-2 small in training: bytes per parameter for weights, gradients and AdamW (step 6)", "16.00"],
        ["best model size in our sweep at 3 × 10¹³ FLOPs (step 7)", "357,875 parameters on 13,971,456 characters"],
      ],
      source: "worked/recap.py",
    },
    {
      kind: "text",
      text: "The mini-project's model is small enough to count by hand. With 82 characters in the vocabulary, an 8-character context, 16-number embeddings and 128 hidden units:",
    },
    {
      kind: "table",
      caption: "The mini-project's model, tensor by tensor",
      columns: ["tensor", "shape", "parameters"],
      rows: [
        ["E", "82 × 16", 1312],
        ["W1", "128 × 128", 16384],
        ["b1", "128", 128],
        ["W2", "128 × 82", 10496],
        ["b2", "82", 82],
        ["total", "", 28402],
      ],
      source: "worked/recap.py",
    },
    {
      kind: "text",
      text: "And the two baselines from step 1 that training has to beat, measured on the 20,000 held-out characters:",
    },
    {
      kind: "table",
      caption: "What the trained model has to beat (nats per held-out character)",
      columns: ["baseline", "loss"],
      rows: [
        ["uniform over the 82 characters (ln 82)", 4.4067],
        ["character frequencies of the training text", 3.0742],
      ],
      source: "worked/recap.py",
    },
  ],
  concept: [
    {
      heading: "What training buys",
      paragraphs: [
        "Before any training, a language model is a uniform guess. The lab shows the tiny GPT from steps 3–5 writing after 1, 300 and 1,500 steps of Adam on Pride and Prejudice, from the same prompt and the same random seed. After 1 step it's a jumble of the book's 85 characters, at a loss close to ln 85 = 4.44. After 300 steps it has learned spaces, common letter pairs and quotation marks. After 1,500 it writes word-shaped strings and short real words; by then the same model with Adam at this learning rate reaches a validation loss of 1.45 (step 4).",
        "Your mini-project model is simpler. It's a feed-forward network over the previous 8 characters, the design Bengio et al. used for words in 2003: look up each character's embedding, concatenate the 8 embeddings, apply one tanh hidden layer, and project to 82 logits. It has 28,402 parameters, a quarter of the tiny GPT's 115,157, and sees only 8 characters of context instead of 64. Expect it to stop around 2.1 rather than 1.45. Both are far below the 3.07 of character frequencies, which shows that context is what the model learns to use.",
        "There's one difference from GPT that matters for the code. A GPT predicts at every position of a sequence at once (step 1). This model makes one prediction per example, the character after its 8-character window, so a batch of 64 is 64 predictions. Its 2,000 steps see 128,000 predictions, fewer than the 200,000 characters of training text, less than one epoch's worth, so it has little chance to overfit the way step 5's runs did.",
      ],
      lab: { view: "samples", label: "Text as it trains", task: "Read the three samples. Which features of English appear first, and which only after 1,500 steps?" },
    },
    {
      heading: "One step, end to end",
      paragraphs: [
        "Every training step of every model in this module, including your mini-project, runs the same six stages. Draw a batch (step 5). Run the forward pass and the cross-entropy loss (step 1). Backpropagate to get every gradient (step 2). Clip the gradient's global norm if it's too large (step 3). Read this step's learning rate off the schedule (step 4). Update every weight with AdamW (step 4). Two costs come with each step: the memory that must stay resident, at 16 bytes per parameter for Adam training plus activations (step 6), and about 6 FLOPs per parameter per token (step 7).",
        "Your backward pass is step 2 applied to this network. At the logits the gradient is p − y, divided by the batch size because the loss is a mean. It flows into W2 and b2, then back through W2 to the hidden layer. There it's multiplied by tanh's local slope, 1 − h², then flows into W1 and b1, and finally to the 8 embedding rows each example looked up. One detail is easy to get wrong. When a character appears twice in a window, its embedding row must receive both contributions, which is what np.add.at does. Ordinary fancy-index assignment would keep only one.",
        "The optimiser loop is step 4's AdamW: β₁ 0.9, β₂ 0.95 as in GPT-3 and Llama 2, bias correction, and decay applied to the weight matrices only, outside Adam's averages. The schedule warms up linearly for 100 steps, then follows a cosine down to 10% of the 3 × 10⁻³ peak. Clipping at a global norm of 1.0 guards the early steps, when gradients are largest.",
      ],
      mistake: "Checking a hand-written backward pass by watching the loss go down. A gradient with the wrong scale, or one that misses a few embedding rows, often still trains, just worse, so the bug goes unnoticed. Compare against a numerical gradient (the exercise does) or against autograd (the listing does) before trusting it.",
      lab: { view: "train-step", label: "One training step", task: "Click through the six stages and the two costs. For each one, name the step of this module that explains it and the number it shows." },
    },
    {
      heading: "The same loop in Hugging Face",
      paragraphs: [
        "Hugging Face's Trainer runs this loop for you. Each concept you've built is a TrainingArguments setting. per_device_train_batch_size and gradient_accumulation_steps set the effective batch (step 5). learning_rate, lr_scheduler_type, warmup_steps, optim, adam_beta2, adam_epsilon and weight_decay are step 4. max_grad_norm is step 3's clipping. eval_strategy with load_best_model_at_end and an EarlyStoppingCallback is step 5's early stopping. bf16 and gradient_checkpointing are step 6.",
        "The defaults suit fine-tuning a small model, not pre-training an LLM. In transformers 5.22.2 the scheduler defaults to linear, weight decay to 0.0, warm-up to none and β₂ to 0.999. GPT-3 and Llama 2 used cosine, 0.1, a warm-up and 0.95. The default clipping norm, 1.0, does match. If you're reproducing a recipe, set every one of these explicitly rather than trusting the defaults; the lab lists all fifteen.",
      ],
      lab: { view: "train-args", label: "TrainingArguments", task: "Filter by step. Which settings differ between the defaults and a typical LLM recipe, and which step of this module explains each?" },
    },
    {
      heading: "Plan a real run",
      paragraphs: [
        "The last two steps turn into a planning tool. Memory first: full training with AdamW holds 16 bytes per parameter (step 6), so a model fits on one 80 GB GPU only up to about 5 billion parameters, before activations. Llama 3 8B needs 128 GB, so it must be **sharded**. FSDP or ZeRO-3 splits weights, gradients and Adam's state across the GPUs, and on 8 GPUs that's 16 GB each. Then time: 6 FLOPs per parameter per token (step 7), divided by what the GPUs sustain. Llama 3's 405B run reached 400 TFLOPs per H100. At that rate, continuing Llama 3 8B's training on a billion tokens takes 6 × 8.03 × 10⁹ × 10⁹ ≈ 4.8 × 10¹⁹ FLOPs, about 4 hours on 8 GPUs.",
        "Your mini-project fits in the same arithmetic at the other extreme. 28,402 parameters in NumPy's default float64 hold 4 × 8 = 32 bytes each, under a megabyte with gradients and Adam's state. Its 2,000 steps cost about 6 × 28,402 × 128,000 = 2.2 × 10¹⁰ FLOPs, a few seconds of CPU time. The same formulas, applied at scales twelve orders of magnitude apart, are what this module has been building.",
        "That's how a model's weights are learned. Part II puts trained models to work, starting with text classification in Module 06. Part III comes back to training, to fine-tune them, where LoRA and QLoRA will attack exactly the 16 bytes per parameter you've just budgeted.",
      ],
      lab: { view: "plan-run", label: "Plan a run", task: "Pick Llama 3 8B. How many GPUs do you need before its training state fits in 80 GB each, and how long would a billion tokens take on them?" },
    },
  ],
  guided:
    "Before opening **Text as it trains**, predict what the tiny GPT writes after 300 steps: random characters, real words, or something in between. Then use **One training step** to name the step of this module behind each stage of your mini-project's loop.",
  build: {
    id: "m05-recap",
    title: "Mini-project: train a character model with hand-written gradients",
    packages: ["numpy"],
    data: "m05",
    parts: [
      part("recap", "p1", "Build the vocabulary, encode the text, and draw batches of 8-character windows with the next character as the target.", [
        "`sorted(set(\"\".join(texts)))` gives the vocabulary.",
        "For each random start i, the input is `ids[i:i + k]` and the target is `ids[i + k]`.",
      ]),
      part("recap", "p2", "Write the backward pass by hand: from p − y at the logits back through tanh to the embedding rows.", [
        "Copy p, subtract 1 at each target, and divide by the batch size.",
        "Push `de` into E with `np.add.at(gE, X, de)` so repeated characters keep both contributions.",
      ]),
      part("recap", "p3", "Write the AdamW update with clipping and the schedule, and train the model, measuring it on held-out chapters.", [
        "Compute the global norm over all gradients once, and scale every gradient by `min(1, clip / norm)`.",
        "Bias-correct m and v with `1 - 0.9 ** t` and `1 - 0.95 ** t`; add `wd * P[k]` to the step for W1 and W2 only.",
      ]),
    ],
  },
  local: [localListing("char-mlp", "The same model in PyTorch: autograd checks your gradients, then torch.optim.AdamW trains it", ["torch"])],
  checks: [
    {
      id: "m05-recap-order",
      prompt: "Put one training step in order.",
      options: [
        "AdamW update, backward, forward, clip",
        "Batch → forward and loss → backward → clip the gradient → learning rate from the schedule → AdamW update",
        "Clip, batch, update, forward",
        "Forward, AdamW update, backward, loss",
      ],
      correctIndex: 1,
      explanation: "The update needs the gradient, the gradient needs the loss, and clipping must come before the update it protects.",
    },
    {
      id: "m05-recap-check-grads",
      prompt: "Your hand-written backward pass trains: the loss goes down. Is it correct?",
      options: [
        "Yes: if the loss falls, the gradients are right",
        "Not necessarily: compare it with a numerical gradient or with autograd, because a slightly wrong gradient often still trains, just worse",
        "Only if the final loss is below ln V",
        "Only if training is fast",
      ],
      correctIndex: 1,
      explanation: "A gradient that's off by a factor, or misses repeated embedding rows, still points roughly downhill. Only a direct comparison catches it.",
    },
    {
      id: "m05-recap-defaults",
      prompt: "You reproduce a Llama-style recipe with Hugging Face's Trainer and set only learning_rate. What goes wrong?",
      options: [
        "Nothing: the defaults are the Llama recipe",
        "The defaults differ: a linear schedule, no warm-up, weight decay 0.0 and β₂ 0.999 instead of cosine, a warm-up, 0.1 and 0.95",
        "Training won't start without bf16",
        "The Trainer can't do gradient clipping",
      ],
      correctIndex: 1,
      explanation: "The defaults suit small fine-tunes. Set lr_scheduler_type, warmup_steps, weight_decay and adam_beta2 explicitly; max_grad_norm 1.0 already matches.",
    },
  ],
  oneSentence:
    "Training repeats one step: draw a batch, compute the loss, backpropagate (starting from p − y), clip, read the learning rate off a warm-up and cosine schedule, and update with AdamW, watching held-out loss; you can write all of it in NumPy, check it against autograd, and recognise every part of it as a TrainingArguments setting.",
  deeper: [
    {
      label: "Bengio et al. 2003, A Neural Probabilistic Language Model",
      url: "https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf",
      adds: "The original fixed-window neural language model, the design of this mini-project, applied to words.",
    },
    {
      label: "Hugging Face, Trainer and TrainingArguments",
      url: "https://huggingface.co/docs/transformers/main_classes/trainer",
      adds: "Every setting of the training loop, and the callbacks for evaluation and early stopping.",
    },
    {
      label: "Karpathy, nanoGPT",
      url: "https://github.com/karpathy/nanoGPT",
      adds: "A complete, short PyTorch training loop for GPT models, with the same AdamW, warm-up and cosine recipe.",
    },
  ],
};
