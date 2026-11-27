import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const batchesOverfitting: DeepLesson = {
  why: [
    "You now have everything a training loop needs: a loss, its gradient, and an optimiser to follow it. What's left are the decisions about data. How much text goes into each step? How many times should the model see the same text? And how do you know when to stop?",
    "These questions hide a trap. The training loss, the number you've been watching so far, measures how well the model predicts the text it is trained on. A model can drive that number down by memorising its training text instead of learning the patterns of the language. A memorised model looks brilliant on its own data and does badly on anything new, so the training loss alone can mislead you.",
    "In this step you'll see what changes when the same data is cut into big or small batches, how to fake a big batch when memory is short, and what overfitting really looks like. We trained the same tiny GPT on a 20,000-character slice of *Pride and Prejudice* until it had seen that slice 307 times. Its training loss fell to 0.24, while its loss on chapters it had never seen rose to 4.80, worse than where it started.",
  ],
  worked: [
    {
      kind: "text",
      text: "First, the batch size. Each run below saw exactly the same 3.07 million characters with the same model and learning rate (Adam, 0.003). Only the way the data is cut into steps differs:",
    },
    {
      kind: "table",
      caption: "The same 3.07 million characters at three batch sizes",
      columns: ["batch (sequences of 64)", "optimiser steps", "validation loss"],
      rows: [
        [8, 6000, 1.3752],
        [32, 1500, 1.4518],
        [128, 375, 1.7119],
      ],
      source: "worked/batches-overfitting.py",
    },
    {
      kind: "text",
      text: "Per character seen, smaller batches learned more, because they took more steps. Now the data. Each run below took 3,000 steps of 32 sequences, but on less and less text, so it saw the same text more and more times (the epochs column). Validation loss is measured on the book's last 10%, which no run trains on:",
    },
    {
      kind: "table",
      caption: "3,000 steps on less and less data",
      columns: ["training data", "epochs", "best validation", "at step", "final training loss", "final validation"],
      rows: [
        ["20,000 characters", 307.2, 1.9588, 500, 0.235, 4.7964],
        ["80,000 characters", 76.8, 1.6095, 1500, 0.9986, 1.7125],
        ["20,000 characters, dropout 0.2", 307.2, 1.8867, 900, 0.668, 2.2133],
        ["20,000 characters, AdamW wd 0.1", 307.2, 1.9477, 500, 0.278, 3.9409],
        ["whole training set", 9.9, 1.3342, 3000, 1.2945, 1.3342],
      ],
      source: "worked/batches-overfitting.py",
    },
  ],
  concept: [
    {
      heading: "Batch size: many cheap steps or few accurate ones",
      paragraphs: [
        "The **batch size** is how many sequences go into one gradient estimate. The previous step showed the trade-off in the gradient itself: averaging B sequences divides the noise by √B. This step shows it in a whole run. With a fixed amount of data, batch 8 takes 6,000 steps and ends at 1.375, while batch 128 takes only 375 and ends at 1.712. A step on a 128-sequence batch is more accurate than one on 8, but not 16 times more useful, and the small batch gets 16 times as many of them.",
        "So why does anyone use big batches? Because the comparison that matters in practice is time, not data. A GPU processes 128 sequences in parallel in barely longer than 8, so big batches finish the same data far faster in wall-clock time, and they let thousands of GPUs share one step. On our 4-thread CPU the three runs took about the same time (24, 23 and 21 seconds), so the small batch won outright. On real hardware the large-batch runs are often several times faster.",
        "There is a limit, studied as the **critical batch size**. Below it, doubling the batch roughly halves the number of steps needed; above it, the extra sequences are mostly wasted. The limit grows as training progresses and the gradient gets noisier, which is why large runs start with smaller batches and grow them: Llama 3 405B went from 4 to 8 to 16 million tokens per step. When you change the batch size you usually need to retune the learning rate too, since bigger, less noisy steps can tolerate a bigger one.",
      ],
      lab: { view: "batch-size", label: "Batch size", task: "Compare the three batch sizes by characters seen. Which learns most per character, and how do the step counts and wall times compare?" },
    },
    {
      heading: "Gradient accumulation: a big batch in pieces",
      paragraphs: [
        "Sometimes the batch you want doesn't fit in memory. Activations (step 6) grow with every sequence in the batch, so a 16 GB GPU might hold only 2 or 4 sequences of a large model. **Gradient accumulation** fixes this. Run the forward and backward pass on a small **micro-batch**, but don't step yet. Each backward pass adds its gradient into the same .grad buffers. After k micro-batches, step once, then zero the gradients.",
        "The result is the gradient of the whole big batch, as long as each micro-batch's loss is divided by k. The loss of a batch is a mean, so the mean of k equal micro-batch means equals the mean of the whole. We trained the tiny GPT both ways for 200 steps in 64-bit floats: one batch of 32, and 4 micro-batches of 8. Every step's loss matched to within 10⁻¹⁵, and the final weights agreed to 4 × 10⁻¹²: differences in the order of additions, nothing more. The only cost is time: k smaller passes run one after another instead of side by side.",
        "Training frameworks express the total as the **effective batch size** = per-device batch × accumulation steps × number of devices. Hugging Face's TrainingArguments has exactly these settings: per_device_train_batch_size and gradient_accumulation_steps. The number devices actually step on is the product, and that product, not the per-device batch, is what the learning rate has to suit.",
      ],
      formula: {
        expr: "effective batch = per-device batch × accumulation steps × devices",
        symbols: [
          { sym: "per-device batch", meaning: "sequences that fit in one device's memory at once" },
          { sym: "accumulation steps", meaning: "micro-batches whose gradients are added before one optimiser step" },
        ],
        example: "4 per device × 8 accumulation × 1 GPU = 32 sequences; at 2,048 tokens each, 65,536 tokens per step.",
      },
      mistake: "Forgetting to divide each micro-batch's loss by the number of accumulation steps. backward() adds gradients, so k undivided micro-batches give a gradient k times too large, the same as multiplying the learning rate by k. The \"Run it locally\" listing shows the 4× error.",
      lab: { view: "grad-accum", label: "Gradient accumulation", task: "Check that the two real loss curves coincide. Then set a per-device batch of 2: how many accumulation steps and GPUs make Llama 2's 4M tokens per step at 4,096 tokens per sequence?" },
    },
    {
      heading: "Epochs and overfitting",
      paragraphs: [
        "An **epoch** is one full pass over the training data. On the whole training set (620,663 characters) our 3,000-step run saw each character about 10 times, and training and validation loss stayed close all the way down: 1.29 against 1.33. On a 20,000-character slice the same 3,000 steps make 307 epochs, and the story changes completely.",
        "For the first 500 steps both losses fell together; the model was learning spelling and common words, which hold for any chapter. Then they split. Training loss kept falling, to 0.24 by step 3,000. That's a perplexity of 1.27 per character: the model can nearly recite its 20,000 characters. Validation loss turned up and reached 4.80, worse than at step 1. That is **overfitting**: the model has used its 115,157 parameters to memorise the slice, and what it memorised is wrong for any other text.",
        "The cure that works best is more data. Four times as much (80,000 characters) brought the best validation loss down to 1.61 and its late rise to only 0.1. Regularisation helps when data is fixed. **Dropout**, which randomly zeroes 20% of the activations during training so the model can't rely on any single path, ended at 2.21 instead of 4.80 and found a better best (1.89). Weight decay at the usual 0.1 helped only a little here (3.94). This is why LLM pre-training rarely repeats data: with trillions of tokens available, almost every token is seen once or a few times. Fine-tuning on small datasets (Part III) is where overfitting bites, and why those runs use 1 to 3 epochs.",
      ],
      mistake: "Judging a model by its training loss. Our 20,000-character run had its best training loss at the very end, exactly when it was worst on unseen text. Always keep a held-out validation set, from the same kind of data but never trained on.",
      lab: { view: "overfit", label: "Overfitting", task: "Start with 20,000 characters: where do training and validation loss part ways? Then compare 80,000 characters, dropout and weight decay. Which fix does most?" },
    },
    {
      heading: "Early stopping: keep the best checkpoint",
      paragraphs: [
        "If validation loss eventually turns up, the simplest defence is to stop when it does. **Early stopping** evaluates every so often (every 100 steps here), remembers the best checkpoint so far, and stops once validation loss has failed to improve for a set number of evaluations, the **patience**. The model you keep is the best checkpoint, not the last one.",
        "Patience is a trade-off. Validation loss is noisy, so a patience of 1 can stop on a random bump before the real minimum. A large patience wastes compute training a model that's already getting worse. With patience 3 on the 20,000-character run, training stops at step 800 and keeps step 500 (1.96), saving 2,200 steps that would only have pushed validation loss up to 4.80.",
        "In Hugging Face's Trainer this is load_best_model_at_end with an EarlyStoppingCallback. For large pre-training runs, early stopping is rarely needed, because data is not repeated. Instead the budget is fixed in advance from scaling laws (step 7), and checkpoints are evaluated along the way.",
      ],
      lab: { view: "early-stop", label: "Early stopping", task: "Set the patience to 1, 3 and 10 on the 20,000-character run. Where does each stop, which checkpoint does it keep, and how many steps does it save?" },
    },
  ],
  guided:
    "Before opening **Overfitting**, predict what the training loss and the validation loss do when the tiny GPT sees the same 20,000 characters 307 times. Then use **Batch size** to find out whether batch 8 or batch 128 learns more from the same 3.07 million characters.",
  build: {
    id: "m05-batches-overfitting",
    title: "Batch arithmetic, gradient accumulation and early stopping",
    packages: ["numpy"],
    data: "m05",
    parts: [
      part("batches-overfitting", "p1", "Work out effective batch sizes, tokens per step and epochs, and reproduce the real runs' epoch counts.", [
        "Effective batch = per device × accumulation × devices.",
        "Epochs = steps × batch × sequence length ÷ dataset size.",
      ]),
      part("batches-overfitting", "p2", "Accumulate gradients over micro-batches so they add up exactly to the full-batch gradient.", [
        "`np.array_split` cuts X and y into k parts.",
        "Each part's gradient is a mean over that part, so divide it by k before adding.",
      ]),
      part("batches-overfitting", "p3", "Write early stopping with patience, and use it on a real overfitting run.", [
        "Track the index of the best loss and a count of evaluations since it improved.",
        "Reset the count when a new best appears; stop when it reaches the patience.",
      ]),
    ],
  },
  local: [localListing("grad-accum", "Gradient accumulation in PyTorch, and the divide-by-k bug", ["torch"])],
  checks: [
    {
      id: "m05-bo-effective",
      prompt: "A fine-tuning script sets per_device_train_batch_size = 2 and gradient_accumulation_steps = 16 on 4 GPUs. What batch size does each optimiser step use?",
      options: ["2", "16", "32", "128"],
      correctIndex: 3,
      explanation: "2 × 16 × 4 = 128 sequences per step. Each GPU only ever holds 2 at a time.",
    },
    {
      id: "m05-bo-overfit",
      prompt: "Training loss keeps falling, but validation loss has risen for the last 1,000 steps. What's happening, and what do you keep?",
      options: [
        "The model is still improving; keep the last checkpoint",
        "It's overfitting: keep the checkpoint with the lowest validation loss, and add data or regularisation",
        "The learning rate is too small",
        "The validation set is broken",
      ],
      correctIndex: 1,
      explanation: "Falling training loss with rising validation loss means memorising, not learning. On the 20,000-character run the best checkpoint was at step 500 (1.96); the last one scored 4.80.",
    },
    {
      id: "m05-bo-accum",
      prompt: "You accumulate gradients over 8 micro-batches but forget to divide each loss by 8. What happens?",
      options: [
        "Nothing: Adam normalises the gradient anyway, so it trains the same",
        "The gradient is 8× too large, which with SGD acts like an 8× learning rate",
        "Only the last micro-batch counts",
        "The gradient is 8× too small",
      ],
      correctIndex: 1,
      explanation: "backward() adds into .grad, so the sum is 8 times the mean. With plain SGD that is an 8× learning rate; even Adam isn't fully protected, because gradient clipping and ε see the wrong scale.",
    },
  ],
  oneSentence:
    "With fixed data, smaller batches take more steps and learn more per token while larger ones use hardware better; gradient accumulation builds a large effective batch from micro-batches whose losses are each divided by k; and repeating a small dataset makes the model memorise it, so watch validation loss, add data or dropout, and keep the best checkpoint.",
  deeper: [
    {
      label: "McCandlish et al. 2018, An Empirical Model of Large-Batch Training",
      url: "https://arxiv.org/abs/1812.06162",
      adds: "The critical batch size: when a larger batch stops paying for itself.",
    },
    {
      label: "Srivastava et al. 2014, Dropout: A Simple Way to Prevent Neural Networks from Overfitting",
      url: "https://jmlr.org/papers/v15/srivastava14a.html",
      adds: "Why randomly dropping activations regularises a network.",
    },
    {
      label: "Muennighoff et al. 2023, Scaling Data-Constrained Language Models",
      url: "https://arxiv.org/abs/2305.16264",
      adds: "How much repeating data costs LLMs: up to about 4 epochs is nearly free, beyond that it stops helping.",
    },
  ],
};
