import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const scalingLaws: DeepLesson = {
  why: [
    "Training Llama 3 405B took 3.8 × 10²⁵ floating-point operations, about 67 days of computing on 16,384 GPUs at the rate they sustained. Nobody gets to try it twice. So how did Meta know, before starting, that 405 billion parameters and 15.6 trillion tokens was a good way to spend that budget, rather than a 1-trillion-parameter model on fewer tokens or a 100-billion-parameter model on many more?",
    "They trained small models first. Loss falls smoothly and predictably as models, data and compute grow, following **power laws** that hold over many orders of magnitude, so small runs can be fitted and extrapolated. Llama 3's team fitted runs between 6 × 10¹⁸ and 10²² FLOPs and extrapolated 3,800 times further. These **scaling laws** answer the practical question behind every training run: for a fixed compute budget, how big should the model be, and how many tokens should it see?",
    "In this step you'll price training runs with the rule that compute ≈ 6 × parameters × tokens, and check the rule against a real FLOP count. Then you'll find the compute-optimal model size in our own IsoFLOP sweep: 27 tiny GPTs trained on twelve novels at five compute budgets, each with its own schedule. Then comes the Kaplan–Chinchilla story of how the field got the answer wrong and then right. Finally you'll see why Llama 3 8B was trained on nearly 1,900 tokens per parameter, almost a hundred times past compute-optimal, on purpose.",
  ],
  worked: [
    {
      kind: "text",
      text: "Training compute is about 6 FLOPs per parameter per training token. Five published runs, priced that way:",
    },
    {
      kind: "table",
      caption: "Five published runs priced by 6 · N · D",
      columns: ["model", "parameters N", "tokens D", "6 · N · D FLOPs", "tokens per parameter"],
      rows: [
        ["GPT-3 175B", "1.75 × 10¹¹", "3.00 × 10¹¹", "3.15 × 10²³", 2],
        ["Gopher 280B", "2.80 × 10¹¹", "3.00 × 10¹¹", "5.04 × 10²³", 1],
        ["Chinchilla 70B", "7.00 × 10¹⁰", "1.40 × 10¹²", "5.88 × 10²³", 20],
        ["Llama 3 8B", "8.03 × 10⁹", "1.50 × 10¹³", "7.23 × 10²³", 1868],
        ["Llama 3 405B", "4.05 × 10¹¹", "1.56 × 10¹³", "3.79 × 10²⁵", 39],
      ],
      source: "worked/scaling-laws.py",
    },
    {
      kind: "text",
      text: "Our own sweep trains tiny character-level GPTs, from 2,811 to 4.8 million parameters, on 10.6 million characters of twelve Project Gutenberg novels. At each compute budget, every model size gets D = C / (6N) characters and its own warm-up and cosine schedule. A parabola through each budget's losses in log N gives the best size. Budgets are in FLOPs and losses in nats per character:",
    },
    {
      kind: "table",
      caption: "Our IsoFLOP sweep: the best model size at each budget",
      columns: ["budget", "runs", "best measured size", "its validation loss", "its passes over the data", "parabola minimum N", "characters per parameter there"],
      rows: [
        ["3.00 × 10¹¹", 5, 7075, 1.9686, 0.67, 8236, 737],
        ["1.00 × 10¹²", 5, 20211, 1.7616, 0.78, 20439, 399],
        ["3.00 × 10¹²", 6, 67763, 1.6052, 0.7, 41494, 290],
        ["1.00 × 10¹³", 6, 114899, 1.4445, 1.37, 153675, 71],
        ["3.00 × 10¹³", 5, 357875, 1.3237, 1.32, 338726, 44],
      ],
      source: "worked/scaling-laws.py",
    },
    {
      kind: "text",
      text: "Chinchilla's fitted loss law gives the same kind of answer for large models, but two published fits of it disagree:",
    },
    {
      kind: "table",
      caption: "The compute-optimal split at Gopher's budget (5.76 × 10²³ FLOPs) under two fits",
      columns: ["fit", "optimal N", "optimal D", "tokens per parameter"],
      rows: [
        ["Hoffmann et al. 2022 (Eq. 10)", "3.22 × 10¹⁰", "2.98 × 10¹²", 93],
        ["Besiroglu et al. 2024 re-fit", "7.22 × 10¹⁰", "1.33 × 10¹²", 18],
      ],
      source: "worked/scaling-laws.py",
    },
  ],
  concept: [
    {
      heading: "Compute: about 6 FLOPs per parameter per token",
      paragraphs: [
        "In the forward pass every weight takes part in one multiply and one add per token, so a model with N parameters costs about 2N FLOPs per token. The backward pass costs about twice that, because each layer needs two products: one to send the gradient down to its input and one for its own weight's gradient (step 2 measured GPT-2's backward pass at 2.3× its forward). That makes 6N per token for training, and C ≈ 6ND for a run of D tokens.",
        "The rule leaves out attention's T × T products, which grow with context length rather than with parameters. Our listing counts the real FLOPs of a GPT-2 small training step. At 128 tokens the count is 1.018× of 6NT; at 1,024 tokens it's 1.152×, and adding the attention term brings both to 0.999×. Chinchilla's own fuller count is within 0.99–1.10× of 6ND across its models, which is why 6ND remains the standard estimate for large models with modest contexts.",
        "To turn FLOPs into time, divide by what the hardware sustains. Llama 3 405B's run reached 400 TFLOPs per H100, 41% of the chip's peak. At that rate, 6 × 405 × 10⁹ × 15.6 × 10¹² = 3.79 × 10²⁵ FLOPs (the paper says 3.8 × 10²⁵) takes 67 days on 16,384 GPUs. Our CPU managed 2.6 × 10¹¹ FLOPs per second on the sweep's largest model, about 25 million times slower than that cluster.",
      ],
      formula: {
        expr: "C ≈ 6 · N · D",
        symbols: [
          { sym: "C", meaning: "training compute in FLOPs" },
          { sym: "N", meaning: "parameters (Chinchilla counts embeddings too; Kaplan doesn't)" },
          { sym: "D", meaning: "training tokens" },
          { sym: "6", meaning: "2 for the forward pass + 4 for the backward pass" },
        ],
        example: "Chinchilla: 6 × 70 × 10⁹ × 1.4 × 10¹² = 5.88 × 10²³ FLOPs.",
      },
      mistake: "Using 6ND at long context. The rule ignores attention, which grows with the square of the sequence length: at 1,024 tokens GPT-2's real count is already 15% higher, and at 32,000 tokens attention can dominate a small model's compute. Add 12 · layers · T · d per token, as the listing does, when contexts are long.",
      lab: { view: "compute", label: "Price a training run", task: "Compare GPT-3 and Chinchilla: which used more compute, and how many tokens per parameter did each see? How long would our largest sweep run take on Llama 3's cluster?" },
    },
    {
      heading: "A fixed budget has a best model size",
      paragraphs: [
        "Fix the compute C and you still have a choice, because C ≈ 6ND can be spent on a big N with a small D or the reverse. Too small a model can't absorb what the data has to teach. Too big a model gets so few tokens that it's barely trained. In between is a best size, and plotting the final loss against model size at a fixed budget gives a U-shaped **IsoFLOP curve**. Chinchilla's \"Approach 2\" is exactly this: train several sizes at each budget, fit a parabola in log N, and read off its minimum.",
        "Our sweep does it at small scale, and every curve has a clear valley. At 10¹³ FLOPs the 115K-parameter model reaches 1.44, while the 4.8M-parameter model, with only 170 steps, stays at 2.18. Each run has its own cosine schedule ending at its last token, which matters. Chinchilla showed that reading the loss off the middle of a longer schedule overestimates it, because the learning rate hasn't decayed yet.",
        "Two practical details matter. First, data repetition: an earlier version trained on Pride and Prejudice alone, and its small models saw the book up to 40 times. Switching to twelve novels cuts that to at most 4.1 passes, and most runs stay under 2. It removes a possible confound, though it changed little here: at the four budgets both versions share, the same size was best. Second, the valleys are shallow near the bottom. Llama 3's paper notes the same thing at large scale, the curves \"become flatter around the minimum as the compute budget increases\", so being 20% off the optimal size costs little.",
      ],
      lab: { view: "isoflop", label: "IsoFLOP curves", task: "Step through the five budgets. Where is the valley each time, and how many characters per parameter did the best model see?" },
    },
    {
      heading: "Kaplan vs Chinchilla: how N and D should grow",
      paragraphs: [
        "Kaplan et al. (2020) measured loss as power laws: L(N) = (8.8 × 10¹³ / N)^0.076 in non-embedding parameters, and L(C) falling as C^−0.050, with trends spanning more than seven orders of magnitude. A power law means every tenfold increase in compute multiplies the loss by the same factor, here 10^−0.050 = 0.89. Their allocation rule was N_opt ∝ C^0.73: spend most of any extra compute on parameters. The large models of the time followed the same pattern: GPT-3 (175B on 300B tokens) and Gopher (280B on 300B) saw only 1–2 tokens per parameter.",
        "Hoffmann et al. (2022) redid the measurement with over 400 models and matched learning-rate schedules, and found a ≈ 0.5: parameters and tokens should grow equally. Their Table 3 gives about 20 tokens per parameter: 1B on 20.2B tokens, 67B on 1.5T. To test it they trained **Chinchilla**, 70B parameters on 1.4T tokens, at Gopher's budget. It outperformed Gopher (280B) and GPT-3 on a large range of evaluations, by more than 7 points on MMLU, with a quarter of Gopher's parameters to run. They attributed Kaplan's steeper exponent partly to its fixed schedules, and noted that many of its runs were under 100M parameters, while the frontier curves slightly with scale.",
        "Treat our own sweep with the same caution. Its models are 3K to 5M parameters, and its exponent comes out at a = 0.82, steeper even than Kaplan's, with the best ratio falling from 737 to 44 characters per parameter across the range. That slope rests on five points with one seed each, and the learning rate follows a fixed rule (3 × 10⁻³ · √(64/d)) that we didn't tune per size, so badly tuned sizes could tilt it. Two choices were made after seeing results: we dropped a 10¹¹ budget that showed no valley, and raised the step limit to add one small model at the largest budget. Small scale, embeddings (69% of the smallest model's parameters) and character tokens may all matter too; this sweep can't separate them. Don't extrapolate it: measure in the regime you care about.",
      ],
      mistake: "Trusting an exponent measured on small models to extrapolate far. Many of Kaplan's models were under 100M parameters, and our sweep's largest is 4.8M. Neither slope can be trusted unchecked for a 70-billion-parameter decision.",
      lab: { view: "frontier", label: "The frontier", task: "Compare our fitted slope with Chinchilla's 0.5 and Kaplan's 0.73. If you extrapolated our slope to Chinchilla's budget, would you build a bigger or a smaller model than 70B?" },
    },
    {
      heading: "Past compute-optimal: why Llama 3 8B saw 15T tokens",
      paragraphs: [
        "Chinchilla's \"Approach 3\" fits one formula to all runs, L(N, D) = E + A/N^α + B/D^β. E is the loss of a perfect model, the irreducible entropy of text. The other two terms are the penalties for having finitely many parameters and finitely many tokens. Minimising it at a fixed C gives the optimal split in closed form. The paper's published constants (Eq. 10) imply 93 tokens per parameter at Gopher's budget, contradicting the paper's own other methods and the 20 it used for Chinchilla. Besiroglu et al. (2024) re-fitted data partly reconstructed from one of the paper's figures, and traced the disagreement to an optimiser that stopped early and to rounded constants. Their constants give 18 tokens per parameter, consistent with Approaches 1 and 2.",
        "Compute-optimal means the lowest loss for a given training budget, but training happens once and a deployed model runs for years. Generating a token costs about 2N FLOPs, so a smaller model is cheaper for every user's every query. Llama 3's paper says it directly: the smaller models were trained \"much longer than is compute-optimal\", and they \"perform better than compute-optimal models at the same inference budget\". Llama 3 8B saw over 15T tokens, about 1,868 per parameter.",
        "The re-fitted law prices that trade. At Llama 3 8B's training compute, 7.2 × 10²³ FLOPs, the compute-optimal model would be 81B parameters on 1.48T tokens, predicted 0.054 nats per token better than the 8B model, but ten times as expensive to run. For a model meant to be served, that's an easy choice. Only the flagship, 405B, was sized close to compute-optimal, where the extrapolated Llama 3 law predicted 402B on 16.55T tokens.",
      ],
      formula: {
        expr: "L(N, D) = E + A / N^α + B / D^β",
        symbols: [
          { sym: "E", meaning: "the irreducible loss: the entropy of the text itself" },
          { sym: "A / N^α", meaning: "the penalty for a finite model" },
          { sym: "B / D^β", meaning: "the penalty for finite training data" },
          { sym: "α, β", meaning: "about 0.35 each in the re-fit: so N and D should grow about equally" },
        ],
        example: "Re-fit at Gopher's budget: 72.2B parameters on 1.33T tokens, 18 per parameter (Chinchilla: 70B on 1.4T).",
      },
      mistake: "Treating \"20 tokens per parameter\" as the right way to train any model. It minimises training compute for a target loss and ignores serving. For a model that will answer many requests, a smaller model trained on far more tokens can be the better buy: at a fixed training budget it gives up some loss, in exchange for a much lower cost per generated token.",
      lab: { view: "overtrain", label: "Chinchilla's law", task: "Start at Llama 3 8B. How much worse is its predicted loss than the compute-optimal model's, and how much cheaper is it per token? Then switch fits and compare the optimal splits." },
    },
  ],
  guided:
    "Before opening **IsoFLOP curves**, predict whether the biggest model in our sweep wins at the largest budget. Then use **Chinchilla's law** to see what Llama 3 8B gave up, and gained, by training on 15 trillion tokens.",
  build: {
    id: "m05-scaling-laws",
    title: "Price runs, find the compute-optimal size in a real sweep, and split a budget with Chinchilla's law",
    packages: ["numpy"],
    data: "m05",
    parts: [
      part("scaling-laws", "p1", "Price training runs with 6 · N · D, count tokens per parameter, and turn FLOPs into GPU-days.", [
        "`6 * n_params * n_tokens`.",
        "Seconds = FLOPs / (GPUs × FLOPs per GPU per second); divide by 86,400 for days.",
      ]),
      part("scaling-laws", "p2", "Fit a parabola to each IsoFLOP curve of our real sweep, read off the optimal size, and fit the frontier's exponent.", [
        "`c2, c1, _ = np.polyfit(np.log10(params), losses, 2)`; the minimum is at x = −c1 / (2·c2).",
        "The exponent is the slope of `np.polyfit(np.log10(budgets), np.log10(n_opts), 1)`.",
      ]),
      part("scaling-laws", "p3", "Evaluate Chinchilla's fitted law and search for the compute-optimal split under both published fits.", [
        "`fit[\"E\"] + fit[\"A\"] / N ** fit[\"alpha\"] + fit[\"B\"] / D ** fit[\"beta\"]`.",
        "For each N on `np.logspace(6, 13, grid)`, D = C / (6N); take `np.argmin` of the loss.",
      ]),
    ],
  },
  local: [localListing("count-flops", "Count the real FLOPs of a GPT-2 training step and compare them with 6 · N · T", ["torch", "transformers"])],
  checks: [
    {
      id: "m05-scale-6nd",
      prompt: "About how much compute does training a 7-billion-parameter model on 2 trillion tokens take?",
      options: ["1.4 × 10²² FLOPs", "8.4 × 10²² FLOPs", "2.8 × 10²² FLOPs", "8.4 × 10¹⁹ FLOPs"],
      correctIndex: 1,
      explanation: "6 × 7 × 10⁹ × 2 × 10¹² = 8.4 × 10²²: 2 FLOPs per parameter per token forward, 4 backward.",
    },
    {
      id: "m05-scale-u",
      prompt: "At a fixed compute budget, why does the biggest model in our sweep do worst?",
      options: [
        "Big models can't learn character-level text",
        "With C fixed, a bigger N leaves fewer tokens D = C / 6N: the 4.8M-parameter model got only 170 steps at 10¹³ FLOPs",
        "It overfits",
        "Its learning rate was too high",
      ],
      correctIndex: 1,
      explanation: "The U-shape comes from the trade-off: too small can't absorb the data, too big is barely trained.",
    },
    {
      id: "m05-scale-llama",
      prompt: "Llama 3 8B was trained on about 1,900 tokens per parameter, far past the compute-optimal ~20. Why?",
      options: [
        "Meta didn't know about Chinchilla",
        "It accepts a slightly higher loss than the compute-optimal model for the same training compute, in exchange for a model about ten times cheaper to run per token",
        "More tokens always lowers training compute",
        "To avoid overfitting",
      ],
      correctIndex: 1,
      explanation: "By the re-fit, the compute-optimal model at that budget is about 81B and only 0.054 lower in loss. The Llama 3 paper says its longer-trained small models beat compute-optimal ones at the same inference budget.",
    },
  ],
  oneSentence:
    "Training costs about 6 FLOPs per parameter per token, loss falls as a smooth power law in parameters and data, and for a fixed budget the best model sits at the bottom of a U-shaped IsoFLOP curve, where Chinchilla found parameters and tokens should grow equally (about 20 tokens per parameter), though models meant to be served, like Llama 3 8B, are trained far longer to be cheaper to run.",
  deeper: [
    {
      label: "Kaplan et al. 2020, Scaling Laws for Neural Language Models",
      url: "https://arxiv.org/abs/2001.08361",
      adds: "The original power laws in parameters, data and compute, and the 6N FLOPs-per-token estimate.",
    },
    {
      label: "Hoffmann et al. 2022, Training Compute-Optimal Large Language Models (Chinchilla)",
      url: "https://arxiv.org/abs/2203.15556",
      adds: "Three ways to find the compute-optimal split, IsoFLOP curves, and Chinchilla vs Gopher.",
    },
    {
      label: "Besiroglu et al. 2024, Chinchilla Scaling: A replication attempt",
      url: "https://arxiv.org/abs/2404.10102",
      adds: "Why the published Approach 3 fit disagrees with the paper's other methods, and a re-fit that agrees.",
    },
  ],
};
