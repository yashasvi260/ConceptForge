import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const adamSchedules: DeepLesson = {
  why: [
    "The last step ended with a frustrating fact: plain SGD needs one learning rate for every weight, and the steepest direction sets how big it can be. In a transformer that's a real handicap. Some weights get large gradients every step: biases, LayerNorm gains, the embeddings of common tokens. Others get tiny ones, like the embedding of a rare character that appears in one batch in a hundred. A single learning rate that's safe for the first group barely moves the second.",
    "**Adam** fixes this by giving every weight its own step size, worked out from the history of that weight's own gradients. It's the optimiser behind almost every large language model, usually as **AdamW**, with a particular way of adding weight decay. Around it sits a **schedule**: the learning rate isn't fixed but rises during a short warm-up and then decays.",
    "These three things, Adam, decoupled weight decay and warm-up with cosine decay, are the settings you'll meet in every training config and every fine-tuning script in Part III. In this step you'll see why each exists, using real gradients and real runs of the same tiny GPT, and compare them with what GPT-3, Llama 2 and Llama 3 actually published.",
  ],
  worked: [
    {
      kind: "text",
      text: "Here are the first five real gradients of one weight in the tiny GPT, the output bias for the letter 'e', from the Adam run at lr 0.003. Adam keeps two running averages: m, of the gradient, and v, of its square. Its update divides one by the square root of the other. The last two columns show how much each optimiser would change the weight; plain SGD at its best learning rate (1.0) just moves by the gradient:",
    },
    {
      kind: "table",
      caption: "Adam's first 5 steps on a real gradient (output bias of 'e', lr 0.003) vs SGD at lr 1.0",
      columns: ["step t", "gradient g", "m", "v", "SGD change", "Adam change"],
      rows: [
        [1, -0.092299, -0.00923, 8.52e-6, 0.092299, 0.003],
        [2, -0.089378, -0.017245, 1.65e-5, 0.089378, 0.002997],
        [3, -0.086982, -0.024218, 2.405e-5, 0.086982, 0.002993],
        [4, -0.065096, -0.028306, 2.826e-5, 0.065096, 0.002935],
        [5, -0.058191, -0.031295, 3.162e-5, 0.058191, 0.00288],
      ],
      source: "worked/adam-schedules.py",
    },
    {
      kind: "text",
      text: "Adam's first change is exactly 0.003, the learning rate, and it stays close to it while the gradient keeps the same sign. The gradient's size has almost disappeared from the update. Here's what three real pre-training runs used. All three combine Adam, weight decay 0.1 where stated, a warm-up and a decay:",
    },
    {
      kind: "table",
      caption: "What three real pre-training runs used",
      columns: ["model", "optimiser", "peak learning rate", "β₂", "warm-up", "decay", "weight decay", "gradient clipping"],
      rows: [
        ["GPT-3 175B", "Adam", "0.6 × 10⁻⁴", "0.95", "375M tokens", "cosine to 10% over 260B tokens", "0.1", "1.0"],
        ["Llama 2 7B", "AdamW", "3.0 × 10⁻⁴", "0.95", "2,000 steps", "cosine to 10%", "0.1", "1.0"],
        ["Llama 3 405B", "AdamW", "8 × 10⁻⁵", "not stated", "8,000 steps", "cosine to 8 × 10⁻⁷ over 1.2M steps", "not stated", "not stated"],
      ],
      source: "worked/adam-schedules.py",
    },
  ],
  concept: [
    {
      heading: "Adam: momentum plus a step size for every weight",
      paragraphs: [
        "Adam keeps two numbers for every weight. The first, m, is a running average of its gradient: the momentum from the last step, written as an average (m ← β₁·m + (1 − β₁)·g, with β₁ = 0.9). The second, v, is a running average of the gradient squared (v ← β₂·v + (1 − β₂)·g², with β₂ = 0.999 by default and 0.95 in GPT-3 and Llama 2). √v is a measure of how big this weight's gradients usually are.",
        "The update is w ← w − η · m / √v. Dividing by √v cancels the gradient's scale: a weight whose gradients are consistently 0.001 and one whose gradients are consistently 10 both move about η per step. What's left is the gradient's consistency. If the sign keeps flipping, m averages towards zero while √v doesn't, so the step shrinks. If it's steady, m/√v is close to ±1 and the step is about η.",
        "Both averages start at zero, so early on they're too small. Adam divides them by (1 − β₁ᵗ) and (1 − β₂ᵗ) to correct for that **bias**. At step 1 the corrected m/√v is exactly g/|g| = ±1, so the first step is exactly η, as the worked table shows. A small ε (10⁻⁸) is added to √v to avoid dividing by zero.",
        "On our three real weights, the typical SGD step differs 172× between the rare 'z' embedding and the 'e' output bias; Adam's typical steps differ only 7.5×. And they're ordered differently. The bias's gradient soon flips sign as it settles, so Adam takes small steps there, while the rare letter's small but consistent gradients get the largest steps. The cost is memory: two extra numbers per weight, which matters a lot in step 6.",
      ],
      formula: {
        expr: "m ← β₁m + (1−β₁)g,  v ← β₂v + (1−β₂)g²,  w ← w − η · m̂ / (√v̂ + ε)",
        symbols: [
          { sym: "m, v", meaning: "running averages of the gradient and of its square, one pair per weight" },
          { sym: "m̂, v̂", meaning: "the bias-corrected averages: m / (1 − β₁ᵗ) and v / (1 − β₂ᵗ) at step t" },
          { sym: "β₁, β₂", meaning: "how slowly the averages forget: 0.9 and 0.999 by default; LLMs often use β₂ = 0.95" },
        ],
        example: "Step 1, g = −0.0923: m̂ = −0.0923, √v̂ = 0.0923, change = +0.003 = η.",
      },
      lab: { view: "adam-streams", label: "SGD vs Adam steps", task: "Switch between the three weights. How different are their gradients' sizes, and how different are Adam's steps? Which weight does Adam move most?" },
    },
    {
      heading: "Adam against SGD, on the same model",
      paragraphs: [
        "On the tiny GPT, Adam at lr 0.003 reaches a validation loss of 1.45 in 1,500 steps and at 0.01 reaches 1.41. The best plain SGD (lr 1) reached 1.92, and the best SGD with momentum 1.53. Same model, same batches, same starting weights.",
        "Notice the learning rates: Adam's good range here is 0.003 to 0.01, while SGD's was around 1. They aren't comparable numbers. SGD's step is η × gradient; Adam's is about η per weight, whatever the gradient. When you change optimiser, you must search for the learning rate again. The same goes for model size: bigger models need smaller Adam learning rates, which is why Llama 2's peak is 3 × 10⁻⁴ for 7B and 1.5 × 10⁻⁴ for 70B.",
      ],
      mistake: "Reusing an SGD learning rate with Adam (or the other way round). Adam with lr 1 would move every weight by about 1 per step, an enormous jump that ruins the model at once; SGD with lr 0.001 would barely move. Each optimiser needs its own sweep.",
      lab: { view: "optimizers", label: "Optimisers race", task: "Try each Adam learning rate. Which ones beat the best momentum run, and which one doesn't?" },
    },
    {
      heading: "Weight decay, and why AdamW decouples it",
      paragraphs: [
        "**Weight decay** pulls every weight a little towards zero each step, which discourages the model from relying on a few huge weights and usually helps it generalise. With plain SGD it's the same as adding an L2 penalty ½λ‖w‖² to the loss: the penalty's gradient is λw, so each step also subtracts ηλw.",
        "With Adam they're not the same, and Loshchilov and Hutter showed this matters. Put λw into the gradient and it passes through Adam's normalisation like everything else. Weights with large gradients are barely decayed, and weights with tiny gradients are pulled in at nearly η per step. **AdamW** decouples the two: it does the ordinary Adam step on the real gradient and separately shrinks every weight by ηλw.",
        "Our runs show the difference. AdamW with λ = 0.1, the setting GPT-3 and Llama 2 used, ends at 1.467, almost the same as no decay (1.452), while the total weight norm falls from 101 to 80 instead of growing to 115. λ = 1.0 shrinks the norm to 24 and hurts (1.75). Adam with even a small L2 term in the loss (10⁻³) hurts most (1.85): with gradients this small the penalty dominates Adam's normalised step and drags weights in at close to the full learning rate. In a 1,500-step run there's no overfitting for decay to prevent, so it can only cost a little; its benefit shows up in long runs and when data is reused (step 5).",
      ],
      formula: {
        expr: "AdamW: w ← w − η · m̂/(√v̂ + ε) − η·λ·w",
        symbols: [
          { sym: "λ", meaning: "the weight-decay coefficient (0.1 for GPT-3 and Llama 2)" },
          { sym: "η·λ·w", meaning: "the decay, applied directly to the weight, never through m or v" },
        ],
        example: "η = 3 × 10⁻⁴, λ = 0.1: each step shrinks every weight by 0.003%.",
      },
      lab: { view: "weight-decay", label: "Weight decay", task: "Compare the weight norms over time. Which run shrinks its weights most, and which ends with the best validation loss?" },
    },
    {
      heading: "Warm-up and cosine decay",
      paragraphs: [
        "At the very start of training Adam is at its least reliable. v has seen only a few gradients, so the steps are large relative to what the weights can take, and the random initial weights produce large, inconsistent gradients. **Warm-up** starts the learning rate near zero and raises it linearly to its peak over the first few hundred or thousand steps (2,000 for Llama 2, 8,000 for Llama 3 405B).",
        "At the end, the opposite problem: a learning rate high enough to make fast progress keeps the weights bouncing around the bottom of the valley. **Cosine decay** lowers the learning rate smoothly along half a cosine wave, from the peak down to a floor, 10% of the peak for GPT-3 and Llama 2 and 1% for Llama 3 405B.",
        "Our runs show both effects, and their limits. At peak lr 0.03, the first 25 steps without warm-up hit a gradient norm of 3.08; with warm-up the peak was 1.0. Warm-up alone improved the final loss from 1.511 to 1.475, and warm-up plus cosine gave 1.367, the best run of the module. At peak lr 0.003 the picture is different. Warm-up changed almost nothing (1.452 → 1.448), and cosine decay made things slightly worse (1.492), because a learning rate that's already modest has nothing to gain from shrinking in a short run. Schedules matter most when the peak is pushed high, which is exactly what large-scale training does to save time.",
      ],
      formula: {
        expr: "η(t) = η_peak · (t+1)/T_w for t < T_w;  then η_peak · (f + (1−f) · ½(1 + cos(π·progress)))",
        symbols: [
          { sym: "T_w", meaning: "the number of warm-up steps" },
          { sym: "f", meaning: "the floor as a fraction of the peak (0.1 for GPT-3 and Llama 2)" },
          { sym: "progress", meaning: "how far through the decay phase, from 0 to 1" },
        ],
        example: "Peak 3 × 10⁻³, 100 warm-up steps, 1,500 in all: 3 × 10⁻⁵ at step 0, 3 × 10⁻³ at step 99, 1.65 × 10⁻³ halfway through the decay, 3 × 10⁻⁴ at the end.",
      },
      lab: { view: "schedule", label: "Warm-up and cosine", task: "At peak 0.03, compare no warm-up, warm-up, and warm-up plus cosine. Then switch to peak 0.003: does the schedule still help?" },
    },
  ],
  guided:
    "Before opening **SGD vs Adam steps**, predict which of the three real weights Adam moves the most: the rare letter 'z' (tiny gradients) or the output bias of 'e' (gradients 170× larger). Then use **Warm-up and cosine** to find out when a schedule helps and when it doesn't.",
  build: {
    id: "m05-adam-schedules",
    title: "Write Adam, AdamW and a warm-up + cosine schedule",
    packages: ["numpy"],
    data: "m05",
    parts: [
      part("adam-schedules", "p1", "Write one Adam step with bias correction, and run it on a real gradient stream from the tiny GPT.", [
        "Update m and v first, then divide them by `1 - b1 ** t` and `1 - b2 ** t`.",
        "The step is `lr * m_hat / (np.sqrt(v_hat) + eps)`.",
      ]),
      part("adam-schedules", "p2", "Write AdamW's decoupled decay, and Adam with L2 in the loss, and show they move a large weight differently.", [
        "AdamW: `w = w - lr * weight_decay * w`, then call your `adam_step`.",
        "Adam + L2: call `adam_step` with the gradient `g + l2 * w`.",
      ]),
      part("adam-schedules", "p3", "Write the warm-up + cosine schedule and reproduce the learning rates a real run used.", [
        "Warm-up: `peak * (step + 1) / warmup` while `step < warmup`.",
        "Then `t = (step - warmup) / (total - warmup)` and `peak * (f + (1 - f) * 0.5 * (1 + cos(pi * t)))`.",
      ]),
    ],
  },
  local: [localListing("adamw-check", "torch.optim.AdamW vs the update by hand, and Adam + L2", ["torch"])],
  checks: [
    {
      id: "m05-adam-first-step",
      prompt: "With bias correction, how big is Adam's very first update to a weight whose first gradient is −50?",
      options: ["50 × η", "η × 0.1", "Exactly η, in the direction against the gradient", "Zero, because v starts at zero"],
      correctIndex: 2,
      explanation: "After correction m̂ = g and √v̂ = |g|, so m̂/√v̂ = ±1 and the step is η whatever the gradient's size.",
    },
    {
      id: "m05-adam-decoupled",
      prompt: "What does AdamW do differently from Adam with an L2 penalty added to the loss?",
      options: [
        "It uses a larger learning rate",
        "It shrinks the weights directly by η·λ·w, outside Adam's averages, so every weight decays in proportion to its size",
        "It removes weight decay entirely",
        "It only decays the biases",
      ],
      correctIndex: 1,
      explanation: "With L2 the decay term is divided by √v̂ like the rest of the gradient, so decay depends on each weight's gradient history. AdamW keeps it separate (Loshchilov & Hutter 2019).",
    },
    {
      id: "m05-adam-warmup",
      prompt: "Llama 2 warms up for 2,000 steps and decays to 10% of the peak. Why the warm-up?",
      options: [
        "To save memory",
        "Early on Adam's statistics are unreliable and gradients are large and inconsistent, so full-size steps risk instability; ramping up avoids that",
        "Because the data is shuffled",
        "To make the loss start higher",
      ],
      correctIndex: 1,
      explanation: "On the tiny GPT at peak 0.03, warm-up cut the early gradient-norm peak from 3.08 to 1.0 and improved the final loss.",
    },
  ],
  oneSentence:
    "Adam keeps running averages of each weight's gradient and squared gradient and steps by m̂/√v̂, so every weight moves about η regardless of its gradient's scale (first step exactly η); AdamW applies weight decay directly to the weights instead of through the gradient; and a short linear warm-up plus cosine decay, the shape GPT-3 and Llama use, matters most when the peak learning rate is high.",
  deeper: [
    {
      label: "Kingma & Ba 2015, Adam: A Method for Stochastic Optimization",
      url: "https://arxiv.org/abs/1412.6980",
      adds: "The algorithm, its bias correction and its default settings.",
    },
    {
      label: "Loshchilov & Hutter 2019, Decoupled Weight Decay Regularization (AdamW)",
      url: "https://arxiv.org/abs/1711.05101",
      adds: "Why L2 and weight decay differ under Adam, and the AdamW fix.",
    },
    {
      label: "Touvron et al. 2023, Llama 2 (§2.2 Training Details)",
      url: "https://arxiv.org/abs/2307.09288",
      adds: "A real pre-training recipe: AdamW, β₂ 0.95, 2,000 warm-up steps, cosine to 10%, decay 0.1, clipping 1.0.",
    },
  ],
};
