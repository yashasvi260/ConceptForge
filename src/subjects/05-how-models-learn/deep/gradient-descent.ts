import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const gradientDescent: DeepLesson = {
  why: [
    "You now have both halves of what training needs: a loss that says how wrong the model is, and a gradient that says, for every weight, which way is uphill. Training is what you do with them, and the basic move is almost embarrassingly simple: nudge every weight a little bit downhill, recompute, and repeat, hundreds of thousands of times.",
    "The hard part is the size of the nudge. Every training run has a number, the **learning rate**, that sets it, and it's the single most consequential setting in deep learning. Make it too small and training crawls, wasting compute you paid for. Make it too big and the loss doesn't just stall, it explodes, and the run is lost.",
    "Two more practical questions come with it. Computing the exact gradient means running the whole training set through the model, which is impossible for trillions of tokens, so how much data do you look at per step? And when the loss surface is a long, narrow valley, how do you keep from zig-zagging across it? In this step you'll answer all three, first on a toy surface you can see, then on real training runs of a small GPT that we trained on *Pride and Prejudice* with six different learning rates.",
  ],
  worked: [
    {
      kind: "text",
      text: "Start with the simplest loss there is, L(w) = (w − 3)², whose minimum is at w = 3. Its gradient is 2(w − 3), and the update is w ← w − η · 2(w − 3). Here are four steps from w = 0 with three learning rates:",
    },
    {
      kind: "table",
      caption: "Gradient descent on L(w) = (w − 3)², starting at w = 0",
      columns: ["step", "w with η = 0.1", "w with η = 0.5", "w with η = 1.1"],
      rows: [
        [0, 0.0, 0.0, 0.0],
        [1, 0.6, 3.0, 6.6],
        [2, 1.08, 3.0, -1.32],
        [3, 1.464, 3.0, 8.184],
        [4, 1.7712, 3.0, -3.2208],
      ],
      source: "worked/gradient-descent.py",
    },
    {
      kind: "text",
      text: "η = 0.1 creeps towards 3, η = 0.5 lands on it in one step, and η = 1.1 overshoots further every time, bouncing between sides and growing. Now the real thing: a 2-layer GPT with 115,157 parameters, trained on characters of the book with plain SGD from the same starting weights on the same batches. Only the learning rate differs:",
    },
    {
      kind: "table",
      caption: "Plain SGD at six learning rates on a tiny GPT (validation loss)",
      columns: ["learning rate", "after 100 steps", "after 500 steps", "after 1,500 steps"],
      rows: [
        [0.01, 4.0373, 2.9589, 2.7561],
        [0.1, 2.8206, 2.594, 2.4768],
        [0.3, 2.697, 2.4997, 2.3794],
        [1, 2.6154, 2.4258, 1.9218],
        [3, "—", "—", "diverged at step 7"],
        [10, "—", "—", "diverged at step 4"],
      ],
      source: "worked/gradient-descent.py",
    },
  ],
  concept: [
    {
      heading: "Step downhill, repeat",
      paragraphs: [
        "The gradient points in the direction where the loss rises fastest. **Gradient descent** goes the other way: w ← w − η · ∇L(w), for every weight at once. η (eta) is the learning rate. Near the current point the loss is close to a straight slope, so a small enough step against it is guaranteed to lower the loss; that's the whole justification.",
        "Picture the loss as a landscape over the weights. For two weights it's a surface you could draw; for 115,157 it isn't, but the geometry is the same. Real loss surfaces are rarely round bowls. They're **ravines**: steep in a few directions and nearly flat in most. The toy surface in the lab, L = ½(w₁² + 20·w₂²), is twenty times steeper across than along, and it shows the central problem in miniature.",
        "In the steep direction the gradient is large, so a step there is large too. If η is big enough, that step jumps past the bottom of the ravine to the other wall, which is even higher, and the next step jumps back further still. On a surface with curvature c, plain gradient descent converges only if η < 2/c; for the toy ravine that's 2/20 = 0.1. Meanwhile progress along the flat direction is slow, because its gradient is small. The steep directions cap the learning rate and the flat ones set how long training takes.",
      ],
      formula: {
        expr: "w ← w − η · ∇L(w),   stable only if η < 2 / c_max",
        symbols: [
          { sym: "η", meaning: "the learning rate: how far to move per unit of gradient" },
          { sym: "∇L(w)", meaning: "the gradient of the loss at the current weights" },
          { sym: "c_max", meaning: "the curvature of the steepest direction (on L = ½Σcᵢwᵢ², the largest cᵢ)" },
        ],
        example: "Toy ravine with c = 1 and 20: stable below η = 0.1; at η = 0.05 it reaches loss 10⁻⁶ in 155 steps.",
      },
      lab: { view: "descent", label: "Toy ravine", task: "Start at η = 0.05, then push it past 0.1. Where does the path start zig-zagging, and where does it blow up? Then try a very small η: what limits progress now?" },
    },
    {
      heading: "Choosing the learning rate, on a real model",
      paragraphs: [
        "On a real network you can't compute c_max, so the learning rate is found by trying. The worked table shows what that looks like. At 0.01 the run learns, but after 1,500 steps it's at 2.76, where the lr-1 run was before step 100. Each 3× or 10× increase helps, right up to lr 1, which ends at 1.92. Then the next step up, lr 3, fails completely: the loss goes from 4.66 to 3.53, bounces up to 5.2 at step 4 and to 231 at step 7. There is no gentle middle ground.",
        "That shape is typical: the best learning rate sits just below the one that diverges. That's why practitioners sweep learning rates on a log scale (1e-4, 3e-4, 1e-3, …) and why blow-ups are so common: the setting you want is close to the cliff.",
        "A divergence shows up first in the **gradient norm**, the length of the whole gradient vector. In our lr-3 run it was 0.74 at step 1 and 56 at step 6, before the loss went through the roof. A common safeguard is **gradient clipping**: if the norm exceeds a limit (1.0 for GPT-3 and Llama 2), scale the whole gradient down to that length. Clipping guards against the odd bad batch; it can't rescue a learning rate that's simply too high. Our lr-10 run clipped at 1.0 still bounced and blew up by step 8.",
      ],
      mistake: "Comparing learning rates by the first few steps. A too-large learning rate often looks best at first (bigger steps, faster early drop) and then diverges or stalls. Compare runs over a meaningful number of steps, on validation loss.",
      lab: { view: "lr-sweep", label: "Learning-rate sweep", task: "Before you look, predict which of the six learning rates ends lowest. Then pick lr 3: how many steps did it survive, and what did its loss do first?" },
    },
    {
      heading: "Mini-batches: a noisy gradient that's cheap",
      paragraphs: [
        "The true gradient is the average over the whole training set, 620,663 characters here and trillions of tokens for an LLM. Computing it for every step is out of the question. Instead each step samples a **mini-batch** (32 sequences of 64 characters in our runs), computes the gradient on it, and steps. This is **stochastic gradient descent** (SGD): each step's direction is an unbiased but noisy estimate of the true one.",
        "How noisy? We measured it on the tiny GPT by comparing mini-batch gradients with a gradient over 2,048 sequences. At the start of training a single sequence already points in roughly the right direction (cosine 0.56), and 16 sequences reach 0.94. After 500 steps of training it's much worse: one sequence gives 0.13, and even 256 only reach 0.90. Early on, every example agrees that, say, spaces and vowels are common; later the easy lessons are learned, and the remaining signal is subtle and different in each batch.",
        "Averaging B samples cuts the noise by √B: quadrupling the batch halves it but costs four times as much compute per step. So there's a trade-off. Small batches take many cheap noisy steps; large batches take fewer accurate ones that use the hardware better. Large LLM runs use millions of tokens per step (Llama 2: 4M) and even grow the batch during training as the gradient gets noisier. Llama 3 405B went from 4M to 8M to 16M tokens. One pass through the whole training set is an **epoch**; LLM pre-training usually sees most of its data only once.",
      ],
      lab: { view: "batch-noise", label: "Mini-batch noise", task: "Compare batch sizes at initialisation and after 500 steps. How big a batch do you need for a cosine of 0.9 in each case?" },
    },
    {
      heading: "Momentum: keep rolling along the flat directions",
      paragraphs: [
        "In a ravine, gradient descent wastes most of its effort. The steep direction makes it zig-zag from wall to wall, and the flat direction, where it actually needs to go, gets only tiny steps. **Momentum** fixes both by giving the update a memory: keep a running velocity v ← β·v + g, and step w ← w − η·v. Components of the gradient that keep pointing the same way add up, and components that flip sign each step cancel out.",
        "With β = 0.9 a steady gradient builds a velocity of up to 10× a single gradient (1 / (1 − β)), so the effective step along consistent directions is about ten times larger. On the toy ravine at η = 0.02, plain descent needs 394 steps to reach a loss of 10⁻⁶; with momentum 0.9 it needs 131, three times fewer. On the real model, momentum 0.9 at lr 0.3 ends at a validation loss of 1.53, better than any plain-SGD run, including lr 1 (1.92).",
        "Frameworks disagree on the exact formula. PyTorch uses v ← β·v + g; some textbooks use v ← β·v + (1 − β)·g, which takes steps 10× smaller for the same η at β = 0.9. The \"Run it locally\" listing checks this on the ravine. When you copy a learning rate from a paper, check which convention its code used.",
      ],
      formula: {
        expr: "v ← β·v + ∇L(w),   w ← w − η·v",
        symbols: [
          { sym: "v", meaning: "the velocity: a running sum of past gradients, decaying by β each step" },
          { sym: "β", meaning: "how much of the last velocity to keep, usually 0.9" },
        ],
        example: "Steady gradient g = 1, β = 0.9: v goes 1, 1.9, 2.71, … towards 10.",
      },
      lab: { view: "momentum", label: "Momentum", task: "Turn momentum on and off on the ravine at η = 0.02 and compare the step counts. Then read the real runs below: which beats which, at the same learning rate?" },
    },
  ],
  guided:
    "Before opening **Learning-rate sweep**, predict which of 0.01, 0.1, 0.3, 1, 3 and 10 gives the lowest loss after 1,500 steps of plain SGD, and whether the one just above it will do slightly worse or fail completely. Then use **Toy ravine** to find the exact learning rate where descent stops converging.",
  build: {
    id: "m05-gradient-descent",
    title: "Gradient descent, mini-batch SGD, momentum and clipping",
    packages: ["numpy"],
    data: "m05",
    parts: [
      part("gradient-descent", "p1", "Write the gradient-descent update and run it on the toy ravine, then show where the stable learning rate ends.", [
        "The step is `w - lr * grad`.",
        "The limit is `2 / max(curvatures)`.",
      ]),
      part("gradient-descent", "p2", "Train least squares with mini-batch SGD: shuffle each epoch, step on every batch, and reach the exact answer.", [
        "`order = rng.permutation(len(X))`, then batches `order[i:i + batch_size]`.",
        "The gradient of mean((Xw − y)²) on a batch is `2 * Xb.T @ (Xb @ w - yb) / len(b)`.",
      ]),
      part("gradient-descent", "p3", "Add PyTorch-style momentum and gradient clipping by global norm.", [
        "`v = beta * v + grad`, then `w - lr * v`.",
        "Global norm = √(sum of every array's squared entries); scale every array by `min(1, max_norm / norm)`.",
      ]),
    ],
  },
  local: [localListing("sgd-momentum", "PyTorch's SGD momentum vs the update by hand", ["torch"])],
  checks: [
    {
      id: "m05-gd-cliff",
      prompt: "Plain SGD on the tiny GPT ends at 1.92 with lr 1. What happens at lr 3?",
      options: ["It ends a little worse, around 2.0", "It ends a little better", "It diverges within 7 steps: the loss reaches 231", "It learns, but more slowly"],
      correctIndex: 2,
      explanation: "The best learning rate sits just below the one that diverges. Each step overshoots further in the steepest direction until the loss explodes.",
    },
    {
      id: "m05-gd-batch",
      prompt: "Quadrupling the batch size from 64 to 256 sequences mostly…",
      options: [
        "Makes each step 4× more accurate",
        "Halves the noise in the gradient (√4 = 2) at 4× the compute per step",
        "Has no effect on the gradient",
        "Changes which direction is downhill",
      ],
      correctIndex: 1,
      explanation: "Averaging B samples divides the noise by √B. Measured on the tiny GPT after 500 steps, the error fell from 95% to 50% of the gradient's length.",
    },
    {
      id: "m05-gd-momentum",
      prompt: "Why does momentum help in a long, narrow ravine?",
      options: [
        "It increases the learning rate in every direction equally",
        "Gradient components that keep the same sign add up while ones that flip sign cancel, so it speeds up along the valley and damps the zig-zag",
        "It computes the exact gradient instead of a mini-batch estimate",
        "It stops the loss from ever increasing",
      ],
      correctIndex: 1,
      explanation: "The velocity is a decaying sum of past gradients. Across the ravine they alternate and cancel; along it they agree and build up.",
    },
  ],
  oneSentence:
    "Gradient descent moves every weight a learning rate's worth against its gradient, which works only below a limit set by the steepest direction (the best rate sits just under the one that diverges); real training uses noisy mini-batch gradients, whose noise falls with √B, adds momentum to roll along the flat directions, and clips the gradient norm as a guard.",
  deeper: [
    {
      label: "Goodfellow, Bengio & Courville, Deep Learning, ch. 8: Optimization for Training Deep Models",
      url: "https://www.deeplearningbook.org/contents/optimization.html",
      adds: "Mini-batches, ill-conditioning, momentum and learning-rate choice in depth.",
    },
    {
      label: "Goh 2017, Why Momentum Really Works (Distill)",
      url: "https://distill.pub/2017/momentum/",
      adds: "An interactive, exact analysis of momentum on quadratic ravines.",
    },
    {
      label: "McCandlish et al. 2018, An Empirical Model of Large-Batch Training",
      url: "https://arxiv.org/abs/1812.06162",
      adds: "The gradient noise scale: why the useful batch size grows as training progresses.",
    },
  ],
};
