import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const gradients: DeepLesson = {
  why: [
    "The last step gave us a score: the average −ln p of the right next tokens. Lower is better. Now we want to make it lower, and the only thing we can change is the weights. GPT-2 small has 124,439,808 of them. Which way should each one move, and by how much?",
    "Trying it blindly is hopeless. Nudge one weight, rerun the model, see whether the loss went down: that's one full forward pass per weight, 124 million passes for a single improvement, and you'd need hundreds of thousands of improvements. Training would take longer than the age of the universe.",
    "What we need is, for every weight at once, the answer to one question: if this weight grew a tiny bit, how much would the loss change? That collection of answers is the **gradient**, and the algorithm that computes all of it in a single backward sweep through the network is **backpropagation**. It's the reason deep learning works at all. In this step you'll read a slope off a real loss curve, push numbers backwards through a small graph by hand, see the surprisingly simple gradient at GPT-2's own logits, and write and check backprop for a small network yourself.",
  ],
  worked: [
    {
      kind: "text",
      text: "Start with the smallest possible network: one weight w, one input x = 1.5, a bias b = −0.2, a tanh, and a squared-error loss against a target t = 0.5. These are toy values chosen to keep the arithmetic readable. The forward pass computes three values; the backward pass multiplies three local slopes, starting from the loss:",
    },
    {
      kind: "table",
      caption: "The chain rule by hand (w = 0.8, x = 1.5, b = −0.2, t = 0.5)",
      columns: ["step", "value", "local slope", "slope value", "gradient so far", "gradient value"],
      rows: [
        ["z = w·x + b", 1.0, "∂z/∂w = x", 1.5, "∂L/∂w", 0.3296],
        ["a = tanh(z)", 0.7616, "∂a/∂z = 1 − a²", 0.42, "∂L/∂z", 0.2197],
        ["L = (a − t)²", 0.0684, "∂L/∂a = 2(a − t)", 0.5232, "∂L/∂a", 0.5232],
      ],
      source: "worked/gradients.py",
    },
    {
      kind: "text",
      text: "Read it from the bottom up: 0.5232 × 0.42 = 0.2197, then × 1.5 = 0.3296. The gradient is positive, so increasing w increases the loss, and training will move w down. Now the real thing. After \"…in possession of a good\" GPT-2 gave the right token \" fortune\" a probability of 0.137. PyTorch's autograd gives the gradient of the loss with respect to each of the 50,257 logits; here are five of them next to p − y:",
    },
    {
      kind: "table",
      caption: "GPT-2's gradient at five of its 50,257 logits",
      columns: ["token", "p", "y (one-hot)", "p − y", "autograd"],
      rows: [
        ["' fortune'", 0.136942, 1, -0.863058, -0.863058],
        ["'ly'", 0.050401, 0, 0.050401, 0.050401],
        ["' and'", 0.049352, 0, 0.049352, 0.049352],
        ["' conscience'", 0.048046, 0, 0.048046, 0.048046],
        ["' will'", 0.046664, 0, 0.046664, 0.046664],
      ],
      source: "worked/gradients.py",
    },
  ],
  concept: [
    {
      heading: "A gradient is a slope for every weight",
      paragraphs: [
        "Pick one weight and freeze all the others. The loss becomes an ordinary function of that one number, and you can draw it. The **derivative** at the current value is the slope of that curve: how much the loss changes per unit change of the weight, for small changes. A slope of −0.86 means that raising the weight by 0.01 lowers the loss by about 0.0086.",
        "The **gradient** is just all of those slopes collected together: one number per weight, with the same shape as the weights. Its sign tells you which way is downhill for each weight, and its size tells you how sensitive the loss is to it. Training moves every weight a small step against its gradient, the subject of the next step.",
        "You can always estimate a slope by brute force: evaluate the loss at w + h and at w − h and divide the difference by 2h. This **central finite difference** is accurate to about h², so with h = 10⁻⁵ it's good to around ten decimal places. It's far too slow for training (two forward passes per weight), but it's the standard way to check a gradient you computed some other way.",
      ],
      formula: {
        expr: "∂L/∂w ≈ (L(w + h) − L(w − h)) / 2h",
        symbols: [
          { sym: "∂L/∂w", meaning: "the slope of the loss with respect to one weight, all the others held fixed" },
          { sym: "h", meaning: "a small step, such as 10⁻⁵; the error of the central difference shrinks like h²" },
        ],
        example: "GPT-2's logit for ' fortune': the slope is p − 1 = −0.8631; the central difference with h = 0.001 agrees to 4 decimals.",
      },
      lab: { view: "slope", label: "One weight, one slope", task: "Move GPT-2's logit for \" fortune\" up and down. Where is the slope steepest, and why does it flatten as the logit grows? Compare finite differences with h = 1 and h = 0.001." },
    },
    {
      heading: "The chain rule: multiply the local slopes",
      paragraphs: [
        "A network is a chain of simple steps, and each step has a simple local slope: a multiplication's slope is the other factor, tanh's slope is 1 − tanh², a square's slope is twice its input. The **chain rule** says the slope of the whole chain is the product of the local slopes along it. If w changes z, z changes a and a changes L, then ∂L/∂w = ∂L/∂a × ∂a/∂z × ∂z/∂w.",
        "The order you multiply in matters for the cost, not for the answer. **Backpropagation** starts at the loss and works backwards. It first computes ∂L/∂a, then reuses it to get ∂L/∂z, then reuses that to get ∂L/∂w. In a real network many weights share the same later steps: every weight in layer 3 needs ∂L/∂(output of layer 3). Backprop computes that once and hands it to all of them, so the whole gradient costs about one extra pass instead of one pass per weight.",
        "When a value feeds into several places, its gradient is the sum of the gradients arriving from each. That's why GPT-2's token-embedding table has the largest gradient of any tensor in the model (norm 15.7 out of 16.1 overall in our recorded step): it's used both at the input and, tied, as the LM head at the output, so gradients arrive from both ends.",
      ],
      formula: {
        expr: "∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w",
        symbols: [
          { sym: "∂L/∂a", meaning: "the gradient arriving from above (from the loss)" },
          { sym: "∂a/∂z, ∂z/∂w", meaning: "local slopes of each step, known from its formula and the forward values" },
        ],
        example: "0.5232 × 0.4200 × 1.5 = 0.3296 for the toy graph.",
      },
      lab: { view: "chain", label: "Chain rule", task: "Run the forward pass, then switch to backward. Change w: which local slope collapses towards zero when tanh saturates, and what happens to ∂L/∂w?" },
    },
    {
      heading: "At the output, the gradient is p − y",
      paragraphs: [
        "Every language model ends with the same two steps: softmax turns the logits z into probabilities p, and cross-entropy takes −ln p of the target. You could backpropagate through them separately, but put together they simplify to something remarkable: the gradient with respect to the logits is p − y, where y is the one-hot vector of the target.",
        "Here's why. The loss is −z_y + ln Σⱼ e^(zⱼ). Differentiate with respect to any logit zᵢ: the second term gives e^(zᵢ) / Σⱼ e^(zⱼ), which is just pᵢ, and the first term gives −1 when i is the target and 0 otherwise. So ∂L/∂zᵢ = pᵢ − yᵢ.",
        "Read it as an instruction. For the right token the gradient is p − 1, negative, so a step raises its logit, harder the less probability it got. For every wrong token the gradient is +p, so a step lowers its logit in proportion to how much probability it stole. The gradients sum to zero. GPT-2's real autograd values match p − y to 1.7 × 10⁻¹⁸, which is rounding error in 64-bit floats.",
        "This is also why the softmax and the loss are fused in real code (PyTorch's cross_entropy takes logits, not probabilities). Computing p first and taking its log separately is slower and loses precision exactly where p is tiny.",
      ],
      formula: {
        expr: "∂L/∂z = softmax(z) − onehot(y)",
        symbols: [
          { sym: "z", meaning: "the logits at one position (50,257 numbers for GPT-2)" },
          { sym: "y", meaning: "the target as a one-hot vector: 1 at the right token, 0 elsewhere" },
        ],
        example: "' fortune' with p = 0.136942: ∂L/∂z = −0.863058, exactly what autograd returns.",
      },
      mistake: "Getting the sign the wrong way round, or forgetting the −1. A gradient of p alone (without − y) would push every logit down, the right one included; a gradient of y − p would make the model less likely to predict the text it's trained on. Check that the target's gradient is negative and that the gradients sum to zero.",
      lab: { view: "p-minus-y", label: "p − y on GPT-2", task: "Compare autograd's column with p − y. Then raise the step size: how much does the right logit rise, and which wrong token falls the most?" },
    },
    {
      heading: "Backprop through a network, and how to check it",
      paragraphs: [
        "A layer computes h = tanh(x W₁ + b₁), and the next computes logits z = h W₂ + b₂. Going backwards, you already have dz = p − y. A weight's gradient is its input times the gradient arriving at its output: dW₂ = outer(h, dz), and db₂ = dz. To keep going down, send the gradient through the weights, dh = W₂ dz, then through tanh's local slope, da = dh × (1 − h²). Then the same pattern gives dW₁ = outer(x, da) and db₁ = da. Every layer repeats this: weight gradient from input × upstream gradient, then pass the gradient down.",
        "Notice what the backward pass needs: h, the forward values of every layer. Training has to keep all those **activations** in memory until the backward pass uses them. That's a big part of why training needs far more memory than inference, a theme of step 6.",
        "Notice the cost too. The backward pass does about twice the work of the forward pass, one product to get each weight's gradient and one to pass the gradient down. Our recorded GPT-2 step on 256 tokens took 238 ms forward and 556 ms backward on a CPU, 2.3×, and gave all 124,439,808 parameters a gradient from a single loss. The rule of thumb that training costs about 3× a forward pass, 6 operations per parameter per token, comes straight from this and returns in step 7.",
        "Hand-written gradients are easy to get subtly wrong, and a wrong gradient often still trains, just badly. The cure is a **gradient check**: compare every analytic gradient with a central finite difference on a small network. They should agree to about 10⁻⁷ or better; anything bigger means a bug. Frameworks like PyTorch do backprop for you with **autograd**, which builds the chain of local slopes as the forward pass runs, but the check is still how you test a custom layer.",
      ],
      lab: { view: "backprop-net", label: "Backprop and gradient check", task: "Check that the backprop gradients pass the gradient check. Then switch on the bug (forget tanh's slope): how big is the error, and which matrix is wrong?" },
    },
  ],
  guided:
    "Before opening **p − y on GPT-2**, predict the sign of the gradient at the right token's logit, and what all 50,257 gradients add up to. Then use **Backprop and gradient check** to see how a gradient check catches a one-line bug.",
  build: {
    id: "m05-gradients",
    title: "Write gradients by hand and check them",
    packages: ["numpy"],
    data: "m05",
    parts: [
      part("gradients", "p1", "Write a central finite-difference gradient for any function of an array: the tool you'll use to check everything else.", [
        "Loop over `np.ndindex(w.shape)`, bump one entry by +h and −h, and restore it afterwards.",
        "Divide the difference by `2 * h`, not `h`.",
      ]),
      part("gradients", "p2", "Compute the cross-entropy loss and its gradient at the logits, then reproduce PyTorch's autograd value on GPT-2's real prediction.", [
        "The gradient is the softmax probabilities with 1 subtracted at the target.",
        "Copy `p` before changing it: `grad = p.copy(); grad[y] -= 1`.",
      ]),
      part("gradients", "p3", "Backpropagate through a two-layer tanh network by hand, and pass a gradient check on every weight.", [
        "`dW2 = np.outer(h, dz)`; send the gradient down with `dh = W2 @ dz`.",
        "Multiply by tanh's slope `1 - h ** 2` before `dW1 = np.outer(x, da)`.",
      ]),
    ],
  },
  local: [localListing("autograd-check", "Hand-written backprop vs PyTorch autograd", ["torch"])],
  checks: [
    {
      id: "m05-grad-sign",
      prompt: "A weight's gradient is +0.33. What will a gradient-descent step do to it?",
      options: ["Increase it, because the gradient is positive", "Decrease it: the gradient points uphill, and the step moves against it", "Leave it alone", "Set it to 0.33"],
      correctIndex: 1,
      explanation: "A positive gradient means increasing the weight increases the loss, so the step goes the other way: w ← w − η × 0.33.",
    },
    {
      id: "m05-grad-softmax",
      prompt: "A model gives the target token probability 0.9 and a wrong token probability 0.06. What are their gradients at the logits?",
      options: ["−0.1 and +0.06", "+0.9 and +0.06", "−0.9 and −0.06", "0 and 0, because the model is right"],
      correctIndex: 0,
      explanation: "p − y: 0.9 − 1 = −0.1 for the target (a small push up, it's already likely) and 0.06 − 0 = +0.06 for the wrong token.",
    },
    {
      id: "m05-grad-cost",
      prompt: "Why is backpropagation much faster than nudging each weight and rerunning the model?",
      options: [
        "It approximates the gradient with fewer decimals",
        "It skips layers that don't matter",
        "It works backwards once, reusing each layer's upstream gradient for every weight below it, so the whole gradient costs about two forward passes",
        "It only computes gradients for the last layer",
      ],
      correctIndex: 2,
      explanation: "Nudging needs a forward pass per weight (124 million for GPT-2). Backprop shares the gradient flowing into each layer among all its weights; recorded on GPT-2, the backward pass took 2.3× the forward pass.",
    },
  ],
  oneSentence:
    "The gradient holds one slope per weight, how the loss changes if that weight grows a little; backpropagation gets all of them in one backward sweep by multiplying local slopes with the chain rule and reusing each layer's upstream gradient, it starts from p − y at the logits, costs about twice a forward pass, and is tested with a central finite-difference gradient check.",
  deeper: [
    {
      label: "Rumelhart, Hinton & Williams 1986, Learning representations by back-propagating errors",
      url: "https://www.nature.com/articles/323533a0",
      adds: "The paper that made backpropagation the standard way to train neural networks.",
    },
    {
      label: "Karpathy, micrograd",
      url: "https://github.com/karpathy/micrograd",
      adds: "A tiny autograd engine in about 100 lines of Python: the chain rule as code.",
    },
    {
      label: "CS231n, Backpropagation, intuitions",
      url: "https://cs231n.github.io/optimization-2/",
      adds: "Gates, local gradients and the patterns (add, multiply, max) worked on circuits.",
    },
  ],
};
