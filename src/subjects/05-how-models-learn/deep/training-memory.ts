import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const trainingMemory: DeepLesson = {
  why: [
    "Here's a puzzle. Llama 3 8B in 16-bit takes about 16 GB, so it just about runs on a good consumer GPU. Yet fully fine-tuning the same model needs well over 100 GB, more than any single consumer card. Where does the other 110 GB come from?",
    "From everything training keeps that inference doesn't. Every weight needs a gradient. Adam (step 4) keeps two running averages per weight. And the backward pass (step 2) needs the forward pass's intermediate values, the **activations**, for every layer and every token in the batch. Inference needs none of these.",
    "Memory, not compute, is usually what decides whether you can train a model at all, and it explains a whole family of settings you'll meet in every training script: mixed precision, bf16, gradient checkpointing, gradient accumulation, and later LoRA and QLoRA (Module 14). In this step you'll add up training memory per parameter, then measure it for real: GPT-2 small's weights, gradients, AdamW state and saved activations, counted from the actual tensors at four sequence lengths.",
  ],
  worked: [
    {
      kind: "text",
      text: "We measured GPT-2 small (124,439,808 parameters) during one training step in 32-bit floats, batch 1. Weights, gradients and AdamW's state are counted from the real tensors. The activations are every tensor autograd saved for the backward pass. MB here means 2²⁰ bytes:",
    },
    {
      kind: "table",
      caption: "GPT-2 small in training, measured (MB, batch 1)",
      columns: ["what", "MB"],
      rows: [
        ["weights (fp32)", 474.7],
        ["gradients (fp32)", 474.7],
        ["AdamW m and v (fp32)", 949.4],
        ["activations, 512 tokens", 785.3],
        ["activations, 512 tokens, gradient checkpointing", 120.2],
      ],
      source: "worked/training-memory.py",
    },
    {
      kind: "text",
      text: "Weights, gradients and Adam's two averages come to exactly 16 bytes per parameter, four times the weights alone, and activations add as much again for a single 512-token sequence. Apply 16 bytes per parameter to published model sizes and compare it with 16-bit inference, which needs only the weights:",
    },
    {
      kind: "table",
      caption: "16 bytes per parameter vs 2 for 16-bit inference (GB)",
      columns: ["model", "parameters", "training: weights + gradients + Adam", "inference: 16-bit weights"],
      rows: [
        ["GPT-2 small", 124439808, 2.0, 0.2],
        ["Llama 3 8B", 8030261248, 128.5, 16.1],
        ["GPT-3 175B", 174604259328, 2793.7, 349.2],
      ],
      source: "worked/training-memory.py",
    },
  ],
  concept: [
    {
      heading: "Sixteen bytes per parameter",
      paragraphs: [
        "In plain 32-bit training, every parameter brings four numbers of 4 bytes each: the weight, its gradient, and Adam's m and v. That's 16 bytes. Our GPT-2 measurement confirms it exactly: 474.7 + 474.7 + 949.4 MB is 16 bytes for each of its 124,439,808 parameters.",
        "**Mixed precision** does the forward and backward maths in 16-bit numbers, which halves the weights and gradients used there. But the optimiser can't work in 16 bits. Its updates are often smaller than 16-bit numbers can register (step 4's Adam moves each weight about 10⁻⁴ per step), so a 32-bit **master copy** of the weights is kept, along with 32-bit m and v. That gives 2 + 2 + 4 + 4 + 4 = 16 bytes again, as the ZeRO paper tallies it. Mixed precision doesn't shrink this part of training memory. Its gains are speed (16-bit maths is several times faster on modern GPUs) and smaller activations.",
        "So the rule of thumb is about 16N bytes plus activations. For Llama 3 8B that's 128 GB before a single activation: eight 16 GB GPUs' worth. The ways out all attack one term. **Sharding** (ZeRO, FSDP) splits the 16N across many GPUs. **8-bit optimisers** shrink m and v. **LoRA** freezes the weights, so there are no gradients or Adam state for them. **QLoRA** also stores the frozen weights in 4 bits. Part III builds the last two.",
      ],
      formula: {
        expr: "training memory ≈ 16 · N bytes + activations;   inference ≈ 2 · N bytes (16-bit)",
        symbols: [
          { sym: "N", meaning: "the number of parameters" },
          { sym: "16", meaning: "4 (weights) + 4 (gradients) + 8 (Adam's m and v), or 2 + 2 + 4 + 4 + 4 in mixed precision" },
        ],
        example: "Llama 3 8B: 8.03 × 10⁹ × 16 = 128.5 GB to train; 16.1 GB just to hold it in 16 bits.",
      },
      mistake: "Sizing a GPU for training by the model's download size. The 16-bit checkpoint is 2 bytes per parameter; full training with Adam needs about 8 times that, plus activations. A model that only just fits for inference can't be fully fine-tuned on the same card.",
      lab: { view: "bytes-per-param", label: "Bytes per parameter", task: "Pick Llama 3 8B. How much does mixed precision save over fp32 on weights + gradients + Adam? What does a 16 GB GPU hold for training and for inference?" },
    },
    {
      heading: "Measured: where GPT-2's training memory goes",
      paragraphs: [
        "The weight, gradient and optimiser terms are fixed by the model. The activation term depends on what you feed it. At 128 tokens GPT-2 saved 169 MB of activations, less than its weights; at 1,024 tokens it saved 1,859 MB, more than the weights, gradients and Adam state put together (1,899 MB). Batch 8 would multiply the activations by 8, to almost 15 GB.",
        "What are those activations? For every layer, the backward pass needs the inputs of each matrix multiplication (to compute its weight's gradient, as in step 2), the LayerNorm statistics, the GELU inputs, and, with plain \"eager\" attention, every head's full T × T attention matrix. GPT-2's logits alone, 50,257 scores per position in 32 bits, are 196 MB at 1,024 tokens.",
        "Fitting the measurements shows the structure. Activation memory is a·T + b·T², and fitting just the 128- and 256-token points predicts 512 and 1,024 tokens to within a megabyte. The quadratic term b is exactly 4 bytes per score for 12 layers × 12 heads: the attention matrices. **Memory-efficient attention** (PyTorch's SDPA, FlashAttention) avoids storing them. Measured at 1,024 tokens, SDPA saved 1,283 MB instead of 1,859 MB.",
      ],
      lab: { view: "gpt2-memory", label: "GPT-2's training memory", task: "Slide from 128 to 1,024 tokens. At what length do activations overtake the weights? Then switch on gradient checkpointing." },
    },
    {
      heading: "Gradient checkpointing: recompute instead of store",
      paragraphs: [
        "Activations are only kept because recomputing them costs time. **Gradient checkpointing** (activation recomputation) makes the opposite trade. During the forward pass, keep only each block's input, the checkpoint. During the backward pass, rerun each block's forward pass from its checkpoint to regenerate the activations it needs, use them, and throw them away.",
        "Measured on GPT-2 at 1,024 tokens, saved activations fell from 1,859 MB to 242 MB, 7.7 times less. The price is one extra forward pass per block during the backward pass. Our 512-token training step went from 1,303 ms to 1,526 ms, 17% slower on our CPU. Since a forward pass is roughly a third of a training step (step 2 measured backward at 2.3× forward), the overhead is at most about a third, less when some activations are cheap to keep. In Hugging Face it's one line, model.gradient_checkpointing_enable(), or gradient_checkpointing=True in TrainingArguments, and it's switched on in most fine-tuning recipes for large models.",
        "Checkpointing pairs naturally with gradient accumulation (step 5). Checkpointing shrinks the memory per sequence, so more sequences fit per micro-batch; accumulation then builds the large effective batch the learning rate was tuned for.",
      ],
      formula: {
        expr: "activations ≈ a·T + b·T²   (b = layers × heads × bytes per score, with eager attention)",
        symbols: [
          { sym: "T", meaning: "the sequence length in tokens (multiply everything by the batch size)" },
          { sym: "a", meaning: "the per-token part: matmul inputs, norms, GELU, logits (about 1.25 MB per token for GPT-2 in fp32)" },
          { sym: "b", meaning: "the attention matrices: 12 × 12 × 4 bytes per T² for GPT-2" },
        ],
        example: "GPT-2, 1,024 tokens: 1,858.5 MB measured; with checkpointing, 242.3 MB.",
      },
      lab: { view: "activations", label: "Activations vs length", task: "Compare the four curves. Which is quadratic and which nearly linear? Read off the time checkpointing costs." },
    },
    {
      heading: "Mixed precision: fp16, bf16 and why the exponent matters",
      paragraphs: [
        "A float stores a sign, an **exponent** (the range) and a **mantissa** (the significant digits). fp32 has 8 exponent bits and 23 mantissa bits. **fp16** has 5 and 10: about 3 decimal digits, and a range that tops out at 65,504 and underflows below about 6 × 10⁻⁸. **bf16** (brain float) has 8 and 7: only about 2 decimal digits, but exactly fp32's range.",
        "That range is why bf16 took over. In fp16, small gradients round to zero and large activations overflow to infinity, so fp16 training needs **loss scaling**: multiply the loss by a large factor before backward so gradients stay representable, then divide it back out before the optimiser step, adjusting the factor whenever an overflow appears. bf16 can represent anything fp32 can, roughly, so it usually trains without scaling. That's why modern LLM recipes say bf16=True. The cost is precision: in bf16, 1 + 1/256 rounds to exactly 1, and π becomes 3.140625. That's fine for activations and gradients, but not for accumulating many tiny weight updates, which is exactly why the 32-bit master weights stay.",
        "Under autocast, frameworks choose per operation. Matrix multiplications run in 16 bits; softmax, LayerNorm and the loss stay in 32. So the activation saving is less than half. On our CPU run, bf16 autocast saved 1,641 MB of activations at 1,024 tokens instead of 1,859, and it kept 236 MB of 16-bit weight copies for the backward pass. On GPUs the main prize is speed: tensor cores do 16-bit matrix maths many times faster than 32-bit.",
      ],
      mistake: "Thinking mixed precision halves the memory needed for training. It doesn't change the 16 bytes per parameter for weights, gradients and Adam, because the 32-bit master weights and optimiser state remain. It saves activation memory and time; to cut the per-parameter cost you need sharding, 8-bit optimisers or LoRA.",
      lab: { view: "precision", label: "fp32, bf16, fp16", task: "Store 1 + 1/256, 70,000 and a gradient of 2e-8 in each format. Which format loses digits, which overflows, and which flushes the gradient to zero?" },
    },
  ],
  guided:
    "Before opening **GPT-2's training memory**, predict at what sequence length GPT-2's saved activations become larger than its 475 MB of weights, and what gradient checkpointing does to them. Then use **Bytes per parameter** to see why full fine-tuning Llama 3 8B needs a cluster.",
  build: {
    id: "m05-training-memory",
    title: "Budget training memory, fit activation growth, and round to bf16",
    packages: ["numpy"],
    data: "m05",
    parts: [
      part("training-memory", "p1", "Count bytes per parameter for fp32 and mixed-precision Adam training, and check against GPT-2's measured tensors.", [
        "fp32: weights, gradients, m and v at 4 bytes each.",
        "Mixed: 2 + 2 for the 16-bit weights and gradients, then 4 + 4 + 4 for the master copy, m and v.",
      ]),
      part("training-memory", "p2", "Fit activation memory = a·T + b·T² to two real measurements, predict longer sequences, and identify the T² term.", [
        "Build the 2 × 2 matrix [[T1, T1²], [T2, T2²]] and use `np.linalg.solve`.",
        "Convert b to bytes (× 1024²) and divide by layers × heads.",
      ]),
      part("training-memory", "p3", "Round numbers to bf16 and fp16 and see what each keeps and loses.", [
        "bf16: add `0x7FFF + ((bits >> 16) & 1)` to the float32 bits, then keep the top 16 bits with `& 0xFFFF0000`.",
        "fp16: NumPy has it built in, `astype(np.float16)`.",
      ]),
    ],
  },
  local: [localListing("training-memory", "GPT-2's training memory, counted from the real tensors", ["torch", "transformers"])],
  checks: [
    {
      id: "m05-mem-16",
      prompt: "Roughly how much GPU memory does full fine-tuning of a 7-billion-parameter model with AdamW need for weights, gradients and optimiser state, in mixed precision?",
      options: ["14 GB, the size of its 16-bit checkpoint", "28 GB", "About 112 GB: 16 bytes per parameter", "7 GB"],
      correctIndex: 2,
      explanation: "2 (16-bit weights) + 2 (gradients) + 4 (fp32 master) + 4 + 4 (Adam m, v) = 16 bytes × 7 × 10⁹ = 112 GB, before activations.",
    },
    {
      id: "m05-mem-ckpt",
      prompt: "Gradient checkpointing cut GPT-2's saved activations at 1,024 tokens from 1,859 MB to 242 MB. What did it cost?",
      options: [
        "Accuracy: the gradients are approximate",
        "Time: each block's forward pass is rerun during the backward pass (17% slower in our measurement)",
        "Nothing at all",
        "It doubles the optimiser state",
      ],
      correctIndex: 1,
      explanation: "The gradients are exactly the same; the activations are recomputed from each block's saved input instead of being stored.",
    },
    {
      id: "m05-mem-bf16",
      prompt: "Why do most LLM recipes use bf16 rather than fp16?",
      options: [
        "bf16 is more precise",
        "bf16 has fp32's exponent range, so gradients don't underflow and activations don't overflow, and no loss scaling is needed",
        "bf16 uses fewer bytes than fp16",
        "fp16 isn't supported by PyTorch",
      ],
      correctIndex: 1,
      explanation: "Both are 2 bytes. bf16 gives up mantissa bits (about 2 decimal digits) to keep 8 exponent bits; fp16 overflows above 65,504 and underflows below about 6 × 10⁻⁸.",
    },
  ],
  oneSentence:
    "Training with Adam holds about 16 bytes per parameter (weights, gradients, a 32-bit master copy and Adam's m and v, even in mixed precision) plus activations that grow with batch and sequence length, quadratically with eager attention; gradient checkpointing trades a re-run of the forward pass for several times less activation memory, and bf16 keeps fp32's range with fewer digits.",
  deeper: [
    {
      label: "Rajbhandari et al. 2020, ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
      url: "https://arxiv.org/abs/1910.02054",
      adds: "The 16-bytes-per-parameter accounting for mixed-precision Adam, and how sharding removes the redundancy.",
    },
    {
      label: "Micikevicius et al. 2018, Mixed Precision Training",
      url: "https://arxiv.org/abs/1710.03740",
      adds: "Master weights and loss scaling for fp16 training.",
    },
    {
      label: "Chen et al. 2016, Training Deep Nets with Sublinear Memory Cost",
      url: "https://arxiv.org/abs/1604.06174",
      adds: "Gradient checkpointing: trading recomputation for memory.",
    },
  ],
};
