import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const nextTokenLoss: DeepLesson = {
  why: [
    "Modules 03 and 04 took a trained model apart: tokens go in, vectors flow up through the blocks, logits come out, and a sampler picks the next token. Every step used weights, 124 million of them for GPT-2 small, and we never asked where they came from. Nobody typed them in. They started as random numbers and were nudged, billions of times, until the model got good at one task. This module is about that nudging.",
    "Before you can nudge anything you need a score: one number that says how good the model is right now, so you can tell whether a change helped. For a language model that number is the **next-token loss**. It is the same −ln p you met at the end of Module 04, now used to train the model rather than just to read off how good it is.",
    "The remarkable part is where the right answers come from. Classifying emails or reading passports needs people to label examples, and labels are slow and expensive. Next-token prediction needs no labels at all: in any text, the right answer at each position is simply the token that comes next. That's why a model can learn from trillions of tokens of books and web pages that nobody annotated. In this step you'll turn a real sentence into training examples, compute the loss GPT-2 actually gets on it, and learn how to tell a good loss from a bad one.",
  ],
  worked: [
    {
      kind: "text",
      text: "Let's take the most famous first sentence in English fiction, the opening of *Pride and Prejudice*. GPT-2 splits it into 26 tokens. Shift the sentence one token to the left and every position gets a target: after \"It\" comes \" is\", after \" is\" comes \" a\", and so on. Here are the first 8 of the 25 examples, with the probability GPT-2 small really gave each target and the loss, −ln p:",
    },
    {
      kind: "table",
      caption: "The first 8 of 25 training examples in one sentence",
      columns: ["input token", "target (next token)", "p(target)", "loss = −ln p"],
      rows: [
        ["'It'", "' is'", 0.055028, 2.8999],
        ["' is'", "' a'", 0.055816, 2.8857],
        ["' a'", "' truth'", 0.000539, 7.5262],
        ["' truth'", "' universally'", 0.066913, 2.7044],
        ["' universally'", "' acknowledged'", 0.217099, 1.5274],
        ["' acknowledged'", "','", 0.062439, 2.7736],
        ["','", "' that'", 0.36301, 1.0133],
        ["' that'", "' a'", 0.026545, 3.6289],
      ],
      source: "worked/next-token-loss.py",
    },
    {
      kind: "text",
      text: "\" truth\" after \"It is a\" was a real surprise (about 1 in 1,860, loss 7.53); \" that\" after the comma was easy. Average all 25 losses and you get 2.995, exactly what Hugging Face reports for this sentence. Is 2.995 good? A loss means little on its own, so here are five on the same 1,023 predictions, the first 1,024 tokens of the book:",
    },
    {
      kind: "table",
      caption: "Five losses on the same 1,023 predictions",
      columns: ["model", "loss (nats per token)", "perplexity"],
      rows: [
        ["uniform guess (ln V)", 10.8249, 50257],
        ["untrained GPT-2", 11.0654, 63921],
        ["trained GPT-2, words shuffled", 7.4121, 1656],
        ["word counts from the rest of the book", 6.3062, 548],
        ["trained GPT-2", 3.0487, 21.1],
      ],
      source: "worked/next-token-loss.py",
    },
  ],
  concept: [
    {
      heading: "The text is its own label",
      paragraphs: [
        "Take any sequence of token ids x₁, x₂, …, x_T. The training examples are its prefixes: from x₁ predict x₂, from x₁x₂ predict x₃, and so on up to predicting x_T from everything before it. In code that is one line, `inputs = ids[:-1]` and `targets = ids[1:]`: the same array, shifted by one. A sequence of T tokens gives T − 1 examples.",
        "You might expect training to run the model 25 times for a 25-example sentence, once per prefix. It doesn't. Thanks to the causal mask from Module 03, position t can only see tokens 1 to t, so a single forward pass produces all T − 1 predictions at once, each made without peeking at its own answer. One GPT-2 window of 1,024 tokens is 1,023 examples in one pass; a batch of 8 such windows is 8,184. That parallelism is a big part of why decoders train so efficiently.",
        "Learning without human labels like this is called **self-supervised** learning, and pre-training on it produces a **base model** (also called a foundation model). A base model continues text; it doesn't follow instructions. Fine-tuning (Part III) reuses exactly this objective on curated text, and is what turns a base model into an assistant.",
      ],
      lab: { view: "shift-targets", label: "Inputs and targets", task: "Slide through the 25 positions of the real sentence. At each one, which tokens can the model see, and which is the target? Find the position where GPT-2 was most surprised." },
    },
    {
      heading: "Cross-entropy: the price of the right answer's probability",
      paragraphs: [
        "At each position the model outputs a probability for every token in its vocabulary. The target is one token. **Cross-entropy** scores the prediction by looking only at the probability given to that target: loss = −ln p(target). If the model gave the right token 0.97, as GPT-2 did for \" of\" after \" possession\", the loss is 0.026. If it gave about 1 in 1,860, as for \" truth\", the loss is 7.53.",
        "Why the logarithm? Three reasons. First, the probability of a whole text is the product of its next-token probabilities, and the log turns that product into a sum, so the average loss is just the average of per-token losses. Second, the log punishes confident mistakes hard: halving the probability always adds ln 2 = 0.693, so going from 0.01 to 0.0001 costs as much as going from 1 to 0.01. A model can't get away with being sure and wrong. Third, as you'll see in the next step, it gives a beautifully simple gradient.",
        "The name comes from information theory. The cross-entropy between the true distribution y (all its mass on the target, a **one-hot** vector) and the model's distribution p is −Σᵢ yᵢ ln pᵢ, and with a one-hot y every term but one is zero. Natural logs give the loss in **nats**; divide by ln 2 for **bits**. Frameworks use nats, and so does every loss in this module.",
        "Real training code adds one detail: padding. When sequences of different lengths share a batch, the short ones are padded, and those positions must not count. PyTorch and Hugging Face mark them with the target id −100 and leave them out of the mean.",
      ],
      formula: {
        expr: "loss = −(1/N) Σₜ ln p(xₜ₊₁ | x₁ … xₜ)",
        symbols: [
          { sym: "xₜ₊₁", meaning: "the token that really comes next at position t (the target)" },
          { sym: "p(xₜ₊₁ | x₁ … xₜ)", meaning: "the probability the model gave it, from the logits at position t" },
          { sym: "N", meaning: "the number of predictions averaged, T − 1 per sequence, minus any padding" },
        ],
        example: "GPT-2 on the opening sentence: the mean of 25 losses, from 0.026 (' of' after ' possession') up to 7.526 (' truth'), is 2.995.",
      },
      mistake: "Forgetting the shift. If the targets are the inputs themselves, each position only has to copy its own token, which the model can see; the loss falls towards zero, and the model learns nothing about what comes next. A suspiciously fast drop to near-zero loss is the classic sign.",
      lab: { view: "ce-curve", label: "−ln p", task: "Move p from 1 down to 0.0001. How much does each halving add? Then compare the 25 amber dots: which predictions cost GPT-2 the most?" },
    },
    {
      heading: "What a good loss looks like",
      paragraphs: [
        "A loss of 3.05 means nothing until you compare it with something. The first yardstick is the **uniform guess**: give every one of V tokens probability 1/V, and every prediction costs ln V. For GPT-2's 50,257 tokens that's 10.82. Any model that has learned anything must beat it.",
        "A model fresh from random initialisation should start near ln V, and untrained GPT-2 does: 11.07. It's a little worse than uniform, because random logits are not perfectly flat, and the softmax rewards some tokens by chance. This makes a very useful sanity check: if your first logged loss is far from ln V, something is wrong before training even starts.",
        "The next yardstick needs no neural network at all: count how often each token appears in the rest of the book, and predict by frequency alone, ignoring context. That scores 6.31 on the first page. It knows that \" the\" and \",\" are common, and that's worth 4.5 nats over guessing. Trained GPT-2 with real context scores 3.05, so context is worth another 3.3 nats per token.",
        "The most revealing number is the shuffled one. Feed trained GPT-2 the same 1,024 tokens in random order and it scores 7.41, worse than the word-count model. GPT-2 bets heavily on grammar and meaning, and when the text has neither, those confident bets are punished. The loss measures how well a model's expectations match the text, not some fixed skill.",
      ],
      lab: { view: "loss-baselines", label: "Five baselines", task: "Before looking, rank the five models from best to worst. Were you surprised by shuffled GPT-2? Switch to perplexity and see how the gaps change." },
    },
    {
      heading: "Perplexity, bits per character, and what loss can't tell you",
      paragraphs: [
        "**Perplexity** is e^loss: trained GPT-2's 3.0487 becomes 21.1, read as \"as unsure as choosing fairly among 21 tokens\". It's popular because it's easier to picture than nats, but it depends on the tokenizer. Longer tokens carry more information each, so the same model looks more perplexed per token. GPT-2's page averages 3.73 characters per token; a character-level model on the same text would have a far lower per-token perplexity without being any better.",
        "The fix is to spread the total surprise over something every model shares: characters or bytes. GPT-2's 1,023 predictions cost 3,119 nats in all, over 3,815 characters: 1.18 **bits per character**. That's the unit to use when comparing models with different tokenizers, which is why many papers report bits per byte.",
        "Next-token prediction isn't the only objective. BERT-style encoders (Module 01) are trained with **masked language modelling**: hide about 15% of the tokens and predict them from both sides. It's the same cross-entropy, but only the hidden positions are scored, so each pass yields fewer examples, and the model can't generate text left to right.",
        "Finally, a low loss is not the same as a useful model. Loss rewards matching the training text: the model learns to predict what people wrote, including their mistakes, not what is true or helpful. It says nothing about following instructions, being consistent or being safe, which is why the later modules evaluate models with tasks and judges, not perplexity alone (Module 17).",
      ],
      mistake: "Comparing perplexities across models with different tokenizers. A model with a 128,000-token vocabulary and one with a 32,000-token vocabulary can have very different perplexities on the same text while being equally good. Compare bits per character (or per byte), or only compare models that share a tokenizer.",
      lab: { view: "per-char", label: "Per token or per character", task: "Switch between GPT-2, word counts and uniform. Per-token perplexity varies hugely; what happens to bits per character? Then try the single sentence." },
    },
  ],
  guided:
    "Before opening **Five baselines**, predict which scores better on the first page of the book: GPT-2 reading the words in random order, or a model that only counts how often each word appears. Then use **Inputs and targets** to find the token GPT-2 found hardest in the opening sentence.",
  build: {
    id: "m05-next-token-loss",
    title: "Build the training objective: shifted targets, cross-entropy and baselines",
    packages: ["numpy"],
    data: "m05",
    parts: [
      part("next-token-loss", "p1", "Turn a real sentence and a batch into inputs and targets, and count the predictions one training step scores.", [
        "Targets are `ids[1:]`, inputs `ids[:-1]`.",
        "For a 2-D batch, slice the sequence axis: `batch[:, :-1]` and `batch[:, 1:]`.",
      ]),
      part("next-token-loss", "p2", "Write the cross-entropy loss used in training: a stable log-softmax per row, the target's entry, padding left out, averaged.", [
        "Subtract each row's max, then `s - np.log(np.exp(s).sum(axis=1, keepdims=True))`.",
        "`logp[np.arange(N), targets]` picks one entry per row; filter with `targets != ignore_index` first.",
      ]),
      part("next-token-loss", "p3", "Compute the baselines: a uniform guess, a word-count model on real counts from the book, and bits per character.", [
        "The uniform loss is `math.log(vocab_size)`.",
        "Bits per character = loss per token × predictions ÷ characters ÷ ln 2.",
      ]),
    ],
  },
  local: [localListing("hf-loss", "GPT-2's loss with Hugging Face, by hand, and untrained", ["torch", "transformers"])],
  checks: [
    {
      id: "m05-ntl-count",
      prompt: "A training batch holds 4 sequences of 2,048 tokens each. How many next-token predictions does one step score?",
      options: ["4", "2,048", "8,188: 4 × 2,047", "8,192: 4 × 2,048"],
      correctIndex: 2,
      explanation: "Each sequence of T tokens gives T − 1 (input, target) pairs, because the last token has nothing after it. The causal mask lets all of them be scored in one forward pass.",
    },
    {
      id: "m05-ntl-shuffle",
      prompt: "Trained GPT-2 scores 3.05 on a page of Pride and Prejudice and 7.41 on the same tokens shuffled; word counts alone score 6.31. Why is shuffled GPT-2 worse than word counts?",
      options: [
        "Shuffling changes which tokens appear",
        "GPT-2 confidently predicts grammatical continuations, and with no grammar left those confident bets are heavily punished",
        "The word-count model saw the page during training",
        "Shuffling makes the text longer",
      ],
      correctIndex: 1,
      explanation: "The tokens and their counts are unchanged, which is why word counts still score 6.31. GPT-2 puts high probability on what usually follows, and −ln p punishes confident mistakes hard.",
    },
    {
      id: "m05-ntl-tokenizer",
      prompt: "Model A (32,000-token vocabulary) has perplexity 12 on a text; model B (128,000-token vocabulary) has perplexity 18 on the same text. Which is better?",
      options: [
        "A, because lower perplexity is always better",
        "B, because a bigger vocabulary is better",
        "You can't tell from per-token perplexity: convert both to bits per character first",
        "They're equal",
      ],
      correctIndex: 2,
      explanation: "B's tokens are longer, so each carries more information and per-token perplexity rises for the same quality. Total nats ÷ characters (or bytes) puts both on the same scale.",
    },
  ],
  oneSentence:
    "Pre-training shifts real text by one token so every position becomes an (input, target) example, scores each with cross-entropy −ln p(target) and averages them; a fresh model starts near ln V, word counts and shuffled text give baselines to beat, and perplexity only compares models after converting to bits per character.",
  deeper: [
    {
      label: "Radford et al. 2018, Improving Language Understanding by Generative Pre-Training (GPT-1)",
      url: "https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf",
      adds: "The paper that made next-token pre-training followed by fine-tuning the standard recipe.",
    },
    {
      label: "PyTorch, torch.nn.functional.cross_entropy",
      url: "https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html",
      adds: "The exact loss real training code calls, including ignore_index = −100 for padding.",
    },
    {
      label: "Hugging Face, Perplexity of fixed-length models",
      url: "https://huggingface.co/docs/transformers/perplexity",
      adds: "How labels are shifted inside the model, and evaluating texts longer than the window.",
    },
  ],
};
