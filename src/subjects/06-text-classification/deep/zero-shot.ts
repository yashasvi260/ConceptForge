import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const zeroShot: DeepLesson = {
  why: [
    "A head needs labelled messages, and on the first day of a project there are none. Someone has a list of categories and a pile of unlabelled text, and asks whether the idea could work at all. Labelling a few hundred messages just to find that out is expensive.",
    "**Zero-shot classification** answers without training. You describe each label in words, and a pretrained model compares the message with the descriptions. Two very different models can do the comparing: an embedding model, which puts message and description in the same space and measures the angle between them, and an **NLI** model, which reads the pair together and judges whether one follows from the other.",
    "The catch is that the descriptions are now your only lever, and they're a strong one. On our 400 test queries, changing the label texts from names to one-sentence descriptions moves the same MiniLM from 69.5% to 76%. The labels' wording is effectively the model, so it has to be chosen with the same care as any other setting: on validation data.",
  ],
  worked: [
    { kind: "text", text: "Three wordings of the same ten labels. The text shown is the one for `arrival`. The first two accuracy columns are MiniLM's, the last one is the larger mpnet:" },
    {
      kind: "table",
      caption: "Three wordings of the same ten labels",
      columns: ["wording", "example text", "MiniLM val", "MiniLM test", "mpnet test"],
      rows: [
        ["names", "card arrival", 0.665, 0.695, 0.6825],
        ["template", "A bank customer's message about: card arrival", 0.66, 0.685, 0.6975],
        ["descriptions", "A card the customer ordered has not arrived yet.", 0.75, 0.76, 0.7675],
      ],
      source: "worked/zero-shot.py",
    },
    { kind: "text", text: "And how zero-shot compares with methods that are allowed to use the 400 labelled queries, all on the same MiniLM vectors except the NLI rows:" },
    {
      kind: "table",
      caption: "Zero-shot against methods that use labels",
      columns: ["method", "validation", "test"],
      rows: [
        ["NLI, label names as hypotheses", 0.395, 0.38],
        ["NLI, descriptions as hypotheses", 0.46, 0.425],
        ["MiniLM, descriptions", 0.75, 0.76],
        ["MiniLM, class centroids (400 labels)", 0.815, 0.865],
        ["MiniLM + trained head (400 labels)", 0.915, 0.8775],
      ],
      source: "worked/zero-shot.py",
    },
  ],
  concept: [
    {
      heading: "Labels as vectors",
      paragraphs: [
        "Encode the message. Encode each label description with the same model. Answer with the label whose vector has the highest **cosine similarity** to the message. That's the whole method, and it's the same search as Module 02's, with ten labels as the documents.",
        "The label vectors are computed once and kept. A new message costs one encoder pass and ten dot products, so adding a label costs nothing at inference time and no retraining. You write one more sentence.",
        "It can work because the encoder was trained to give similar sentences similar vectors. It's limited by the same thing. A message such as \"why is it taking so long\" resembles no description much, and similarity in general is not the question you asked. The encoder might place two messages close because they're both polite questions.",
        "The cosine values themselves are small and bunched together, and their scale differs between models. Only their order matters here. Turning them into percentages with a softmax needs a temperature that you'd have to fit (step 6), so don't read a cosine of 0.45 as \"45% sure\".",
      ],
      formula: {
        expr: "label(x) = argmaxₖ cos(x, ℓₖ) = argmaxₖ x·ℓₖ / (‖x‖·‖ℓₖ‖)",
        symbols: [
          { sym: "x", meaning: "the message's vector" },
          { sym: "ℓₖ", meaning: "the vector of label k's description" },
        ],
        example: "x = (1, 0.1): cosine with (1, 0) is 0.995, and with (10, 10) only 0.774, although the second dot product is larger.",
      },
      mistake: "Using the raw dot product with vectors that aren't scaled to length 1. A label with a long vector then wins for being long.",
      lab: { view: "zeroshot", label: "Edit the labels (live)", task: "Change one description to something vague, such as \"a problem\". Which other label collects its messages? This live view uses 60 short tickets written for this course." },
    },
    {
      heading: "Wording is the model",
      paragraphs: [
        "With bare names, MiniLM gets 69.5%. A template around the name, \"A bank customer's message about: card arrival\", doesn't help: 68.5%, four queries fewer. One-sentence descriptions reach 76%. The larger mpnet shows the same pattern and almost the same numbers, so here the wording is worth more than an encoder with nearly five times as many weights.",
        "Why do descriptions help? They name what separates one label from its neighbour. \"A card the customer ordered has not arrived yet\" and \"How long card delivery takes\" differ in ways that `card_arrival` and `card_delivery_estimate` barely do.",
        "The wording is chosen on the validation split, where descriptions lead with 75% against 66.5%. We wrote them once, before seeing any result, and didn't tune them. If you try fifty wordings against the test split you'll find one that fits its quirks. That's overfitting, with words in place of weights.",
        "Even the good wording has a weak spot: zero-shot finds only 45% of the `unknown_payment` queries. Look at the recall column before you deploy a description.",
      ],
      mistake: "Believing that zero-shot means no data. You need no labelled data to run it, but you do need some to choose the wording and to know whether it works.",
      lab: { view: "wording", label: "Wording", task: "Compare the recall column under names and under descriptions. Which labels gain most? Does any label get worse?" },
    },
    {
      heading: "NLI: ask whether the message entails the label",
      paragraphs: [
        "**Natural language inference** models are trained to say whether a hypothesis follows from a premise: entailment, contradiction or neutral. Yin et al. (2019) proposed using them as classifiers. The message is the premise, and each label becomes a hypothesis such as \"This message is about a lost or stolen card.\" The label with the highest entailment score wins.",
        "Because the model reads message and label together, it can in principle judge things that a fixed vector can't, such as negation. The price is one forward pass per label per message. Ten labels take 102 ms on our CPU, against about 4 ms for one embedding, and 77 labels would take nearly eight times as long.",
        "On this task the small NLI model we tried is poor: 38% with names and 42.5% with descriptions. Our listing shows it getting an easy case right by a wide margin. Fine-grained intents that differ in one detail are another matter. One small model on one dataset doesn't settle the question for larger ones. It does show why you measure before you choose.",
      ],
      lab: { view: "nli-cost", label: "NLI cost", task: "Move the number of labels from 2 to 77. When does NLI take more than half a second per message?" },
    },
    {
      heading: "From zero-shot to a few labels",
      paragraphs: [
        "Zero-shot is where a project starts. As soon as people correct its answers you have labels, and the question becomes when to switch. With four labelled queries per class the trained head averages 75.4%, just behind the 76% of zero-shot. With eight it's 81.7%. Eighty labels, an hour or two of someone's work, beat the descriptions.",
        "There's a step in between. The class **centroid**, the average of a label's example vectors, plays the same role as the description vector. With all 400 labels, centroids alone reach 86.5%. With very few, you can blend the two: start from the description and move towards the centroid as examples arrive. It's the idea behind prototype-based few-shot methods, and you'll write it in the exercise.",
        "The order of attack is then clear. Write descriptions, measure on a small validation set, let people correct the outputs, blend, and train a head when you have eight or more per label. Throughout, use the same validation set to decide.",
      ],
      lab: { view: "labels-vs-descriptions", label: "Labels or descriptions?", task: "Find the smallest label budget where the head's worst draw still beats zero-shot. How many labels is that in total?" },
    },
  ],
  guided: "Predict which helps MiniLM zero-shot more: a template around the label name, or a one-sentence description. Then check in **Wording**, and see whether an encoder nearly five times larger closes the gap.",
  build: {
    id: "m06-zero-shot",
    title: "Zero-shot with label vectors, wording selection and prototypes",
    packages: ["numpy"],
    data: "m06",
    parts: [
      part("zero-shot", "p1", "Classify by cosine similarity to the label vectors.", ["Divide rows of both matrices by their lengths (keepdims=True).", "Then the cosines are `Xn @ Ln.T`; take argmax over the labels."]),
      part("zero-shot", "p2", "Choose the label wording on the validation split.", ["Compute one accuracy per wording.", "`max(acc, key=acc.get)` returns the name."]),
      part("zero-shot", "p3", "Blend label vectors with class centroids, and count NLI's forward passes.", ["Weights k and n, divided by k + n.", "Scale each row of the result to length 1."]),
    ],
  },
  local: [localListing("nli-zero-shot", "Zero-shot with an NLI cross-encoder", ["sentence-transformers"])],
  checks: [
    { id: "m06-zs-add", prompt: "You must support an eleventh label tomorrow and have no examples of it. Which method can do it without training?", options: ["The trained head", "The TF-IDF head", "Zero-shot: write one description and embed it", "The class centroids"], correctIndex: 2, explanation: "Label vectors come from text. Heads and centroids need labelled examples of the new class." },
    { id: "m06-zs-nli", prompt: "You have 50 labels and 10,000 messages. How many forward passes do NLI and embeddings need?", options: ["10,000 each", "500,000 for NLI; 10,050 for embeddings (50 of them once, for the labels)", "50 and 10,000", "The same number"], correctIndex: 1, explanation: "NLI reads every (message, label) pair. Embeddings encode each message once and the labels once." },
    { id: "m06-zs-tune", prompt: "You try 60 label wordings and keep the one with the best test accuracy, 81%. What do you know?", options: ["The true accuracy is 81%", "81% is optimistic: you selected on the test split", "Wording 60 is overfit but the others are not", "Nothing can be chosen without training"], correctIndex: 1, explanation: "The maximum of 60 noisy measurements is biased upwards. Choose on validation and score the winner once on test." },
  ],
  oneSentence: "Zero-shot classification compares a message with descriptions of the labels, by cosine similarity of embeddings in one pass or by NLI entailment in one pass per label, and its accuracy depends so strongly on the wording that the wording must be chosen on validation data.",
  deeper: [
    { label: "Yin, Hay & Roth 2019, Benchmarking Zero-shot Text Classification", url: "https://arxiv.org/abs/1909.00161", adds: "The entailment formulation, and how it generalises across kinds of labels." },
    { label: "Reimers & Gurevych 2019, Sentence-BERT", url: "https://arxiv.org/abs/1908.10084", adds: "Bi-encoders against cross-encoders, the cost difference in this step." },
  ],
};
