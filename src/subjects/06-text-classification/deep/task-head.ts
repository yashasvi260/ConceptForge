import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const taskHead: DeepLesson = {
  why: [
    "A pretrained encoder such as BERT or MiniLM (Module 02) turns a message into a vector that captures much of its meaning. But a vector isn't an answer. The router needs one of ten labels. The piece in between, a small layer that turns the vector into one score per label, is the **classification head**.",
    "There are two ways to get one. You can download a **task-specific model**: an encoder that someone already fine-tuned, head included, for the task you have. Or you can take a general-purpose **embedding model**, leave its weights **frozen**, and train only the head on your own labels. The first is ready in a minute if a model for your task exists. The second works for any labels you invent.",
    "Both are tiny compared with the encoder. Our head has 3,850 weights on top of MiniLM's 22.7 million. That's the main lesson of this step: almost all the work was done in pre-training, and the part you add is so small that it trains on a laptop from a few hundred examples.",
  ],
  worked: [
    { kind: "text", text: "One real test query through the MiniLM head. The customer asks where a card is that hasn't come, but the wording could also mean it's lost. The head splits its probability between the two and gets it wrong:" },
    {
      kind: "table",
      caption: "The head's four highest probabilities for \"How do I locate my card?\"",
      columns: ["label", "probability", ""],
      rows: [
        ["lost_card", 0.5205, ""],
        ["arrival", 0.4322, "true label"],
        ["compromised", 0.0271, ""],
        ["not_working", 0.0075, ""],
      ],
      source: "worked/task-head.py",
    },
    { kind: "text", text: "And four real ways to get a head, all scored on the same 400 test queries (latency: median on 4 CPU threads, one query at a time):" },
    {
      kind: "table",
      caption: "Four ways to get a head",
      columns: ["model", "encoder weights", "head weights", "test accuracy", "ms per query"],
      rows: [
        ["MiniLM + head", 22713216, 3850, 0.8775, 4.22],
        ["mpnet + head", 109486464, 7690, 0.9025, 18.95],
        ["BERT-Banking77 (best of our 10)", 109541453, 59213, 0.9325, 17.43],
        ["BERT-Banking77 (best of its 77)", 109541453, 59213, 0.905, 17.43],
      ],
      source: "worked/task-head.py",
    },
    { kind: "math", text: "head weights = features × labels + labels:   384 × 10 + 10 = 3,850     768 × 77 + 77 = 59,213" },
  ],
  concept: [
    {
      heading: "What a head computes",
      paragraphs: [
        "A linear head holds one row of weights per label. Each row is multiplied with the vector, number by number, and summed, and a bias is added. The result is one score, a **logit**, per label. Softmax turns the ten logits into probabilities that add up to 1. It's the same last step as a language model's output layer in Module 04, with ten labels in place of 50,257 tokens.",
        "Geometrically, each row is a direction in the 384-number space and the logit measures how far the message points along it. The head can only draw flat boundaries between labels. If two labels overlap in the encoder's space, no head can separate them. That's why the choice of encoder matters more than the choice of classifier on top.",
        "Subtract the largest logit before exponentiating. It leaves the probabilities unchanged, and without it a logit near 1,000 overflows.",
        "One consequence is easy to forget: softmax always adds up to 1, so a head always answers. Our listing asks the banking model \"What is your favourite colour?\" and it says `visa_or_mastercard` with probability 0.713. Messages outside the label set need a \"none of these\" label or a confidence threshold (step 6).",
      ],
      formula: {
        expr: "p(label | x) = softmax(x·W + b)",
        symbols: [
          { sym: "x", meaning: "the message's vector, d numbers (384 for MiniLM)" },
          { sym: "W", meaning: "the head's weights, d × labels" },
          { sym: "b", meaning: "one bias per label" },
        ],
        example: "Logits 2, 1 and 0 give probabilities 0.665, 0.245 and 0.090.",
      },
      mistake: "Treating the highest probability as proof that the message belongs to one of your labels. A closed-set classifier has no way to say \"none of these\" unless you build one.",
      lab: { view: "head-query", label: "One query", task: "Step through a few ✗ queries. How often is the true label (green) the second choice? Would you have labelled them the same way as the dataset?" },
    },
    {
      heading: "From tokens to one vector",
      paragraphs: [
        "An encoder produces one vector per token, and the head needs one per message. BERT-style classifiers use the vector at the special **[CLS]** token, which fine-tuning trains to summarise the text. Sentence-embedding models such as MiniLM usually take the mean of all token vectors (**mean pooling**) and scale it to length 1, and they were trained so that those vectors compare well by cosine similarity.",
        "Use the pooling the model was trained with. The [CLS] vector of a BERT that was never fine-tuned is a poor summary: the BANKING77 paper tried a frozen BERT with a trained head and got 67.55% with ten examples per intent, against 83.42% when BERT itself was fine-tuned. A frozen encoder works when it was trained to make sentence vectors.",
        "The size of the head depends only on the vector and the labels. Doubling the labels doubles the head and leaves the encoder alone. That's why an extra label is cheap in compute. It isn't cheap in labelled examples.",
      ],
      lab: { view: "head-size", label: "Head size", task: "Set 768 numbers and 77 labels to reproduce BERT-Banking77's head. What share of MiniLM's weights would that be?" },
    },
    {
      heading: "Ready-made: a task-specific model",
      paragraphs: [
        "`philschmid/BERT-Banking77` is a BERT that its author fine-tuned on BANKING77 and published. Its model card reports 92.76% on the full test split of 77 intents. On our ten labels it's the most accurate method in this module: 373 of 400, or 93.25%, if we let it choose among our ten only. Choosing among all 77, it gets 362. Eleven of its mistakes were intents that our task doesn't have.",
        "That comparison isn't quite even, and you should say so whenever you quote it. The model's card names BANKING77 as its training data, so we assume it saw all 10,003 training queries. Our own heads see 400. Our validation queries are part of that training data, so we score this model on the test split only.",
        "Task-specific models exist for sentiment, toxicity, language and topic, and for few business taxonomies. When you choose one, check the data it was trained on, the language, the label definitions, the license and the date. A sentiment model trained on tweets reads customer complaints differently.",
      ],
      mistake: "Scoring someone else's fine-tuned model on data it may have been trained on. Read the model card for the training split before believing a high number.",
      lab: { view: "ready-made", label: "Task-specific", task: "Switch between all 77 intents and only our 10. Why can restricting the labels only help here? When would it hurt?" },
    },
    {
      heading: "Embeddings plus a head, and which encoder",
      paragraphs: [
        "The other route: encode every message once with a frozen embedding model, then train a small classifier on the vectors. Encoding is the slow part and it's done once, so you can try many classifiers in seconds. With MiniLM and 400 labels we get 87.75%. With the larger mpnet, 90.25%, at 19 ms per query in place of 4.",
        "The simplest classifier needs no training loop at all: average each label's vectors into a **centroid** and answer with the nearest. On MiniLM vectors that reaches 86.25% in the exercise below, 1.5 points behind logistic regression. If averages alone work, the encoder has already separated your labels.",
        "Which encoder? Start small, measure on your own validation data, and move up only if the gain is worth the latency. Leaderboards such as MTEB rank encoders over many tasks, and the ranking on yours may differ. And don't assume that 2.5 points is a real gap: step 7 tests whether mpnet really beats MiniLM on 400 queries.",
        "With plenty of labels the frozen route keeps up with fine-tuning. Our listing in step 3 trains a MiniLM head on all 77 intents and 9,002 queries and reaches 93.02%, level with the fine-tuned BERT's published 92.76%.",
      ],
      lab: { view: "encoder-choice", label: "Choosing an encoder", task: "Set the latency budget to 5 ms, 18 ms and 30 ms. Which model wins each time? Then open the live view and train a head on 40 small tickets." },
    },
  ],
  guided: "Predict how accurate a classifier can be that only averages each label's training vectors and picks the nearest average. Then build it in **Build it** and compare it with the trained head.",
  build: {
    id: "m06-task-head",
    title: "Decode real vectors, run a head, and classify by nearest centroid",
    packages: ["numpy"],
    data: "m06",
    parts: [
      part("task-head", "p1", "Decode the 1,000 real MiniLM vectors, stored as 8-bit integers, and split them.", ["`raw.reshape(-1, v[\"dim\"]).astype(float) * v[\"scale\"]`.", "Rows 0–399 are train, 400–599 validation, 600–999 test."]),
      part("task-head", "p2", "Write softmax and the head, and count its weights.", ["Subtract each row's maximum (keepdims=True) before np.exp.", "features × classes weights, plus one bias per class."]),
      part("task-head", "p3", "Classify by nearest class centroid.", ["Average the rows where y == k, then divide by the length of the average.", "With unit vectors, cosine similarity is just `X @ C.T`."]),
    ],
  },
  local: [localListing("ready-made", "A task-specific model from the Hugging Face Hub", ["torch", "transformers"])],
  checks: [
    { id: "m06-th-params", prompt: "You add a head with 25 labels to an encoder with 1,024-number vectors. How many weights do you train?", options: ["1,024", "25,600", "25,625", "All of the encoder's weights"], correctIndex: 2, explanation: "1,024 × 25 + 25 = 25,625. The encoder stays frozen." },
    { id: "m06-th-closed", prompt: "Customers start writing about insurance, a topic none of your ten labels covers. What does the head do?", options: ["Returns an error", "Returns low probability for every label", "Picks one of the ten labels, possibly with high probability", "Creates an eleventh label"], correctIndex: 2, explanation: "Softmax probabilities always add up to 1. The banking BERT answered a question about favourite colours with visa_or_mastercard at 0.713." },
    { id: "m06-th-leak", prompt: "A downloaded model scores 99% on your validation set, which you sampled from a public dataset's training split. The likeliest explanation?", options: ["It generalises extremely well", "It was trained on those very examples", "Your labels are wrong", "Validation sets are always easier"], correctIndex: 1, explanation: "Public models are often trained on public training splits. Score them only on data they can't have seen." },
  ],
  oneSentence: "A classification head is a small linear layer plus softmax on top of an encoder's vector, either downloaded ready-made with a task-specific model or trained by you on frozen sentence embeddings, and it always answers with one of its labels.",
  deeper: [
    { label: "Reimers & Gurevych 2019, Sentence-BERT", url: "https://arxiv.org/abs/1908.10084", adds: "Why plain BERT vectors are poor sentence embeddings, and how to train good ones." },
    { label: "Devlin et al. 2019, BERT", url: "https://arxiv.org/abs/1810.04805", adds: "The [CLS] token and fine-tuning a head with the encoder." },
    { label: "BERT-Banking77 model card", url: "https://huggingface.co/philschmid/BERT-Banking77", adds: "The published numbers of the model used here." },
  ],
};
