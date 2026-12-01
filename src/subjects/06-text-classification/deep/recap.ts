import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const recap: DeepLesson = {
  why: [
    "You've built every piece: metrics with intervals, a head you trained yourself, zero-shot with chosen wording, a prompted language model, calibration, a paired test. This mini-project puts them into one procedure, the one you'd follow at work: baseline first, candidates with everything chosen on validation, errors read before any conclusion, one test score, and a policy for the cases the model shouldn't decide.",
    "The task is a message router for a bank, ten labels, 400 training messages, 200 to choose on and 400 to test. You'll train the head, write the report with error bars, and set the rule for what to answer automatically and what to send to a person. The output is the kind of document a manager can act on: this accuracy, with this interval, at this workload.",
    "Two lessons are easy to lose in the numbers. The first is that the labels themselves are noisy. Look at what all methods get wrong and you'll find queries that could fit two labels, and some that look mislabelled. The second is that a target is a wish until it's tested. A threshold that promises 97% on 200 validation messages can give 95.8% on the test set, and you have to report that.",
  ],
  worked: [
    { kind: "text", text: "Every method, one table. *Labels used* is the number of labelled queries the method learned from, so compare the rows with that in mind. gemma4's milliseconds are on a GPU, the others' on 4 CPU threads:" },
    {
      kind: "table",
      caption: "Module 06 on one page (400 test queries)",
      columns: ["method", "labels used", "accuracy", "macro F1", "ms per query"],
      rows: [
        ["always the most common label", 0, 0.1, "-", "-"],
        ["zero-shot, MiniLM descriptions", 0, 0.76, 0.753, "-"],
        ["TF-IDF + head", 400, 0.8075, 0.807, 0.22],
        ["MiniLM + head", 400, 0.8775, 0.877, 4.22],
        ["gemma4:12b prompt (GPU)", 0, 0.885, 0.883, 128.5],
        ["mpnet + head", 400, 0.9025, 0.902, 18.95],
        ["BERT-Banking77", 10003, 0.9325, 0.932, 17.43],
      ],
      source: "worked/recap.py",
    },
    { kind: "text", text: "A human-review policy for the MiniLM head. A target accuracy on validation chooses a threshold. Above it the head answers, below it a person does. The last columns are the test set, scored once:" },
    {
      kind: "table",
      caption: "A threshold chosen on validation, then tested once",
      columns: ["target", "threshold", "val: answered", "test: answered", "test: accuracy", "to a person"],
      rows: [
        [0.93, 0.513, 0.97, 0.948, 0.8971, 21],
        [0.95, 0.708, 0.855, 0.858, 0.9329, 57],
        [0.97, 0.888, 0.75, 0.708, 0.9576, 117],
        [0.98, 0.966, 0.515, 0.492, 0.9848, 203],
      ],
      source: "worked/recap.py",
    },
  ],
  concept: [
    {
      heading: "Read the table, then write the sentence",
      paragraphs: [
        "The table ranks methods, but what it supports is narrower. BERT-Banking77 is ahead of the MiniLM head and that gap is real (p = 0.0016), and it was presumably trained on all 10,003 queries (its card names the dataset), twenty-five times as many as the head's 400. MiniLM and gemma4 tie, at a thirtyfold difference in latency. TF-IDF is seven points behind MiniLM, also a real gap, at a twentieth of the time.",
        "A good conclusion for your manager is one paragraph: which method, what accuracy with what interval, what it costs, and what you don't know. For example: the MiniLM head routes 87.75% of messages correctly (95% interval 84.2 to 90.6), in 4 ms each on a CPU, after 400 labelled examples. It's better than the word-count baseline and indistinguishable from prompting a 12B model. We don't know how it does on messages from next year, or with labels outside the ten.",
        "If you need more accuracy, the two levers are more labels, with the curve from step 3 telling you what to expect, and a stronger or fine-tuned encoder (Module 13). The best method in the module is a fine-tuned BERT, and 93.25% is a fair target with enough data. The frozen-MiniLM head also reaches 93.0% on all 77 intents when it has 9,000 examples: labels are the stronger lever here.",
      ],
      mistake: "Comparing rows with different amounts of training data as if they were the same method at different quality. Ask what each one was trained on before ranking them.",
      lab: { view: "leaderboard", label: "Leaderboard", task: "Sort by latency and by accuracy. Which methods' intervals overlap the top one's, and which are clearly separate?" },
    },
    {
      heading: "Read the errors, not just the score",
      paragraphs: [
        "Before tuning anything, read the queries that go wrong. The lab lists those that most of the six methods get wrong. Several share a pattern: \"I am waiting for my card to arrive\" is labelled `delivery_time` in the dataset while gemma4 and BERT say `arrival`, and \"When will I get my card?\" is labelled `arrival` while they say `delivery_time`. Nobody could tell those apart with certainty.",
        "This is **label noise**, and the paper you met in step 3 estimates it: up to 14% of the 10,003 training queries may be mislabelled. The consequence is a ceiling. If one query in ten of your test set has the wrong label, no model can score 100%, and a change of two points may say more about the labels than about the model. Ying & Thomas found that removing suspected errors raised F1 by 4.5%.",
        "What to do: clean the test set first, because it's small and it's your measuring stick. Have two people label the ambiguous queries independently and look at how often they agree: that agreement is a realistic ceiling. Merge the label pairs that people can't separate. And keep the disagreement visible in the report rather than averaging it away.",
      ],
      lab: { view: "errors", label: "Errors", task: "Set the slider to 6 and read each query. How many would you relabel? How many fit two labels?" },
    },
    {
      heading: "A policy for the uncertain ones",
      paragraphs: [
        "A classifier in production needs a rule for what happens when it isn't sure. The rule we use is: choose the lowest threshold where the answered validation messages reach the target accuracy. Lower thresholds answer more messages, so the lowest one that meets the target gives the most automation. Then measure on the test set once.",
        "At a target of 97% on validation, the threshold is 0.888 and 75% of validation messages would be answered automatically. On the test set the same threshold answers 70.8% and is right on 95.8% of them, below the 97% that was promised. The gap isn't a bug. With 200 validation queries the threshold is uncertain, and the test messages are different ones. 117 of 400 go to a person.",
        "Lower the target and the trade changes: at 95% the test set has 93.3% right, 57 to a person. At 98%, 98.5% right and 203 to a person. The lab shows the curve. When the result has to meet a guarantee, set the target above what you need, or use more validation data. Conformal methods offer thresholds with statistical guarantees, and they're worth reading once you have the basics.",
        "Finally, watch it after launch. Track the share answered automatically, sample answered messages for a person to check, and refit the threshold on recent data. A change in the share is often the first sign that messages have changed.",
      ],
      mistake: "Setting a target of 97% on validation and telling people to expect 97%. Report the test accuracy at the chosen threshold, which here is 95.8%.",
      lab: { view: "policy", label: "Review policy", task: "Raise the target from 92% to 99%. How many of 400 queries go to a person each time, and how often is the test accuracy below the target?" },
    },
    {
      heading: "Choosing a method",
      paragraphs: [
        "With everything above, a short rule covers most cases. If you have no labels and need an answer today, write descriptions and use zero-shot embeddings, or a prompt if you can afford the latency and the labels are subtle. As soon as you have about a hundred labelled examples, train a head on frozen embeddings and compare it with TF-IDF. If the labels are stable and you have thousands of examples, consider a fine-tuned encoder (Module 13). If the labels change every week or the task needs judgement, prompt a strong model and keep a test set for it.",
        "Whatever you choose, the procedure is the same and it's short enough to remember: baseline, validation for every choice, errors read by a person, the test set once, a policy for the uncertain ones, and a report that states the interval. The next module drops the labels altogether: clustering and topic modeling (Module 07) look for structure when there are no categories yet.",
      ],
      lab: { view: "choose", label: "Where to start", task: "Set the three toggles to your own situation and read the recommendation. Then change one at a time and see which changes the answer." },
    },
  ],
  guided: "Set your own target in **Review policy** and predict how many messages will go to a person before you move the slider. Then compare the result with what the validation set promised.",
  build: {
    id: "m06-recap",
    title: "Train, report and set a review policy",
    packages: ["numpy"],
    data: "m06",
    parts: [
      part("recap", "p1", "Train the head: softmax regression with L2 on the 400 training vectors.", ["One step: d = proba(X, W, b) − onehot(y); gradient X.T @ d / n + l2 * W.", "`proba` is softmax(X @ W + b), with the maximum subtracted from each row."]),
      part("recap", "p2", "Write the report: accuracy with its Wilson interval, macro F1 and the weakest class.", ["F1 of class k is 2·TP / (2·TP + FP + FN); count the wrong ones with XOR.", "A class with no true positives gets 0."]),
      part("recap", "p3", "Choose the review threshold on validation, then score it once on the test set.", ["Try each distinct confidence and keep the lowest that reaches the target; return 1.01 if none.", "`k = P.max(axis=1) >= t` gives the answered ones; the rest go to a person."]),
    ],
  },
  local: [],
  checks: [
    { id: "m06-re-labels", prompt: "Up to 14% of the training labels may be wrong. Which conclusion is justified?", options: ["No classifier is worth building", "A few percent of accuracy differences may reflect the labels, so clean the test set before trusting small gaps", "Label noise only affects training", "Accuracy is above 86% by definition"], correctIndex: 1, explanation: "Noise in the test labels caps every method and blurs small differences. The test set is the cheapest place to fix it." },
    { id: "m06-re-policy", prompt: "Validation promised 97% above threshold 0.888, and the test set measured 95.8%. What do you report?", options: ["97%, it was the target", "95.8% at that threshold, with the interval", "The average", "Nothing: the policy failed"], correctIndex: 1, explanation: "The test accuracy is the estimate for new data. The target was a rule for choosing the threshold." },
    { id: "m06-re-which", prompt: "You have 300 labelled messages, want answers in milliseconds and the labels are stable. Where do you start?", options: ["Prompt a 12B model for every message", "A head on frozen embeddings, checked against a TF-IDF baseline", "Fine-tune a large model from scratch", "Zero-shot with one-word labels"], correctIndex: 1, explanation: "A few hundred labels are enough for a head on frozen embeddings (87.75% at 4 ms here), and TF-IDF tells you whether it's earning its complexity." },
  ],
  oneSentence: "Classify with a procedure, not a model: run the baseline, choose everything on validation, read the errors (the labels may be wrong), score the test set once with its interval, and send what the model isn't sure about to a person.",
  deeper: [
    { label: "Ying & Thomas 2022, Label Errors in BANKING77", url: "https://aclanthology.org/2022.insights-1.19/", adds: "How noisy the labels in this very dataset are." },
    { label: "Angelopoulos & Bates 2021, A Gentle Introduction to Conformal Prediction", url: "https://arxiv.org/abs/2107.07511", adds: "Thresholds and prediction sets with statistical guarantees." },
  ],
};
