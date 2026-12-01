import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const metrics: DeepLesson = {
  why: [
    "Part I built a language model from the inside. Part II puts pretrained models to work, and the first job is the most common one: **text classification**, text in and one label out. A bank receives thousands of messages a day, and each has to reach the right desk. You'll solve that task four different ways in this module, and to say which way is better you first need to measure.",
    "That's harder than it looks. A classifier that never raises a fraud alert is right on every message that isn't fraud, so on real traffic its accuracy can be 99% while it's useless. Two classifiers with the same accuracy can make completely different mistakes. And a perfect score on 20 messages is weaker evidence than it feels.",
    "All numbers here come from one real dataset. **BANKING77** has 13,083 real customer queries labelled with 77 intents. We use ten of them, picked as confusable pairs before any model was run: 400 queries to train on, 200 for validation and the official 400 for testing. One training query was dropped because the same text is in the test split: a small example of **leakage**.",
  ],
  worked: [
    { kind: "text", text: "Here is the classifier you'll build in steps 2 and 3, scored label by label. TP counts queries of this label it found, FP the ones it wrongly called by this label, FN the ones it missed:" },
    {
      kind: "table",
      caption: "MiniLM + head on 400 test queries",
      columns: ["label", "TP", "FP", "FN", "precision", "recall", "F1"],
      rows: [
        ["arrival", 32, 5, 8, 0.865, 0.8, 0.831],
        ["delivery_time", 36, 4, 4, 0.9, 0.9, 0.9],
        ["lost_card", 38, 5, 2, 0.884, 0.95, 0.916],
        ["compromised", 34, 10, 6, 0.773, 0.85, 0.81],
        ["unknown_payment", 32, 4, 8, 0.889, 0.8, 0.842],
        ["declined", 38, 0, 2, 1.0, 0.95, 0.974],
        ["not_working", 40, 5, 0, 0.889, 1.0, 0.941],
        ["pending_payment", 34, 1, 6, 0.971, 0.85, 0.907],
        ["not_received", 35, 8, 5, 0.814, 0.875, 0.843],
        ["pending_transfer", 32, 7, 8, 0.821, 0.8, 0.81],
      ],
      source: "worked/metrics.py",
    },
    { kind: "math", text: "compromised: precision = 34 / (34 + 10) = 0.773    recall = 34 / (34 + 6) = 0.850    F1 = 2·34 / (2·34 + 10 + 6) = 0.810" },
    { kind: "text", text: "Overall it gets 351 of 400 right. How much should you trust that number? The 95% interval depends on how many queries you tested:" },
    {
      kind: "table",
      caption: "The same accuracy on fewer queries, and a perfect score",
      columns: ["right", "tested", "accuracy", "95% low", "95% high"],
      rows: [
        [351, 400, 0.8775, 0.842, 0.906],
        [35, 40, 0.875, 0.739, 0.945],
        [20, 20, 1.0, 0.839, 1.0],
      ],
      source: "worked/metrics.py",
    },
  ],
  concept: [
    {
      heading: "The confusion matrix, and the baseline to beat",
      paragraphs: [
        "**Accuracy** is the share of predictions that are right. Before quoting one, ask what you'd get for free. Our test split is balanced, 40 queries for each of ten labels, so always answering the same label scores 10%, and anything below that is broken. Real traffic is rarely balanced. If 1% of messages are about fraud, \"never fraud\" is 99% accurate. The number to beat is the **majority baseline** of your own data.",
        "The **confusion matrix** keeps what accuracy throws away. Row i, column j counts the queries whose true label is i and whose prediction is j. The diagonal is right, everything else is a mistake with a name. For the MiniLM head the biggest one is `unknown_payment` predicted as `compromised`, eight times: a customer who sees a payment they didn't make describes both. Such a pair tells you what to fix: a clearer label definition, more examples of the boundary, or perhaps one label instead of two.",
        "The matrix also keeps the task honest for methods that can fail to answer. A language model may reply with something that isn't a label. Those answers belong in the count as mistakes. Dropping them would raise the score of the method that fails most often.",
      ],
      mistake: "Reporting accuracy without its baseline. \"92% accurate\" is excellent with ten balanced labels and worse than useless when 95% of the messages share one label.",
      lab: { view: "confusion", label: "Confusion matrix", task: "Find the largest red cell for MiniLM + head. Then switch to gemma4: which pairs do both confuse, and which confusion is only one method's?" },
    },
    {
      heading: "Precision, recall and F1",
      paragraphs: [
        "For one label there are two different questions. **Precision** asks: of the messages I sent to this desk, how many belonged there? **Recall** asks: of the messages that belonged there, how many did I send? Precision divides by the column of the confusion matrix, recall by the row. You can always raise one by sacrificing the other. Send everything to the fraud desk and recall is 100%.",
        "Which one matters depends on the cost of each mistake. A missed stolen card costs money while the message sits in the wrong queue, so that desk wants recall. An automatic refund wants precision. **F1** combines the two as their harmonic mean, which stays close to the smaller one: precision 1.0 and recall 0.1 give F1 0.18, not 0.55.",
        "With several labels you need one summary. The **macro average** is the plain mean of the per-label scores, so every label counts the same however rare it is. The **weighted average** weighs each label by its number of true examples, so common labels dominate. On our balanced test split they're equal. On imbalanced data they separate, and macro is the one that notices a rare label failing.",
      ],
      formula: {
        expr: "precision = TP / (TP + FP)    recall = TP / (TP + FN)    F1 = 2·TP / (2·TP + FP + FN)",
        symbols: [
          { sym: "TP", meaning: "true positives: predicted this label, and it was" },
          { sym: "FP", meaning: "false positives: predicted this label, but it was another" },
          { sym: "FN", meaning: "false negatives: was this label, predicted as another" },
        ],
        example: "declined: TP 38, FP 0, FN 2, so precision 1.000, recall 38/40 = 0.950 and F1 = 76/78 = 0.974.",
      },
      mistake: "Using the weighted average because you want every class treated equally. It does the opposite: a class with 900 examples counts 90 times as much as one with 10. Use macro for equal treatment.",
      lab: { view: "prf", label: "Precision and recall", task: "Pick compromised. Is its problem precision or recall? Then find a label with perfect precision and one with perfect recall." },
    },
    {
      heading: "Precision depends on how common the label is",
      paragraphs: [
        "Recall is measured inside one label, so it doesn't change when that label becomes rarer. Precision does, because false positives come from everything else. Our test split has 10% of each label. Real traffic might have 1%, and then the same classifier with the same two error rates raises far more false alarms per true alert.",
        "The arithmetic is short. Of all messages, a share b really has the label and the classifier finds recall · b of them. The other 1 − b produce false alarms at the **false-positive rate**. For `compromised` the MiniLM head has recall 0.85 and wrongly flags 10 of the 360 other queries, a rate of 0.028. At 10% of traffic, precision is 0.773. At 1%, it's 0.0085 / (0.0085 + 0.0275) = 0.236: three of every four alerts are false. Nothing about the model changed.",
        "So before you promise a precision in production, either measure on a sample with the real mix or redo this calculation with the real share.",
      ],
      mistake: "Carrying precision or F1 from a balanced test set over to rare-event traffic. Recall and the false-positive rate carry over, if the messages look alike; precision has to be recomputed.",
      lab: { view: "base-rate", label: "Base rate", task: "Keep compromised and lower its share from 10% to 1%. At what share do most alerts become false?" },
    },
    {
      heading: "How sure is the number?",
      paragraphs: [
        "An accuracy measured on 400 queries is an estimate. Another 400 from the same source would give a slightly different number, and a **confidence interval** says how different. The **Wilson interval** is a good default for proportions: unlike the textbook p ± 1.96·√(p(1 − p)/n), it stays inside 0 to 1 and behaves at perfect scores. For 351 of 400 it runs from 84.2% to 90.6%.",
        "That width is worth remembering, because most differences you'll see in this module are smaller. On 40 queries the same accuracy spans 73.9% to 94.5%. A perfect 20 of 20 only tells you the true accuracy is probably above 83.9%.",
        "To halve the width you need about four times as many test queries. And the interval covers only sampling luck. It doesn't cover mislabelled data, leakage, or customers who write differently next year.",
      ],
      lab: { view: "interval", label: "Interval", task: "At 87.75% accuracy, how many test queries do you need before the interval is under 3 points wide?" },
    },
  ],
  guided: "Before opening **Base rate**, predict the precision of `compromised` when only 1% of messages are about it, given precision 0.773 at 10%. Then check, and explain where the extra false alarms come from.",
  build: {
    id: "m06-metrics",
    title: "A classification report with error bars",
    packages: ["numpy"],
    data: "m06",
    parts: [
      part("metrics", "p1", "Build the confusion matrix, skipping answers that are not a label.", ["Row = true class, column = predicted class.", "Check `0 <= p < n` first: in NumPy, index −1 would silently count in the last column."]),
      part("metrics", "p2", "Compute precision, recall and F1 per class, and the macro and weighted averages.", ["`cm.sum(axis=0)` is how often each class was predicted; `cm.sum(axis=1)` how often it was true.", "Use `np.divide(..., where=denominator > 0)` so an unused class gives 0."]),
      part("metrics", "p3", "Write the Wilson interval and the precision at a given base rate.", ["centre = (p + z²/2n) / (1 + z²/n).", "True positives are recall · base rate; false positives are FPR · (1 − base rate)."]),
    ],
  },
  local: [localListing("sk-report", "scikit-learn's report on all 77 intents, with a TF-IDF baseline", ["scikit-learn"])],
  checks: [
    { id: "m06-me-base", prompt: "Fraud is 0.5% of traffic. A classifier with 99.5% accuracy is announced. What do you ask first?", options: ["Nothing, that's excellent", "Its recall on fraud: \"never fraud\" also scores 99.5%", "Its training time", "Its number of parameters"], correctIndex: 1, explanation: "The majority baseline is 99.5%. Only recall and precision on the fraud label show whether it finds anything." },
    { id: "m06-me-macro", prompt: "Label A has 950 test examples with F1 0.98, label B has 50 with F1 0.20. Which average shows the problem?", options: ["Weighted F1 (0.941)", "Macro F1 (0.59)", "Both equally", "Accuracy"], correctIndex: 1, explanation: "Weighted: 0.95 × 0.98 + 0.05 × 0.20 = 0.941, which hides it. Macro: (0.98 + 0.20) / 2 = 0.59." },
    { id: "m06-me-ci", prompt: "Model X gets 20/20 and model Y 385/400 (96.25%). Which claim is justified?", options: ["X is better", "Y's accuracy is better established; X's could plausibly be as low as about 84%", "They are equal", "Y is worse because it made mistakes"], correctIndex: 1, explanation: "The Wilson interval for 20/20 is 83.9% to 100%. Twenty queries can't separate the two." },
  ],
  oneSentence: "Read a classifier through its confusion matrix: precision and recall per label with a macro average, compared with the majority baseline, corrected for how common each label really is, and quoted with a confidence interval.",
  deeper: [
    { label: "Casanueva et al. 2020, Efficient Intent Detection with Dual Sentence Encoders", url: "https://arxiv.org/abs/2003.04807", adds: "The paper behind BANKING77, and why fine-grained intents are hard." },
    { label: "scikit-learn, Metrics and scoring", url: "https://scikit-learn.org/stable/modules/model_evaluation.html", adds: "Exact definitions of every averaging mode." },
  ],
};
