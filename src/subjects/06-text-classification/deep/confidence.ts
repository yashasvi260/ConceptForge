import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const confidence: DeepLesson = {
  why: [
    "Every classifier in this module can attach a number to its answer. The head gives a softmax probability, and gemma4 the probability of the letter it wrote. It's tempting to use that number directly: answer automatically above 90%, send the rest to a person.",
    "The plan depends on the number meaning something. When the classifier says 90%, is it right nine times in ten? A classifier for which that holds is **calibrated**. Being accurate doesn't make it so. gemma4 is right on 88.5% of our queries and claims 99.4% on average, so its number can't be read as a probability. The MiniLM head, with almost the same accuracy, says 88.7% and means it.",
    "You can measure calibration, often repair it with a single number, and use the result to decide which messages to answer automatically. That last decision is where a classifier meets a business: what error rate is acceptable, and how many people are available to review the rest? You'll work through all three, on three real classifiers.",
  ],
  worked: [
    { kind: "text", text: "Three classifiers before and after **temperature scaling**. ECE is the expected calibration error, the average gap between confidence and accuracy. The temperature T is fitted on the validation split, and everything in the table is measured on the test split:" },
    {
      kind: "table",
      caption: "Confidence against accuracy on the test split",
      columns: ["classifier", "accuracy", "mean confidence", "ECE", "fitted T", "confidence after", "ECE after"],
      rows: [
        ["MiniLM + head", 0.877, 0.887, 0.033, 0.97, 0.891, 0.035],
        ["gemma4:12b, letters", 0.885, 0.994, 0.109, 3.67, 0.849, 0.039],
        ["qwen2.5-coder:1.5b, letters", 0.535, 0.353, 0.186, 0.64, 0.489, 0.097],
      ],
      source: "worked/confidence.py",
    },
    { kind: "text", text: "Where is gemma4 wrong? Grouping its 400 answers by the confidence it claimed:" },
    {
      kind: "table",
      caption: "gemma4:12b's answers by confidence",
      columns: ["confidence", "answers", "mean confidence", "accuracy"],
      rows: [
        ["0 to 0.9", 6, 0.7812, 0.3333],
        ["0.9 to 0.99", 26, 0.9702, 0.5769],
        ["0.99 to 0.999", 27, 0.9961, 0.7037],
        ["0.999 to 1", 341, 1.0, 0.9326],
      ],
      source: "worked/confidence.py",
    },
    { kind: "text", text: "Its ranking is informative: answers below 0.99 really are worse. The scale is the problem. In the top group it claims to be all but certain and is wrong on one answer in fifteen." },
  ],
  concept: [
    {
      heading: "Calibration and how to measure it",
      paragraphs: [
        "Take all the answers where the classifier said about 80%. If it's calibrated, about 80% of them are right. A **reliability diagram** does this for every range: put the answers into bins by confidence, and plot each bin's accuracy against its mean confidence. A calibrated classifier lies on the diagonal. Below it, the classifier is **overconfident**. Above it, underconfident.",
        "The **expected calibration error** compresses the diagram into one number: the gap between accuracy and confidence in each bin, averaged with the bin sizes as weights. It's 0.033 for the MiniLM head and 0.109 for gemma4, which is overconfident. The small qwen model errs in the other direction: it's right on 53.5% of the queries while claiming 35.3%, so it's underconfident, with an ECE of 0.186.",
        "ECE is a rough instrument. It depends on the number of bins, small bins are noisy, and it ignores how the confidence is spread: a classifier that always says 88.5% has an ECE near zero and is useless for deciding what to review. Read it with the diagram and the accuracy. With 400 queries, a difference between 0.033 and 0.035 is noise.",
      ],
      formula: {
        expr: "ECE = Σ_b (n_b / n) · |accuracy(b) − confidence(b)|",
        symbols: [
          { sym: "b", meaning: "a bin of answers with similar confidence (10 equal-width bins here)" },
          { sym: "n_b / n", meaning: "the share of answers in that bin" },
        ],
        example: "Three answers at 0.95 with two right, and one at 0.55 that is right: 0.75·|0.667 − 0.95| + 0.25·|1 − 0.55| = 0.325.",
      },
      mistake: "Putting a confidence of exactly 1.0 into a bin of its own past the end. gemma4 says 1.0 (after rounding) for many answers, and they belong to the last bin.",
      lab: { view: "reliability", label: "Reliability", task: "Compare the three classifiers. Which lies below the diagonal, which above, and which is close to it?" },
    },
    {
      heading: "Temperature scaling",
      paragraphs: [
        "Module 04 used a temperature to make sampling more or less random. The same operation repairs confidence. Divide all the logits by one number T before the softmax. T above 1 flattens the distribution and lowers the confidence, T below 1 sharpens it. The order of the labels doesn't change, so **accuracy stays exactly the same**.",
        "You fit T by minimising the negative log-likelihood on validation data, because that loss punishes confident mistakes. On gemma4's letters T is 3.67: its log-probabilities have to be divided by almost four to mean what they say. The mean confidence falls from 0.994 to 0.849 and the ECE from 0.109 to 0.039. Guo et al. (2017) found that this single-parameter fix works about as well as more complicated methods on modern neural networks.",
        "For the MiniLM head T is 0.97, practically 1. It was trained directly with this loss on these labels, so it was nearly calibrated already, and the correction changes nothing that 400 queries can show.",
        "Temperature scaling has limits. One number can't repair a bias towards a particular label: the small model's ECE drops only to 0.097. And it must be fitted on data like the data you'll see. When messages change, the fit goes stale, so monitor it.",
      ],
      mistake: "Fitting T on the test set, or on the training set. On the training set the head is always too confident, because it has seen the answers.",
      lab: { view: "temperature", label: "Temperature", task: "For gemma4, move T until the validation loss is lowest. Which T do you find, and does the accuracy move at all while you do it?" },
    },
    {
      heading: "Answer only when confident",
      paragraphs: [
        "A confidence is useful when it lets you skip the answers that are likely wrong. Sort the queries by confidence, answer only the top share, and plot the accuracy of those answered against that share. This is the **risk–coverage curve**: at full coverage it's the ordinary accuracy, and moving left you answer fewer and get more of them right.",
        "You don't need calibration for this, only a good ranking. Temperature scaling never changes which label wins; it can reorder queries against each other, because it depends on all ten scores, so it may shift the curve a little. What calibration gives you is a threshold you can read as a probability and carry to another model.",
        "For the MiniLM head, answering only at confidence 0.9 and above covers 69% of the test queries and is right on 96% of them. The remaining 31% go to a person. At 0.7, coverage is 86.5% and accuracy 93.1%. Which point you want depends on what a mistake costs and what a minute of a person's time costs. No metric answers that. The curve tells you the price of each choice.",
        "Choose the threshold on validation, then check it on test. With 200 validation queries the threshold is uncertain. The mini-project in step 8 sets a target accuracy of 97% and shows how far the test result can land from it.",
      ],
      lab: { view: "coverage", label: "Coverage", task: "For MiniLM, find the threshold that leaves 100 queries to a person. What accuracy do you get on the rest? Then try gemma4: why does moving the threshold do so little?" },
    },
    {
      heading: "Three numbers called confidence",
      paragraphs: [
        "The same word hides different things. The head's number is a softmax over labels, trained on labelled data with the same loss. Zero-shot's number is a cosine similarity, or a softmax of cosines with a temperature someone picked. It has no reason to be a probability. A language model's number is its probability for the next token of an answer, shaped by its training on the internet and then by fine-tuning for helpfulness.",
        "Some systems ask the language model to state a confidence in words, such as \"I'm 90% sure\". That's generated text, not a measurement of the model's uncertainty, and you'd have to test it as you test any other number.",
        "The rule is the same for all of them: measure on held-out data, fix what's fixable, and only then choose thresholds. In the lab, pick a ticket where the methods differ in how sure they are. Remember that the live view's numbers come from different scales.",
      ],
      lab: { view: "confidence", label: "Three meanings (live)", task: "Find a ticket where one method is sure and another isn't. Can you say from the numbers alone which one to believe?" },
    },
  ],
  guided: "gemma4 says 99.4% on average and is right 88.5% of the time. Predict the temperature that would make its confidence match, then fit it in **Temperature** and look at the ECE after.",
  build: {
    id: "m06-confidence",
    title: "Expected calibration error, temperature scaling and answer thresholds",
    packages: ["numpy"],
    data: "m06",
    parts: [
      part("confidence", "p1", "Compute the expected calibration error over equal-width bins.", ["`np.minimum((conf * bins).astype(int), bins - 1)` gives each answer's bin.", "For a non-empty bin, add its share times |accuracy − mean confidence|."]),
      part("confidence", "p2", "Fit a temperature on validation by minimising the negative log-likelihood.", ["Softmax of z / T, pick the true label's probability, mean −log.", "Try every T in the grid and keep the one with the lowest validation loss."]),
      part("confidence", "p3", "Write the risk–coverage curve and pick a threshold for a target accuracy.", ["Sort by −conf, then `np.cumsum` of the correct flags divided by 1, 2, 3, …", "Try every distinct confidence as a threshold and keep the lowest that reaches the target."]),
    ],
  },
  local: [],
  checks: [
    { id: "m06-co-over", prompt: "A classifier's reliability points all lie below the diagonal. What's true?", options: ["It is underconfident", "It is overconfident: its confidence exceeds its accuracy", "It is perfectly calibrated", "Its accuracy is below 50%"], correctIndex: 1, explanation: "Below the diagonal means accuracy under confidence. gemma4 claims 99.4% and gets 88.5%." },
    { id: "m06-co-acc", prompt: "You divide all logits by T = 4. What happens to accuracy?", options: ["It rises", "It falls", "It stays the same: the order of the labels doesn't change", "It becomes the mean confidence"], correctIndex: 2, explanation: "Dividing by a positive number keeps the argmax, so temperature scaling changes confidence only." },
    { id: "m06-co-ece", prompt: "A classifier answers every question with 88% confidence and is right 88% of the time. What is its ECE, and is it good for choosing which answers to review?", options: ["ECE near 0, and it is ideal", "ECE near 0, but it gives no ranking, so it can't select answers to review", "ECE near 0.88", "ECE is undefined"], correctIndex: 1, explanation: "Calibration and usefulness differ. A constant confidence is perfectly calibrated and useless for selecting." },
  ],
  oneSentence: "A confidence is only worth as much as its measured calibration: plot reliability, repair it with one temperature fitted on validation when possible, and use the ranking to answer automatically above a threshold and send the rest to a person.",
  deeper: [
    { label: "Guo et al. 2017, On Calibration of Modern Neural Networks", url: "https://arxiv.org/abs/1706.04599", adds: "Reliability diagrams, ECE, and why temperature scaling is enough in practice." },
    { label: "Zhao et al. 2021, Calibrate Before Use", url: "https://arxiv.org/abs/2102.09690", adds: "The label biases that a single temperature can't remove." },
  ],
};
