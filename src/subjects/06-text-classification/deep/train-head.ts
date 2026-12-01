import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const trainHead: DeepLesson = {
  why: [
    "The last step used a head whose weights came from somewhere. Here you train it. The method is **softmax regression**, better known as multinomial logistic regression, and you have already met every part of it: the loss is Module 05's cross-entropy with ten labels in place of 50,257 tokens, and the gradient at the logits is again p − y.",
    "Training it is easy. Trusting it takes more care. With 384 numbers per message and 400 messages, the head can fit the training set perfectly and still be no better on new messages. The setting that controls this, **regularisation**, must be chosen on data that is neither the training set nor the test set, and even that choice is a noisy measurement.",
    "Two more questions decide whether a project is worth doing at all. Is the encoder better than a simple word-count baseline? And how many labelled messages do you need? Labels cost people's time, so it matters that eight per label already reach about 82% here, and that going from 32 to 40 adds less than half a point.",
  ],
  worked: [
    { kind: "text", text: "Logistic regression on 400 training queries, for MiniLM vectors and for TF-IDF word counts. C is scikit-learn's inverse regularisation strength: small C means strong regularisation. Look at the train, validation and test columns together:" },
    {
      kind: "table",
      caption: "The regularisation sweep, 400 training queries",
      columns: ["C", "MiniLM train", "MiniLM val", "MiniLM test", "TF-IDF train", "TF-IDF val", "TF-IDF test"],
      rows: [
        [0.01, 0.825, 0.82, 0.8325, 0.95, 0.795, 0.7825],
        [0.1, 0.8625, 0.85, 0.8675, 0.955, 0.795, 0.795],
        [1, 0.9325, 0.88, 0.885, 0.9975, 0.84, 0.815],
        [10, 0.9925, 0.91, 0.8825, 1, 0.84, 0.83],
        [100, 1, 0.915, 0.8775, 1, 0.845, 0.84],
        [1000, 1, 0.91, 0.875, 1, 0.85, 0.8225],
        [10000, 1, 0.91, 0.855, 1, 0.855, 0.8075],
      ],
      source: "worked/train-head.py",
    },
    { kind: "text", text: "Validation picks C = 100 for MiniLM and C = 10,000 for TF-IDF. Neither is the best on test, and that's the rule working as it should. Next, how accuracy grows with labels (mean over 20 random draws of the training queries; the worst and best draw for MiniLM):" },
    {
      kind: "table",
      caption: "Accuracy against labelled queries per class",
      columns: ["per label", "labels in total", "MiniLM mean", "MiniLM worst–best", "TF-IDF mean"],
      rows: [
        [1, 10, 0.5591, "0.4425–0.69", 0.3386],
        [2, 20, 0.6522, "0.555–0.735", 0.419],
        [4, 40, 0.7539, "0.68–0.7975", 0.4999],
        [8, 80, 0.8168, "0.78–0.855", 0.6353],
        [16, 160, 0.8564, "0.8275–0.8875", 0.7373],
        [32, 320, 0.8734, "0.85–0.8875", 0.7927],
        [40, 400, 0.8775, "0.8775–0.8775", 0.8075],
      ],
      source: "worked/train-head.py",
    },
  ],
  concept: [
    {
      heading: "The loss and its gradient",
      paragraphs: [
        "For each training message the head outputs ten probabilities, and the loss is −ln of the one given to the true label, averaged over messages. With zero weights every label gets 10%, so the loss starts at ln 10 = 2.3026. Seeing that number in your first epoch is a cheap check that the code is right.",
        "The gradient at the logits is the prediction minus the one-hot truth, p − y, exactly as at a language model's output. Multiplying by the message vectors gives the gradient of the weights: Xᵀ(p − y)/n. A label predicted too strongly has its row pushed away from those messages, and the true label's row is pulled towards them.",
        "For fixed vectors this loss is **convex**: it has no bad local minima, so every reasonable optimiser ends at the same place. Gradient descent from zero works, and scikit-learn's solver gets there in fewer steps. There's no seed to worry about, which is a real advantage over fine-tuning the encoder. In the exercise 300 steps at learning rate 2 bring the loss from 2.3026 to 0.3673.",
      ],
      formula: {
        expr: "L = −(1/n) Σᵢ ln p(yᵢ | xᵢ) + (λ/2)·‖W‖²        ∂L/∂W = Xᵀ(P − Y)/n + λW",
        symbols: [
          { sym: "P", meaning: "predicted probabilities, n × labels" },
          { sym: "Y", meaning: "one-hot true labels, n × labels" },
          { sym: "λ", meaning: "regularisation strength (the bias is usually left out of it)" },
        ],
        example: "Zero weights, ten labels: L = ln 10 = 2.3026 whatever the messages are.",
      },
      lab: { view: "gd", label: "Train it", task: "Train with 100 epochs at learning rate 2, then at 0.1. Which loss and validation accuracy do you get? Then try 300 epochs." },
    },
    {
      heading: "Regularisation, and choosing it on validation",
      paragraphs: [
        "The sweep in the table tells a clear story. At C = 0.01 the head is too constrained: 82.5% on the training set itself. From C = 100 the training accuracy is 100%, so the head separates the training queries perfectly, which says nothing about new ones. Validation rises to 91.5% at C = 100, so that's our choice, and the test score is 87.75%.",
        "Test accuracy happens to be highest at C = 1 (88.5%). We don't get to use that. The moment you choose anything by looking at the test split, the test score stops being an estimate of performance on new data and becomes another training score. The validation split exists so that the test split can be scored once, at the end.",
        "How much should you read into the choice? Little. 91.5% and 91% on 200 validation queries differ by one query. The TF-IDF column shows what that noise does. Its validation score creeps up from 84.5% to 85.5%, two queries, while its test score falls from 84% to 80.75%. We extended its grid to C = 10,000 after the first choice landed on the edge (1,000, test 82.25%), and the rule then chose a worse model. We report what the rule gives. Cross-validation, which averages several splits, would make the choice steadier.",
      ],
      mistake: "Running the sweep, reading the test column, and quoting its best row. Our table would let you claim 88.5% for MiniLM and 84% for TF-IDF, neither of which the procedure earned.",
      lab: { view: "sweep", label: "Sweep", task: "For both feature sets, find the C that validation picks and the C with the best test score. How far apart are the two test scores?" },
    },
    {
      heading: "Always run the simple baseline",
      paragraphs: [
        "**TF-IDF** represents a message by the words (and word pairs) it contains, weighted down when a word appears in many messages. There's no encoder and no GPU. The same logistic regression sits on top. With 400 training queries it has 2,679 features and answers in 0.22 ms.",
        "It gets 80.75%, seven points behind MiniLM. The gap has a cause you can see in the lab: TF-IDF knows only words it has seen. A customer who writes a synonym that isn't in the 400 training queries is invisible to it, while the encoder has learned from millions of sentences that the two words mean similar things.",
        "The gap also shrinks with data. Our listing in step 1 trains TF-IDF on all 10,003 queries and 77 intents and gets 89.4%; the MiniLM head in this step's listing gets 93.0%. If your baseline is within a point of the neural model, the baseline is the better product: cheaper, faster and easier to explain. If you skip it, you won't know.",
      ],
      lab: { view: "baseline", label: "TF-IDF baseline", task: "Read queries only MiniLM gets right. Which words do you think TF-IDF had never seen? Then look at the ones only TF-IDF gets right." },
    },
    {
      heading: "How many labels do you need?",
      paragraphs: [
        "Train on fewer labels and measure. With one labelled query per label the MiniLM head reaches 55.9% on average, with 8 it's 81.7%, with 16 it's 85.6%, and with all 40 it's 87.75%. Each doubling helps less than the one before. TF-IDF needs far more: at 8 per label it's at 63.5%, about where MiniLM is with two.",
        "The spread matters as much as the mean. At one label per class the worst of 20 draws scored 44.25% and the best 69%. Which examples you label changes the result by 25 points. At 32 per class the spread is under four. With few labels, report several draws, never one.",
        "The curve tells you where to spend money. While it's steep, label more. Once it's flat, more labels of the same kind won't help, and the remaining errors have another cause: overlapping label definitions, wrong labels, or an encoder that can't tell the cases apart. In BANKING77, wrong labels are part of it. Ying & Thomas (2022) found that over 1,400 of its 10,003 training queries (14%) may be mislabelled.",
      ],
      mistake: "Reporting a few-shot result from one lucky draw of examples. With one query per label, the choice of queries alone moved our accuracy between 44% and 69%.",
      lab: { view: "budget", label: "Label budget", task: "Find the number of labels at which the trained head first beats zero-shot (dashed). Where does the curve flatten?" },
    },
  ],
  guided: "Predict the first value of the loss before you train, and whether a head with 100% training accuracy must be overfitting. Then use **Sweep** to compare training, validation and test accuracy as regularisation is relaxed.",
  build: {
    id: "m06-train-head",
    title: "Softmax regression from scratch, with regularisation chosen on validation",
    packages: ["numpy"],
    data: "m06",
    parts: [
      part("train-head", "p1", "Write the loss and its gradients for W and b, with L2 on W only.", ["d = p − onehot(y): copy p and subtract 1 at [arange(n), y].", "gW = X.T @ d / n + l2 * W; gb is the mean of d over the rows."]),
      part("train-head", "p2", "Train the head on the real vectors with gradient descent.", ["Start from zeros, record the loss before each step.", "W = W − lr · gW, and the same for b."]),
      part("train-head", "p3", "Choose l2 by validation accuracy, breaking ties towards more regularisation.", ["Loop over the grid from largest to smallest and replace the best only when strictly better.", "Never pass the test split into this function."]),
    ],
  },
  local: [localListing("embed-head", "MiniLM + logistic regression on all 77 intents", ["sentence-transformers", "scikit-learn"])],
  checks: [
    { id: "m06-tr-start", prompt: "You train a 20-label softmax head from zero weights and the first loss printed is 0.69. What happened?", options: ["Good vectors give a low start", "Something is wrong: it should be ln 20 = 2.996", "The learning rate is too high", "Regularisation lowered it"], correctIndex: 1, explanation: "Zero weights give 1/20 to every label, so the loss must be ln 20 = 2.996. 0.69 = ln 2 suggests only two labels are being scored." },
    { id: "m06-tr-val", prompt: "On the test split C = 1 scores 88.5% and C = 100 scores 87.75%. Validation preferred C = 100. Which do you report?", options: ["88.5%, it's higher", "87.75%, because C was chosen on validation", "The average", "Both, and call the higher one the result"], correctIndex: 1, explanation: "Choosing by the test score makes it optimistic. Report the number the procedure gives." },
    { id: "m06-tr-flat", prompt: "Going from 32 to 40 labels per class moves accuracy from 87.3% to 87.75%. Where is the next improvement most likely to come from?", options: ["Labelling 8 more per class", "Better label definitions, fixing wrong labels, or a better encoder", "More training epochs", "A larger learning rate"], correctIndex: 1, explanation: "The curve is flat, so more of the same data adds little. mpnet's vectors score 90.25% with the same labels." },
  ],
  oneSentence: "Training a head is softmax regression on frozen vectors: a convex loss that starts at ln(labels), regularisation chosen on validation and reported once on test, and always compared with a TF-IDF baseline and with the number of labels it needed.",
  deeper: [
    { label: "Ying & Thomas 2022, Label Errors in BANKING77", url: "https://aclanthology.org/2022.insights-1.19/", adds: "Two automated ways to find wrong labels, and what removing them did to the F1." },
    { label: "scikit-learn, Logistic regression", url: "https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression", adds: "The solver options and how C relates to λ." },
  ],
};
