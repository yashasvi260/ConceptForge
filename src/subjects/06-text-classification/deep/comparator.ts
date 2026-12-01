import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const comparator: DeepLesson = {
  why: [
    "You now have six classifiers and six accuracies, from 76% to 93.25%. The natural next step is to rank them, and the natural mistake is to trust the ranking. BERT-Banking77 is 3 points ahead of mpnet and mpnet 2.5 points ahead of MiniLM. With 400 queries, the uncertainty of each number alone is about ±3 points. Which of those gaps are real?",
    "Comparing two classifiers isn't the same as comparing their intervals, though. They answered the *same* queries, so you can look at the queries where they differ. If both are right or both are wrong, nothing is learned. The information is in the disagreements, and a simple test on those is often sharper than two separate intervals.",
    "Once you know which differences are real, accuracy still isn't the whole price. A prompt to gemma4 takes 128 ms on a GPU and the MiniLM head takes 4 ms on a CPU. On this data their accuracies can't be told apart. A **cascade** can combine them: let the cheap one answer, and escalate only when it isn't sure. Whether that helps is another thing to measure, and here it turns out to be less than it first looks.",
  ],
  worked: [
    { kind: "text", text: "Pairs of methods on the same 400 test queries. \"Only A\" counts queries A got right and B got wrong, and the reverse. p is the exact McNemar test: the chance of a split at least this uneven if both methods were equally good:" },
    {
      kind: "table",
      caption: "Who beats whom, query by query (test split)",
      columns: ["A vs B", "A accuracy", "B accuracy", "only A right", "only B right", "p"],
      rows: [
        ["MiniLM + head vs TF-IDF", 0.8775, 0.8075, 48, 20, 0.0009],
        ["MiniLM + head vs gemma4:12b", 0.8775, 0.885, 27, 30, 0.7914],
        ["mpnet + head vs MiniLM + head", 0.9025, 0.8775, 22, 12, 0.1214],
        ["BERT-Banking77 vs mpnet + head", 0.9325, 0.9025, 27, 15, 0.0884],
        ["BERT-Banking77 vs MiniLM + head", 0.9325, 0.8775, 34, 12, 0.0016],
      ],
      source: "worked/comparator.py",
    },
    { kind: "text", text: "And the cascade: MiniLM's head answers, and gemma4 takes the messages where the head's confidence is below the threshold. *Escalated* is the share sent to gemma4:" },
    {
      kind: "table",
      caption: "Head first, gemma4 below a threshold",
      columns: ["threshold", "val: escalated", "val: accuracy", "test: escalated", "test: accuracy"],
      rows: [
        [0, 0.0, 0.915, 0.0, 0.8775],
        [0.4, 0.015, 0.92, 0.01, 0.8825],
        [0.5, 0.025, 0.915, 0.048, 0.89],
        [0.6, 0.05, 0.915, 0.095, 0.9075],
        [0.7, 0.14, 0.905, 0.135, 0.915],
        [0.8, 0.175, 0.9, 0.195, 0.91],
        [0.9, 0.27, 0.885, 0.307, 0.905],
        [1.01, 1.0, 0.825, 1.0, 0.885],
      ],
      source: "worked/comparator.py",
    },
  ],
  concept: [
    {
      heading: "Test on the disagreements",
      paragraphs: [
        "Two methods answered the same queries. Call x the number only A got right, and z the number only B got right. If they were equally good, each disagreement would be a fair coin flip, and x and z would both be about half of x + z. The **McNemar test** asks how likely a split as uneven as yours is, under that assumption. The p-value is computed exactly from the binomial distribution, so there's no approximation to worry about.",
        "Read the worked table. MiniLM against TF-IDF: 48 to 20, p = 0.0009. Real. BERT against MiniLM: 34 to 12, p = 0.0016. Real. MiniLM against gemma4: 27 to 30, p = 0.79, nothing to see. mpnet against MiniLM: 22 to 12, p = 0.12. A gap of 2.5 points, suggestive, not established. And BERT against mpnet: 27 to 15, p = 0.088, the same.",
        "A p-value above 0.05 doesn't mean the methods are equal. It means 400 queries can't tell. To see a 2.5-point difference reliably you'd need a larger test set. Running more models adds another risk: try enough pairs and one will look significant by luck. Choose the comparisons before you look, or be stricter with the threshold.",
      ],
      formula: {
        expr: "p = min(1, 2 · Σ_{i=0}^{min(x,z)} C(x+z, i) / 2^{x+z})",
        symbols: [
          { sym: "x", meaning: "queries only method A got right" },
          { sym: "z", meaning: "queries only method B got right" },
        ],
        example: "x = 0, z = 5: 2 · (1/32) = 0.0625, not convincing. x = 0, z = 6: 2/64 = 0.031.",
      },
      mistake: "Declaring a winner because one accuracy is higher. Between the 0.8775 and 0.885 of MiniLM and gemma4 lie only three queries, and a fair coin would produce such a split most of the time.",
      lab: { view: "paired", label: "Paired test", task: "Compare every method with MiniLM + head. Which comparisons are clear, and which are too close? Is there a pair with nearly equal accuracy but many disagreements?" },
    },
    {
      heading: "The size of the difference",
      paragraphs: [
        "A p-value says whether there's a difference. It doesn't say how big. For that, resample. The **paired bootstrap** takes the per-query difference (1 if only A is right, −1 if only B is right, 0 otherwise), draws 400 of them with replacement, and averages. After 2,000 draws the middle 95% of the averages is an interval for the true difference.",
        "The word *paired* matters. Resample the queries once and use the same ones for both methods, so that a hard query counts against both. Bootstrapping the two accuracies separately throws away the pairing and gives intervals that are too wide.",
        "For BERT against MiniLM it runs from about +2 to +9 points: clearly better, but by an amount this data can't pin down. For gemma4 against MiniLM it contains zero. Report the interval next to the p-value. A statement such as \"somewhere between 2 and 9 points better\" is what a decision needs.",
      ],
      lab: { view: "compare", label: "Three ways live", task: "Type a message of your own, such as \"someone used my card abroad\", and compare the three verdicts. Note that the head and zero-shot run in your browser and gemma4's answer is a recording." },
    },
    {
      heading: "Latency and cost",
      paragraphs: [
        "The same task, per query, measured: TF-IDF 0.22 ms, MiniLM + head 4.2 ms, BERT-Banking77 17.4 ms, mpnet 19 ms, all on 4 CPU threads, and gemma4's letters prompt 128.5 ms on a GPU. Multiply by traffic. One hundred thousand messages take 0.12 hours of one 4-thread CPU with MiniLM and 3.6 hours of a GPU with gemma4.",
        "Tokens give a second view for hosted models. Our letters prompt is 231 tokens plus 2 of answer. At an assumed $0.50 per million tokens that is $11.65 a day for 100,000 messages. Prices change and differ by provider, so the lab lets you set your own. Hosted prices are usually different for input and output.",
        "Two cautions. These latencies are one query at a time. Batching raises throughput for all of them, and for a generative model with continuous batching (Module 16) the gain is large. And comparing hardware isn't free: the CPU and the GPU don't cost the same per hour. What you can claim is the shape: an encoder with a head is roughly thirty times faster than a 12B prompt, with accuracies this test set can't separate.",
      ],
      mistake: "Comparing accuracies at equal latency by ignoring the hardware. Say what each number ran on, or the comparison means little.",
      lab: { view: "latency", label: "Latency", task: "Set 1,000,000 messages a day. How many CPU-hours does each method need, and how many GPU-hours does gemma4 need? Change the price to your provider's." },
    },
    {
      heading: "Cascades, and the trap in choosing their threshold",
      paragraphs: [
        "A **cascade** sends every message to the cheap model and escalates only the uncertain ones. FrugalGPT (Chen et al. 2023) builds such systems to keep most of a strong model's quality at a fraction of the price. It should work when the two models make different mistakes: 27 to 30 disagreements above, so in principle a perfect selector could reach 95.25%.",
        "Look at the test columns in the worked table. At threshold 0.7 the cascade reaches 91.5%, above both models alone (87.75% and 88.5%), while sending only 13.5% of queries to gemma4. That looks like a clear win.",
        "Now look at the validation columns. At 0.7 the same cascade scores 90.5% there, below the head alone (91.5%). The validation split would choose 0.4, which escalates 1% of the queries, and on the test split that gives 88.25%, half a point over the head alone. So the 91.5% is real in the sense that it happened, and it isn't something you could have chosen. With 200 validation queries and a few points between thresholds, the choice is noise.",
        "The sign of the gain depends on which split you read, so the honest conclusion is that we can't tell whether the cascade helps. To find out, you'd want a larger validation set, cross-validation, or the threshold from a different principle, such as a fixed share of traffic you can afford to escalate. This is the same trap as step 3's test column, dressed as a system design.",
      ],
      mistake: "Choosing a cascade threshold by trying values on the test set and reporting the best one. It reports the luck of that split as the quality of the system.",
      lab: { view: "cascade", label: "Cascade", task: "On the validation split, find the best threshold. Then switch to test and read the accuracy at that same threshold, before looking for a better one." },
    },
  ],
  guided: "Predict the p-value of BERT against MiniLM, knowing the accuracies are 93.25% and 87.75% on 400 queries. Then check it in **Paired test**. Afterwards, predict the cascade threshold validation picks.",
  build: {
    id: "m06-comparator",
    title: "Exact paired tests, bootstrap intervals and a cascade chosen on validation",
    packages: ["numpy"],
    data: "m06",
    parts: [
      part("comparator", "p1", "Count the disagreements and compute the exact McNemar p-value.", ["(a == y) & (b != y) counts the first kind.", "Sum C(n, i) for i from 0 to min(x, z), divide by 2ⁿ, double, cap at 1. Use `math.comb`."]),
      part("comparator", "p2", "Bootstrap the difference in accuracy, resampling the same queries for both methods.", ["d = correct_a − correct_b, one number per query.", "Each draw: `d[rng.integers(0, len(d), len(d))].mean()`."]),
      part("comparator", "p3", "Build the cascade and choose its threshold on validation, preferring the one that escalates less on a tie.", ["`np.where(conf >= t, cheap, strong)`.", "`min` with the key (−accuracy, t) picks the best accuracy and then the smaller threshold."]),
    ],
  },
  local: [],
  checks: [
    { id: "m06-cp-mcnemar", prompt: "Model A scores 91%, model B 90%. Of the 400 queries, 30 differ: 17 only A right, 13 only B right. What can you say?", options: ["A is better", "B is better", "The p-value is about 0.58: the data can't distinguish them", "Both are equal"], correctIndex: 2, explanation: "The exact McNemar p-value for 17 against 13 is about 0.58. A 1-point gap on 30 disagreements proves nothing." },
    { id: "m06-cp-boot", prompt: "Why resample the same queries for both methods in the bootstrap?", options: ["To make it faster", "Because the two accuracies are correlated: the same hard queries affect both", "Because a bootstrap cannot handle two lists", "To get a smaller p-value"], correctIndex: 1, explanation: "The pairing removes the shared difficulty, so the interval of the difference is narrower and honest." },
    { id: "m06-cp-cascade", prompt: "A cascade's threshold was tuned on the test set and reaches 91.5%. You move it to production. What do you expect?", options: ["91.5%", "Likely lower: the threshold was chosen on the test data", "Higher, because production has more data", "Exactly the head's accuracy"], correctIndex: 1, explanation: "On validation the same threshold scored below the head alone. Choose on validation and report the test number once." },
  ],
  oneSentence: "Compare methods on the queries where they disagree, with an exact McNemar test and a paired bootstrap interval, then account for latency and hardware, and choose anything that has a threshold on validation data, because the test set will always flatter the best-looking one.",
  deeper: [
    { label: "Chen, Zaharia & Zou 2023, FrugalGPT", url: "https://arxiv.org/abs/2305.05176", adds: "Model cascades that keep most of the quality at a fraction of the price." },
    { label: "Dror et al. 2018, The Hitchhiker's Guide to Testing Statistical Significance in NLP", url: "https://aclanthology.org/P18-1128/", adds: "Which test for which comparison, including McNemar and the paired bootstrap." },
  ],
};
