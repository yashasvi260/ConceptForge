import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const selfConsistency: DeepLesson = {
  why: [
    "At temperature 0 a model picks its most likely token every time, so the same prompt gets the same answer. That answer is one path through the model's choices, and it looks the same whether the model was nearly certain or nearly undecided. Above temperature 0, asking again can give a different answer, and the differences carry information.",
    "Self-consistency (Wang et al. 2023) uses it twice. Sample several answers and keep the most common: a mistake made on one path is less likely to recur on the others than the right answer is. And how much the samples agree tells you how far to trust the result, which a single answer can't.",
    "Every extraction prompt in this module was recorded once at temperature 0, with token probabilities, and three times at 0.8. In this lesson you'll read those answers into values, vote field by field, work out when a vote can help, and compare two ways of picking the answers a person should check: agreement between samples, and the probability of the tokens. No model was run for this lesson. The results on maths problems are cited from the papers; the results on the tickets are measured from the recordings.",
  ],
  worked: [
    { kind: "text", text: "Each of the 16 prompt variants (system role or not, examples or not, reasoning first or not, schema or not) was sent with each of the 8 tickets four times: once at temperature 0, three times at 0.8. Field by field, how often one answer and the vote of the three samples got it right:" },
    {
      kind: "table",
      caption: "One answer or a vote: fields right, 16 prompts × 8 tickets (128 per field)",
      columns: ["model", "field", "temperature 0", "one sample at 0.8 (mean of 3)", "vote of the 3 samples"],
      rows: [
        ["gemma4:12b", "category", 128, "128.0", 128],
        ["gemma4:12b", "amount", 128, "128.0", 128],
        ["gemma4:12b", "currency", 128, "128.0", 128],
        ["gemma4:12b", "urgent", 128, "128.0", 128],
        ["qwen2.5-coder:1.5b", "category", 86, "76.7", 87],
        ["qwen2.5-coder:1.5b", "amount", 122, "114.3", 124],
        ["qwen2.5-coder:1.5b", "currency", 116, "109.3", 117],
        ["qwen2.5-coder:1.5b", "urgent", 105, "100.3", 112],
      ],
      source: "worked/self-consistency.py",
    },
    { kind: "text", text: "Why a vote can beat a single answer: if each answer is right with probability p, independently of the others, the chance that more than half of k answers are right is a binomial sum. A tie counts as half right:" },
    {
      kind: "table",
      caption: "Right more often than not: the chance a majority of k answers is right, if each is right with probability p",
      columns: ["p (one answer)", "k = 1", "k = 3", "k = 5", "k = 9", "k = 40"],
      rows: [
        [0.4, "0.400", "0.352", "0.317", "0.267", "0.102"],
        [0.6, "0.600", "0.648", "0.683", "0.733", "0.898"],
        [0.7, "0.700", "0.784", "0.837", "0.901", "0.996"],
        [0.9, "0.900", "0.972", "0.991", "0.999", "1.000"],
      ],
      source: "worked/self-consistency.py",
    },
    { kind: "text", text: "Agreement as a signal: for each of qwen2.5-coder:1.5b's temperature-0 fields, count how many of its three samples gave the same value. An answer that can't be read agrees with nothing:" },
    {
      kind: "table",
      caption: "qwen2.5-coder:1.5b's temperature-0 fields, by how many of its 3 samples at 0.8 agree (512 fields)",
      columns: ["samples agreeing", "fields", "right", "wrong", "right (%)"],
      rows: [[0, 30, 3, 27, "10%"], [1, 53, 30, 23, "57%"], [2, 134, 107, 27, "80%"], [3, 295, 289, 6, "98%"]],
      source: "worked/self-consistency.py",
    },
    { kind: "text", text: "The other signal comes free with one run: the probability the model gave the tokens of each value. The two are compared below with the same review budget, 217 fields, which is how many fields had at least one sample disagree. AUC is the chance that a right field scores higher than a wrong one: 0.5 is a coin flip, 1 a perfect split." },
    {
      kind: "table",
      caption: "Flagging qwen2.5-coder:1.5b's 83 wrong fields (of 512) for review",
      columns: ["least confident first, by", "AUC", "fields checked", "wrong fields caught"],
      rows: [
        ["samples agreeing with it (of 3)", "0.874", 217, 77],
        ["probability of its value's tokens", "0.718", 217, 52],
      ],
      source: "worked/self-consistency.py",
    },
  ],
  concept: [
    {
      heading: "One answer is one draw",
      paragraphs: [
        "For every token, the model gives a probability to each token in its vocabulary. At temperature 0 Ollama takes the most likely one every time, so a prompt always gets the same answer. Above 0 it samples, and the answer can change from run to run (Module 04 covers temperature and top-p).",
        "gemma4:12b gave the same four fields in all three samples at 0.8 as at temperature 0, for all 128 prompts and tickets. qwen2.5-coder:1.5b didn't. One sample at 0.8 got 400.3 of its 512 fields right on average, against 429 at temperature 0. On its own, sampling adds variety, and some of the variety is wrong.",
        "Temperature 0 still isn't a verdict. Taking the most likely token at each step doesn't guarantee the most likely whole answer, and the answer looks the same whether the top token had 99% or 40%.",
      ],
      lab: { view: "sc-vote", label: "Four answers, one vote", task: "With qwen2.5-coder:1.5b, turn on \"Only where a sample disagrees with temperature 0\". How many of the 128 prompts and tickets are left, and which field disagrees most?" },
    },
    {
      heading: "Sample, then vote",
      paragraphs: [
        "Wang et al. prompt with chain-of-thought examples (lesson 6), sample many reasoning paths, read the final answer out of each, and keep the most common. Different paths that reach the same answer support it. Wrong paths tend to end at different answers. With 40 paths at temperature 0.7, PaLM 540B went from 56.5% to 74.4% on GSM8K, and GPT-3 code-davinci-002 from 60.1% to 78.0%.",
        "The vote is on answers, not on text. Two reasoning paragraphs almost never match word for word, so each answer is read into values first, and you decide what counts as the same value. For the tickets that means one vote per field. Answers that can't be read get no vote, and a null amount is a vote like any other. Voting this way, qwen's three samples got 440 fields right, against 429 for its temperature-0 answer. The vote fixed 33 fields and broke 22. On x8 (\"raise my card's contactless limit\") the temperature-0 answer said urgent; two of the three samples said not urgent, which is right. On x7 (a mortgage payment) it broke the other way: loan at temperature 0, but two samples said account.",
        "Three samples also tie. On x1 reasoning first, the samples said fraud, account and an answer that couldn't be read, so the tie went to the first one, which happened to be right.",
      ],
      mistake: "Voting on raw text, or with careless rules for what counts as equal. As text, two JSON answers that differ only in spacing are different answers. Careless rules cause errors too: on ticket x5, two of qwen's samples wrote the currency as the string \"null\" instead of null and outvoted the right answer. Read every answer into values, decide what counts as equal, and test those rules on labelled answers.",
      lab: { view: "sc-vote", label: "Four answers, one vote", task: "Find ticket x8 with no role, no examples, direct, no schema. Then find a case the vote broke. Was the temperature-0 answer there right by a narrow margin?" },
    },
    {
      heading: "When a vote helps, and when it can't",
      paragraphs: [
        "Suppose each answer is right with probability p, independently. If p is above one half, more answers make the majority right more often: at p = 0.7, one answer is right 70% of the time, a majority of 3 78.4%, of 9 90.1%, of 40 99.6%. This is Condorcet's jury theorem (1785). Below one half it runs the other way: at p = 0.4, 40 answers are right 10.2% of the time. A vote makes the majority stronger, whether it is right or wrong.",
        "Real samples aren't independent. They come from the same model and the same prompt, so they share its blind spots. For 6 of qwen's fields, all three samples repeated the temperature-0 answer's wrong value, and no number of votes would fix that. Wrong answers that all differ make voting easier, though. On GSM8K a wrong answer can be any number, so the right one only has to be the most common, not more than half.",
        "Each sample costs a full answer: k samples, k times the output tokens. The gains shrink as k grows. At p = 0.7, going from 9 to 40 answers adds 9.5 points for 31 more answers. Wang et al. found that accuracy levels off quickly, and suggest starting with 5 or 10 paths.",
      ],
      mistake: "Adding samples to a model that is wrong more often than right, or wrong the same way every time. The vote then grows the wrong majority, or changes nothing at k times the cost. Measure one answer's accuracy on labelled data first, and look at whether the errors differ from sample to sample.",
      lab: { view: "sc-jury", label: "When a vote helps", task: "Set the chance to 0.45, then 0.55, and watch the bars. Then set 20% of questions to always wrong: what is the best a vote can reach?" },
    },
    {
      heading: "Agreement says when to doubt",
      paragraphs: [
        "Wang et al. also found that the share of paths agreeing with the final answer goes with accuracy, so low agreement marks the answers the model is unsure of. It works on the tickets too. When all three samples agreed with qwen's temperature-0 answer, that answer was right 289 times out of 295. When none agreed, it was right 3 times out of 30.",
        "That gives a practical rule: keep the temperature-0 answer, sample a few more, and send the fields where they disagree to a person. That is 217 of qwen's 512 fields, and they hold 77 of its 83 errors; the 295 unanimous fields hold the other 6. SelfCheckGPT (Manakul et al. 2023) uses the same idea to find made-up facts: sentences the samples don't repeat are probably invented. It only needs sampled text, not the model's probabilities, so it works with any API.",
        "For gemma4:12b every sample agreed on every field, and every field was right. Its three extra samples per ticket cost three times the output of the answer itself, and they told us nothing we didn't already know.",
      ],
      lab: { view: "sc-review", label: "Which answers to check", task: "With qwen2.5-coder:1.5b, set the budget to 217 and read the fields sent first by agreement. How many are right answers that a person would check for nothing?" },
    },
    {
      heading: "Token probability answers a different question",
      paragraphs: [
        "One run already gives a confidence: the probability the model gave the value's tokens, multiplied together. It cost nothing extra, but it measures something else. On x1 reasoning first, qwen wrote \"transfer\" with probability 0.999 and urgent false with 0.958. Both are wrong, and none of its samples agreed with either. 35 of qwen's wrong fields had a probability above 0.9, all from reasoning-first prompts. By the time the model writes the value, its own reasoning has already decided it. The probability says how surely the value follows from the text before it, not whether the answer is right.",
        "As a filter it did worse: an AUC of 0.718 against agreement's 0.874. With the same 217 fields checked, it caught 52 errors where agreement caught 77. Agreement costs k runs and needs answers that can be compared. For free text, such as summaries or code, Chen et al.'s Universal Self-Consistency asks a model to pick the answer most consistent with the others.",
      ],
      mistake: "Reading a token's probability as the chance the answer is right. It is how strongly the model expected that token given everything before it, including reasoning that may already be wrong. Before routing answers by any confidence signal, check on labelled answers that it separates the right ones from the wrong ones.",
      lab: { view: "sc-review", label: "Which answers to check", task: "Switch the list to token probability at budget 217. Then find x1, reasoning first: where does each signal put it?" },
    },
  ],
  guided: "Before opening **Four answers, one vote**, guess whether one qwen2.5-coder:1.5b sample at temperature 0.8 gets more fields right than its temperature-0 answer, or fewer. Before **Which answers to check**, guess which signal catches more of qwen's wrong fields: how much its samples agree, or how probable its tokens were.",
  build: {
    id: "m08-self-consistency",
    title: "Vote over sampled answers, work out when a vote helps, and compare two confidence signals on the recorded tickets",
    packages: [],
    data: "m08",
    parts: [
      part("self-consistency", "p1", "Read each answer into values you can compare, and vote field by field: answers that can't be read get no vote, and a tie goes to the value seen first.", ["`x[\"currency\"].upper() if x[\"currency\"] else None` keeps null as null.", "`collections.Counter(values).most_common(1)[0][0]`: on a tie, most_common keeps the order values were first seen in."]),
      part("self-consistency", "p2", "Compute how often a majority of k independent answers is right, and how many answers it takes to reach a target.", ["`math.comb(k, r) * p ** r * (1 - p) ** (k - r)` is the chance exactly r are right: add it when `2 * r > k`, half of it when `2 * r == k`.", "`next((k for k in range(1, most + 1, 2) if majority(p, k) >= target), None)`."]),
      part("self-consistency", "p3", "Find a field's value in the answer text and give it the probability of the tokens that wrote it.", ["`list(re.finditer(r'\"%s\"\\s*:\\s*' % key, out))`; take the last match and `VALUE.match(out, last.end())`.", "A token from `pos` to `pos + n` overlaps the value if `pos < end and pos + n > start`."]),
      part("self-consistency", "p4", "Score both signals on qwen's 512 fields: agreement between samples and token probability, by AUC and by the errors each catches for the same review budget.", ["`sum(s is not None and s[j] == greedy[j] for s in samples)`.", "`sorted(range(len(scores)), key=lambda i: scores[i])` lists the answers least confident first, and Python's sort keeps ties in order."]),
    ],
  },
  local: [],
  checks: [
    { id: "m08-sc-vote", prompt: "Self-consistency samples several answers. What does it vote on?", options: ["The whole text of each answer", "The final answers read out of each one, made comparable; the most common wins", "The answer with the longest reasoning", "The answer whose tokens were most probable"], correctIndex: 1, explanation: "Reasoning paths rarely match word for word, so each is read into its final answer (a number, or one value per field). Wang et al. found this simple majority as good as weighting by probability." },
    { id: "m08-sc-when", prompt: "Each answer is right with probability 0.4, independently. What happens to the majority of 9 answers?", options: ["It is right about 90% of the time", "It stays at 40%", "It is right less often: about 27%", "It depends only on the temperature"], correctIndex: 2, explanation: "A vote strengthens whichever side has the majority. Above one half that is the right answer (0.7 → 90.1% with 9); below it, the wrong one (0.4 → 26.7%)." },
    { id: "m08-sc-review", prompt: "You can afford to check 217 of qwen2.5-coder:1.5b's 512 fields. Which fields should a person check?", options: ["The 217 with the lowest token probability", "The 217 where its samples at temperature 0.8 don't all agree with the temperature-0 answer", "217 chosen at random", "The 217 longest answers"], correctIndex: 1, explanation: "Disagreement caught 77 of the 83 wrong fields; lowest probability caught 52. Probability measures the next token given the text so far, and reasoning first made qwen confidently wrong 35 times." },
  ],
  oneSentence: "Self-consistency samples several answers, reads each into values and keeps the most common, which pays when each answer is right more often than not and its errors differ from sample to sample; how much the samples agree is also a confidence signal, better on these tickets than token probability, at k times the output.",
  deeper: [
    { label: "Wang et al. 2023, Self-consistency improves chain of thought reasoning in language models", url: "https://arxiv.org/abs/2203.11171", adds: "The method, results on arithmetic, commonsense and symbolic tasks for five models (Tables 2–3), how the number of paths and the sampling settings matter, and consistency as a confidence estimate." },
    { label: "Manakul et al. 2023, SelfCheckGPT", url: "https://arxiv.org/abs/2303.08896", adds: "Agreement between sampled answers used to detect hallucinated sentences, without access to the model's probabilities, compared with probability-based methods." },
    { label: "Chen et al. 2023, Universal self-consistency for large language model generation", url: "https://arxiv.org/abs/2311.17311", adds: "Self-consistency for free-form answers (summaries, code, open questions): a model picks the most consistent of the sampled answers." },
  ],
};
