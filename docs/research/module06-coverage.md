# Module 06 coverage checklist (Text Classification)

Status: **all 8 lessons built (2026-12-01).** Checked against the owner's reference book (*Hands-On Large Language
Models*, ch. 4, in git-ignored `reference/`) as a **topic checklist only**: no text, figures, code or example data is
taken from it. Our data is BANKING77, not the book's movie reviews.

| Topic in the book (ch. 4) | Where we teach it |
| --- | --- |
| Confusion matrix, precision, recall, accuracy, F1, classification report | Lesson 1 `metrics` (listing `sk-report`) |
| Weighted vs macro average (the book says weighted treats classes equally; it is macro that does) | Lesson 1, a common mistake |
| Representation models: task-specific vs embedding models, both frozen | Lesson 2 `task-head` (listing `ready-made`) |
| Choosing a model: size, speed, training data, MTEB | Lesson 2 |
| Supervised classification on embeddings (logistic regression) | Lesson 3 `train-head` (listing `embed-head`) |
| TF-IDF + logistic regression as a strong classic baseline | Lessons 1 and 3 |
| Zero-shot with label embeddings, better label wording, NLI models | Lesson 4 `zero-shot` (listing `nli-zero-shot`) |
| Generative classification, T5 / Flan-T5, mapping text back to labels | Lesson 5 `generative` (Flan-T5 recorded, listing `gemma-letters` runs gemma4) |
| ChatGPT and preference tuning | Not taught here: Module 14 covers preference tuning. We prompt a local model instead of a paid API |

## Added beyond the book (primary sources)

- Intervals (Wilson), base rates and precision, unparsable answers counted as wrong → lesson 1.
- Regularisation chosen on validation, label budget with repeated draws → lesson 3.
- First-token ambiguity, letter answers, recency bias → lesson 5 (Zhao et al. 2021).
- Calibration, ECE, temperature scaling, risk–coverage → lesson 6 (Guo et al. 2017).
- Exact McNemar, paired bootstrap, cascades and threshold selection → lesson 7 (FrugalGPT, Dror et al. 2018).
- Label noise and a human-review policy → lesson 8 (Ying & Thomas 2022).

Not covered: fine-tuning the encoder (Module 13), constrained decoding (Module 08), multi-label classification.
