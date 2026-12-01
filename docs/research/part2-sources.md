# Part II sources (and Module 01 additions)

Every number shown in these modules is computed by the site's own code, recorded from a real model
(labelled), or taken from the sources below. Checked 2026-11-25.

## Module 01 · anatomy, scale, training vs using

- **GPT-2 small config**: `n_embd 768`, `n_layer 12`, `n_head 12`, `n_positions 1024`, `vocab_size 50257`,
  tied input/output embeddings: https://huggingface.co/openai-community/gpt2/blob/main/config.json.
  Parameter count computed by `paramBreakdown` = 124,439,808 (matches the Hugging Face model total).
- **Llama 3 8B**: model card (https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md): 128K-token
  vocabulary, trained on sequences of 8,192 tokens, GQA, 15T+ pre-training tokens, 1.3M H100 GPU hours for 8B.
  Shape from the reference implementation (https://github.com/meta-llama/llama3/blob/main/llama/model.py):
  dim 4096, 32 layers, 32 heads, SwiGLU hidden size rule (`ffn_dim_multiplier` 1.3, `multiple_of` 1024 →
  14,336), 8 KV heads; vocab 128,256 (128,000 + 256 special tokens); untied output head.
  `paramBreakdown` = 8,030,261,248 (the published 8.03B).
- **GPT-3 175B**: Brown et al. 2020, Table 2.1 (https://arxiv.org/abs/2005.14165): 96 layers, d_model 12,288,
  96 heads, context 2,048, 300B training tokens. `paramBreakdown` ≈ 174.6B (the paper's 175B).
- **Compute estimates**: training ≈ 6·N·D FLOPs and inference ≈ 2·N FLOPs per token, Kaplan et al. 2020
  "Scaling Laws for Neural Language Models" (https://arxiv.org/abs/2001.08361), §2.1.

## Module 06 · text classification (deep lessons, 2026-12-01)

- **BANKING77** (Casanueva et al. 2020, https://arxiv.org/abs/2003.04807; data CC BY 4.0,
  https://github.com/PolyAI-LDN/task-specific-datasets): 13,083 queries, 77 intents, 10,003 train + 3,080 test. Our subset
  (`scripts/make-m06-banking-data.mjs`): 10 intents in confusable pairs, chosen before any model ran; 40 train + 20
  validation per intent from the training split (one training query also present in the test split was dropped, with
  duplicates), all 40 official test queries per intent. Paper Table 3, 10 examples per intent: BERT-FIXED 67.55, BERT-TUNED 83.42
  (read from the PDF text).
- **CPU methods** (`scripts/record-m06-encoders.mjs`; python:3.12-slim, torch 2.15.0, transformers 5.22.2,
  sentence-transformers 6.2.0, scikit-learn 1.7.2; 4 threads; nothing else running): majority 0.1000; TF-IDF 0.8075 (C = 10,000);
  MiniLM + head 0.8775 (C = 100); mpnet + head 0.9025 (C = 10); centroids 0.8650 / 0.8850; zero-shot MiniLM 0.6950 /
  0.6850 / 0.7600 (names / template / descriptions); nli-deberta-v3-small 0.3800 / 0.4250; Flan-T5 small 0.2125, base 0.6275;
  philschmid/BERT-Banking77 0.9325 among our 10 labels, 0.9050 among its 77 (card: 92.76% on the full test split);
  that it was trained on all 10,003 queries is inferred from the card naming BANKING77, not verified; the card lists no
  license, and we record only its predictions.
  C grid: 0.01–1,000 at first; extended to 10,000 for both feature sets after TF-IDF's validation choice landed on the edge
  (then test 0.8225; the extended grid's choice scores 0.8075, and that is what the lessons report).
- **LLMs** (`scripts/record-m06-llm.mjs`; Ollama 0.40.19, temperature 0, num_ctx 32768, top 20 log-probabilities, RTX 5080),
  names / descriptions / letters / few-shot: gemma4:12b 0.7500 / 0.8825 / 0.8850 / 0.8875; qwen2.5-coder:1.5b 0.5575 /
  0.7175 / 0.5350 / 0.5750. Label descriptions were written before any result and never tuned. A letter outside the top 20
  counts as probability 0, or as that query's lowest recorded value when a temperature is fitted (26% of gemma4's test cells).
- `scripts/make-m06-lesson-data.mjs` selects from the recordings into `data/m06.json`, the only file the page loads.
- **Calibration**: Guo et al. 2017 (https://arxiv.org/abs/1706.04599); **answer bias**: Zhao et al. 2021
  (https://arxiv.org/abs/2102.09690); **label noise**: Ying & Thomas 2022 (https://aclanthology.org/2022.insights-1.19/:
  "over 1,400 (14%) of the 10,003 training utterances may have been incorrectly labelled"; F1 +4.5% after removal). What was
  actually read: Ying & Thomas's abstract; BANKING77's Table 3; keyword hits only in Guo and Zhao, whose methods (including
  Zhao's content-free-input correction) are otherwise described from general knowledge. Yin et al. 2019: abstract read. FrugalGPT, Dror et al. 2018,
  Sentence-BERT, T5, Flan-T5 and conformal prediction: links checked, described from general knowledge, no numbers quoted.

## Module 06 · the 60 short tickets (live views)

- **Tickets**: 60 short banking support messages written for this lesson (5 labels × 12; 8 train / 4 test each).
- **MiniLM size**: all-MiniLM-L6-v2 (https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is a 6-layer,
  384-wide BERT (vocab 30,522, FFN 1,536): 22,713,216 weights from its config, the published "22.7M".
- **Head**: 5 × 384 + 5 = 1,925 weights, softmax regression, full-batch gradient descent from zero (our code).
  Measured: 20/20 held-out tickets with the default settings (epochs 200, lr 2).
- **Zero-shot**: cosine to label descriptions (our code, live MiniLM). Measured with the default descriptions:
  17/20 (misses: three transfer tickets).
- **Generative**: gemma4:12b via Ollama 0.40.18, temperature 0, `think: false`, recorded 2026-11-25 with
  `logprobs`/`top_logprobs: 5`; 20/20 correct. Latency is what the recording took on the owner's local GPU.
  Token counts (`prompt_eval_count` + `eval_count`) are gemma4's own.

## Module 05 · clustering and topics

- **Comments**: 78 short bank-customer comments written for this lesson (6 themes × 12–13, plus 5 off-topic).
- **UMAP**: McInnes, Healy & Melville 2018 (https://arxiv.org/abs/1802.03426), via `umap-js` 1.4.0 (MIT,
  https://github.com/PAIR-code/umap-js) with a seeded random source. Defaults chosen by measurement:
  n_neighbors 12, min_dist 0.1, seed 42. The default layout is precomputed (data/default-layout.json) so the
  browser shows exactly the clustering the topic names were recorded for.
- **HDBSCAN**: Campello, Moulavi & Sander 2013 (https://doi.org/10.1007/978-3-642-37456-2_14); our
  implementation follows scikit-learn's (https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html)
  and is compared with scikit-learn 1.5.2 on a fixed dataset (identical noise; at most one point on a tied
  boundary differs). GLOSH outlier scores: Campello et al. 2015 (https://doi.org/10.1145/2733381).
- **c-TF-IDF**: Grootendorst 2022, BERTopic (https://arxiv.org/abs/2203.05794), eq. tf(t,c) · log(1 + A / f(t)).
- **Default result**: 6 clusters matching the 6 themes + 4 outliers; topic names recorded from gemma4:12b
  (temperature 0, 2026-11-25).

## Module 06 · prompt engineering

- **Task**: 8 test tickets with hand-checked answers (category, amount, currency, urgent); 2 few-shot examples.
- **Experiment**: 16 combinations of role / few-shot / chain-of-thought / JSON schema × 8 tickets × 4 samples
  (sample 0 at temperature 0 with token log-probabilities, samples 1–3 at 0.8), recorded 2026-11-25 from
  gemma4:12b and qwen2.5-coder:1.5b via Ollama 0.40.18 (`think: false`, `num_ctx` 32768).
  Results: gemma4 32/32 fields and valid JSON in every combination; qwen 1.5B 20–31/32, with every schema
  combination always valid. The statements in the lesson are checked by `claims.test.ts`.
- **Structured outputs**: Ollama `format` with a JSON schema (https://ollama.com/blog/structured-outputs).
- **Chain-of-thought**: Wei et al. 2022 (https://arxiv.org/abs/2201.11903).
- **In-context (few-shot) learning**: Brown et al. 2020 (https://arxiv.org/abs/2005.14165).
