# Part I (Modules 01–03): verified facts and sources

Checked 2026-11-25 against the papers' own text (abstracts on arxiv.org, full text on ar5iv / the PDF).

## Model families and training paradigm

| Claim | Source |
|---|---|
| BERT is bidirectional: "jointly conditioning on both left and right context in all layers"; fine-tuned "with just one additional output layer". | Devlin et al. 2019, abstract — https://arxiv.org/abs/1810.04805 |
| BERT's masked-LM objective: mask 15% of WordPiece positions at random and predict them; a chosen token becomes `[MASK]` 80% of the time, a random token 10%, unchanged 10%. | BERT §3.1 — https://ar5iv.labs.arxiv.org/html/1810.04805 |
| BERT-Base: L=12 layers, H=768, A=12 heads, 110M parameters. | BERT §3 |
| GPT (2018) uses "a multi-layer Transformer decoder" for the language model; training "consists of two stages": a language model on a large corpus, then fine-tuning on a labelled task. | Radford et al. 2018, §3 (PDF text) — https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf |
| T5 frames every task as text-to-text and uses an "encoder-decoder Transformer implementation" following Vaswani et al. | Raffel et al. 2020, abstract and §2.1 — https://arxiv.org/abs/1910.10683 |
| The Transformer is "based solely on attention mechanisms". | Vaswani et al. 2017 — https://arxiv.org/abs/1706.03762 |

## Embeddings model used in the browser

| Claim | Source |
|---|---|
| all-MiniLM-L6-v2 maps text to a 384-dimensional dense vector; mean pooling (usage code); input longer than 256 word pieces is truncated; intended as a sentence and short-paragraph encoder; Apache-2.0. | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |
| MiniLM config: 6 layers, 12 heads, hidden size 384, 512 positions, vocab_size 30,522; its WordPiece vocabulary is BERT's (`bank` = 2924, `##ffa` = 20961 in both). | public/models/Xenova/all-MiniLM-L6-v2/config.json, tokenizer.json (checked) |
| Measured (MiniLM): `bank` vectors loan↔river 0.826, river↔river 0.902, loan↔deposited 0.806; search "I can't sign in to my account" ranks password 0.561, login 0.513, others ≤ 0.18. | computed with the model (node) |
| Browser copy: `Xenova/all-MiniLM-L6-v2`, `onnx/model_quantized.onnx` = 22,972,370 bytes, Apache-2.0. | Hugging Face API / file headers |

## Transformer internals (Module 03)

| Claim | Source |
|---|---|
| Attention(Q,K,V) = softmax(QKᵀ/√d_k)V; scaled because large dot products push softmax into regions with tiny gradients (dot product of unit-variance components has variance d_k). | Vaswani et al. §3.2.1 |
| Sinusoidal positions: PE(pos,2i)=sin(pos/10000^(2i/d)), PE(pos,2i+1)=cos(pos/10000^(2i/d)). | Vaswani et al. §3.5 |
| RoPE "encodes the absolute position with a rotation matrix" and "incorporates the explicit relative position dependency in self-attention". | Su et al. 2021 — https://arxiv.org/abs/2104.09864 |
| GQA uses "an intermediate (more than one, less than number of query heads) number of key-value heads" (generalises multi-query attention). | Ainslie et al. 2023 — https://arxiv.org/abs/2305.13245 |
| RMSNorm normalises by root mean square, drops LayerNorm's re-centering ("dispensable") and is "computationally simpler and thus more efficient". | Zhang & Sennrich 2019 — https://arxiv.org/abs/1910.07467 |
| FFN_SwiGLU(x) = (Swish₁(xW) ⊗ xV)W₂, Swish_β(x) = x·σ(βx); GLU variants replace the first linear layer + activation in the FFN. | Shazeer 2020 §2 — https://ar5iv.labs.arxiv.org/html/2002.05202 |
| GELU(x) = x·Φ(x), Φ = standard normal CDF (the lesson uses the common tanh approximation, labelled). | Hendrycks & Gimpel — https://arxiv.org/abs/1606.08415 |
| Mixtral 8x7B: 8 experts per layer, 2 per token; "47B parameters" of which "13B active" per token; config d_model 4096, ffn 14336, 32 layers, 8 KV heads, vocab 32000 (computed exactly: 46,702,792,704 total, 12,879,925,248 active). | Jiang et al. 2024 — https://arxiv.org/abs/2401.04088; https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json |
| Sparsely-gated MoE with a trainable router; Switch Transformer routes each token to 1 expert and adds an auxiliary load-balancing loss α·N·Σ fᵢ·Pᵢ. | Shazeer et al. 2017 — https://arxiv.org/abs/1701.06538; Fedus et al. 2021 — https://arxiv.org/abs/2101.03961 |
| Top-k sampling: "randomly sample from the k=10 most likely candidates". | Fan et al. 2018 §5.4 — https://ar5iv.labs.arxiv.org/html/1805.04833 |
| Nucleus (top-p) sampling: sample "from the dynamic nucleus of the probability distribution", "truncating the less reliable tail". | Holtzman et al. 2020 — https://arxiv.org/abs/1904.09751 |

## Deep lessons (Module 01)

| Claim | Source |
| --- | --- |
| Language modelling as P(next token \| previous tokens); one model doing many tasks. | Radford et al. 2019, §2 — https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf |
| N-gram models, smoothing and perplexity. | Jurafsky & Martin, SLP3 ch. 3 — https://web.stanford.edu/~jurafsky/slp3/3.pdf |
| Term-document matrices, cosine, TF-IDF. | Jurafsky & Martin, SLP3 ch. 6 — https://web.stanford.edu/~jurafsky/slp3/6.pdf |
| Scaled dot-product attention; encoder, decoder and encoder-decoder attention. | Vaswani et al. 2017, §3.1–3.2 — https://arxiv.org/abs/1706.03762 |
| N ≈ 12·L·d² for the blocks; forward ≈ 2N and training ≈ 6N FLOPs per token. | Kaplan et al. 2020, §2.1 — https://arxiv.org/abs/2001.08361 |
| Llama 3 8B: 32 layers, width 4,096, FFN 14,336, 32 heads, 8 KV heads; 15T+ training tokens. | Meta 2024, Table 3 and §3 — https://arxiv.org/abs/2407.21783 |
| Compute-optimal training: most earlier models were too large for their data. | Hoffmann et al. 2022 (Chinchilla) — https://arxiv.org/abs/2203.15556 |
| word2vec word vectors. | Mikolov et al. 2013 — https://arxiv.org/abs/1301.3781 |
| Sentence embeddings trained on pairs with mean pooling. | Reimers & Gurevych 2019 — https://arxiv.org/abs/1908.10084 |
| Contextual word vectors. | Peters et al. 2018 — https://arxiv.org/abs/1802.05365; Ethayarajh 2019 — https://arxiv.org/abs/1909.00512 |
| Attention as soft alignment in translation. | Bahdanau et al. 2015 — https://arxiv.org/abs/1409.0473 |
| InstructGPT: SFT ≈ 13k prompts, reward model ≈ 33k; 1.3B InstructGPT preferred to 175B GPT-3. | Ouyang et al. 2022 — https://arxiv.org/abs/2203.02155 |
| LoRA: train small added matrices, freeze the original weights. | Hu et al. 2021 — https://arxiv.org/abs/2106.09685 |
| T5-small ≈ 60M parameters; text-to-text with task prefixes. | Raffel et al. 2020 — https://arxiv.org/abs/1910.10683 (count printed by `deep/local/encdec.py`) |

All numbers in worked examples are printed by `src/subjects/01-intro-llms/deep/worked/*.py`; MiniLM values come from
the real model (`scripts/make-embedding-fixtures.mjs --deep-out`).

## Labelled as illustrative in the lessons

- Attention patterns (hand-designed heads) and next-token logits: a generative model is too heavy for the browser.
- Bag-of-Words: standard definition (word counts, order ignored); computed live.

## Corrections to the design

None: every design claim checked out. Detail added: BERT's 80/10/10 masking rule and BERT-Base size.

## How Models Learn (Module 05)

| Claim | Source |
| --- | --- |
| Next-token pre-training followed by fine-tuning. | Radford et al. 2018 (GPT-1) — https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf |
| Cross-entropy takes logits; ignore_index defaults to −100. | PyTorch docs, torch.nn.functional.cross_entropy — https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html |
| Hugging Face shifts `labels` inside causal-LM models; perplexity = exp(mean loss). | HF docs, Perplexity of fixed-length models — https://huggingface.co/docs/transformers/perplexity; also shown by `deep/local/hf-loss.py` (2.9948 both ways) |
| BERT masks about 15% of tokens. | Devlin et al. 2019, §3.1 — https://arxiv.org/abs/1810.04805 |
| GPT-2 initialises weights with std 0.02 (`initializer_range`). | GPT2Config in transformers 5.22.2 |
| Backpropagation. | Rumelhart, Hinton & Williams 1986 — https://www.nature.com/articles/323533a0 |
| Training ≈ 3× a forward pass (≈ 6N FLOPs per token). | Kaplan et al. 2020, §2.1 — https://arxiv.org/abs/2001.08361; measured: GPT-2 backward 556 ms vs forward 238 ms (2.3×, CPU) |

| Adam: running averages, bias correction, defaults β₁ 0.9, β₂ 0.999, ε 1e-8. | Kingma & Ba 2015 — https://arxiv.org/abs/1412.6980 |
| AdamW: decoupled weight decay differs from L2 under Adam. | Loshchilov & Hutter 2019 — https://arxiv.org/abs/1711.05101; checked by `deep/local/adamw-check.py` |
| GPT-3: Adam β₁ 0.9, β₂ 0.95, ε 1e-8; clip 1.0; warm-up 375M tokens; cosine to 10% over 260B tokens; weight decay 0.1; 175B lr 0.6 × 10⁻⁴, batch 3.2M. | Brown et al. 2020, Appendix B and Table 2.1 — https://arxiv.org/abs/2005.14165 (read 2026-11-27) |
| Llama 2: AdamW β₂ 0.95, eps 1e-5, 2,000 warm-up steps, cosine to 10%, weight decay 0.1, clip 1.0; lr 3.0 × 10⁻⁴ (7B, 13B), 1.5 × 10⁻⁴ (34B, 70B); 4M-token batches. | Touvron et al. 2023, §2.2 and Table 1 — https://arxiv.org/abs/2307.09288 |
| Llama 3 405B: AdamW, peak 8 × 10⁻⁵, 8,000 warm-up steps, cosine to 8 × 10⁻⁷ over 1.2M steps; batch 4M → 8M → 16M tokens. Betas, decay and clipping not stated in §3.4.1. | Llama 3 Herd of Models 2024, §3.4.1 — https://arxiv.org/abs/2407.21783 |
| PyTorch SGD momentum is v = βv + g (not the averaged form). | PyTorch docs, torch.optim.SGD; checked by `deep/local/sgd-momentum.py` (5.2e-18) |
| Gradient noise grows as training progresses; useful batch size grows with it. | McCandlish et al. 2018 — https://arxiv.org/abs/1812.06162 |
| Mixed-precision Adam: 2 + 2 + 4 + 4 + 4 = 16 bytes per parameter (fp16 weights and gradients, fp32 master, momentum, variance). | Rajbhandari et al. 2020 (ZeRO), §3.1 — https://arxiv.org/abs/1910.02054 |
| Master weights and loss scaling for fp16 training. | Micikevicius et al. 2018 — https://arxiv.org/abs/1710.03740 |
| Gradient checkpointing. | Chen et al. 2016 — https://arxiv.org/abs/1604.06174; measured on GPT-2 by `scripts/record-m05-memory.mjs` |
| fp16: 5 exponent + 10 mantissa bits, max 65,504; bf16: 8 + 7, fp32's range. | IEEE 754-2008 binary16; bfloat16 as implemented by PyTorch (rounding checked in the lab tests) |
| Dropout. | Srivastava et al. 2014 — https://jmlr.org/papers/v15/srivastava14a.html |
| Repeating data up to about 4 epochs costs LLMs little. | Muennighoff et al. 2023 — https://arxiv.org/abs/2305.16264 |
| Compute ≈ 6ND (non-embedding N in Kaplan); L(N) = (8.8 × 10¹³/N)^0.076, L(D) = (5.4 × 10¹³/D)^0.095, L(C_min) ∝ C^−0.050 (C_c 3.1 × 10⁸ PF-days); N_opt ∝ C^0.73; trends over more than seven orders of magnitude. | Kaplan et al. 2020, Eq. 1.1–1.3, 1.7–1.8, §2.1 — https://arxiv.org/abs/2001.08361 (PDF text read 2026-11-27) |
| Chinchilla: over 400 models; Table 1 (GPT-3 175B/300B, Gopher 280B/300B, Chinchilla 70B/1.4T); Table 2 exponents a = 0.50 / 0.49 / 0.46 vs Kaplan 0.73; Table 3 (1B → 20.2B tokens, 67B → 1.5T); Eq. 10: E 1.69, A 406.4, B 410.7, α 0.34, β 0.28; Appendix F FLOP count within 0.99–1.10× of 6ND (Table A4), Gopher 6.3 × 10²³ by it vs 5.76 × 10²³ in Rae et al.; Kaplan's fixed schedules, and runs "many being less than 100M parameters"; MMLU 67.5% (abstract), > 7 points over Gopher. | Hoffmann et al. 2022 — https://arxiv.org/abs/2203.15556 (PDF text read 2026-11-27) |
| Approach 3 re-fit: E 1.8172, A 482.01, B 2085.43, α 0.3478, β 0.3658 → about 20 tokens per parameter; the published fit implies about 70 and is inconsistent with Approaches 1–2 (early-stopped optimiser, rounded constants). Fitted to data partly reconstructed from Hoffmann's Figure 4. | Besiroglu et al. 2024, Eq. 3 and §3.3 — https://arxiv.org/abs/2404.10102 (PDF text read 2026-12-01) |
| Llama 3 scaling laws: IsoFLOPs 6 × 10¹⁸–10²² FLOPs, models 40M–16B; tokens N*(C) = A·C^α, (α, A) = (0.53, 0.29) (figure: 0.537, 0.299); predicts 402B on 16.55T tokens at 3.8 × 10²⁵; flagship 405B on 15.6T; smaller models trained "much longer than is compute-optimal"; 16,384 H100s at 400 TFLOPs/GPU, 41% MFU (Table 4). | Llama 3 Herd of Models 2024, §1, §3.2.1, §3.3 Table 4 — https://arxiv.org/abs/2407.21783 (PDF text read 2026-11-27) |
| Llama 3 8B and 70B: over 15T pre-training tokens; 1.3M and 6.4M H100 GPU hours. | Llama 3 model card — https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md |
| TrainingArguments defaults (lr 5e-05, linear schedule, warmup_steps 0 or a float ratio, weight_decay 0.0 excluding bias and LayerNorm, β₂ 0.999, ε 1e-08, max_grad_norm 1.0, optim adamw_torch_fused, 3 epochs, bf16 and gradient_checkpointing False); EarlyStoppingCallback(patience 1). | transformers 5.22.2, read from the dataclass fields and help text (2026-11-27) |
| Fixed-window neural language model (the recap's design). | Bengio et al. 2003 — https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf, Eq. 1: concatenated word features, tanh, softmax; direct connections optional (PDF text read 2026-12-01) |

All Module 05 numbers come from `scripts/record-m05-training.mjs`, `scripts/record-m05-runs.mjs`, `scripts/record-m05-memory.mjs`,
`scripts/record-m05-recap.mjs` (GPT-2 small and a tiny GPT on *Pride and Prejudice*, Project Gutenberg #1342),
`scripts/record-m05-scaling.mjs` (twelve Gutenberg novels: 1342, 158, 161, 105, 121, 141, 1260, 768, 1400, 98, 145, 766) or are computed in the page / by `src/subjects/05-how-models-learn/deep/worked/*.py`. The 2 → 3 → 2
network in the backprop lab, the three-step chain-rule graph, the one-weight (w − 3)² example and the ravine L = ½(w₁² + 20w₂²) are toys, labelled as such.
