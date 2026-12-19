# How does a byte-level language model represent Thai?

**BLT matched Thai sentences to their English translations most often in this pilot.** Its best layer retrieved the correct translation in 85.5% of searches after centering. Qwen3 answered the most Thai reading questions correctly, with 17 out of 30. The two tasks measure different abilities.

Thai letters take three bytes each in UTF-8, and written Thai usually omits spaces between words. We compared how two byte-level models and a token-based model segment Thai, encode meaning and answer questions. We kept all three models frozen.

## Pilot results

We ran E0–E5 using 256 SCB-MT sentence pairs to fit probes and estimate language means, 100 separate validation pairs and 30 matched Belebele questions in each language. All three models passed E0, and we verified 1,161 checkpoint entries.

### Segmentation, encoding cost and reading comprehension

| Model | Mean TH/EN units | Mean TH/EN bits | Thai word-boundary F1 | Thai QA | English QA |
|---|---:|---:|---:|---:|---:|
| BLT-1B | 2.557x | 1.594x | 0.018 | 7/30 | 11/30 |
| Bolmo-1B | 3.520x | 2.018x | 0.045 | 10/30 | 14/30 |
| Qwen3-1.7B | 2.164x | 1.363x | 0.514 | 17/30 | 24/30 |

For each translation pair, we divided the Thai count by the English count and averaged the ratios. BLT used **2.56 times as many patches** for Thai and assigned Thai sentences **1.59 times as many bits** on average. Bolmo also uses patches. Qwen3 uses tokens.

In Thai text, 93.8% of BLT's internal patch boundaries and 95.1% of Bolmo's fell inside a UTF-8 character, compared with 1.3% of Qwen3's token boundaries. Both byte-level models scored below a matched random byte baseline on word-boundary F1. The reference boundaries come from PyThaiNLP and still await human review.

### Translation retrieval and word-boundary probes

| Model | Best raw retrieval@1 | Best centered retrieval@1 | Best probe balanced accuracy (SGD) | Baseline | Eligible Thai units |
|---|---:|---:|---:|---:|---:|
| BLT-1B | 55.5% (L15) | 85.5% (L15) | 79.3% (L19) | 66.8% | 170 |
| Bolmo-1B | 8.5% (L12) | 38.0% (L12) | 86.1% (L14) | 88.6% | 239 |
| Qwen3-1.7B | 43.5% (L24) | 66.0% (L1) | 90.1% (L22) | 73.9% | 3,550 |

Retrieval@1 measures how often the closest sentence among 100 candidates was the correct translation, averaged across both directions. Centering subtracts each language's training mean. BLT's score at layer 15 rose by **30 percentage points** after centering. We selected peak layers on validation, so these estimates may be optimistic.

The probes predicted word endings only at eligible character boundaries. The baseline used the last character and unit length. BLT and Qwen3 exceeded their baselines, while Bolmo fell short. The number of eligible units varied substantially across models. All 72 L-BFGS fits converged in a separate check, but BLT's best layer shifted from 19 to 12.

![Layer-by-layer translation retrieval before and after centering, and SGD probe balanced accuracy relative to baseline](results/pilot-001/layers.png)

The [full report](results/pilot-001/PILOT_REPORT.md) includes 95% confidence intervals for the 30-question sample. See the [layer analysis](results/pilot-001/PILOT_ANALYSIS.md), [per-layer scores](results/pilot-001/layers.csv) and [optimizer comparison](results/pilot-001/lbfgs-layers.csv) for the underlying results.

### Reproduce the pilot

Follow the [pilot protocol](docs/PILOT_PLAN.md) and [Windows/WSL setup instructions](docs/REPRODUCE.md). The [Thai annotation guide](annotations/LABEL_GUIDELINES_TH.md) covers the 100 validation sentences awaiting review. A [Thai summary](results/pilot-001/README.md) is available.

## Questions

| | Question | Experiment |
|---|---|---|
| RQ1 | How does BLT split Thai into patches, and do patches line up with characters, character clusters or words? | E1 |
| RQ2 | How many more bits does the model need for a Thai sentence than for its English translation? | E2 |
| RQ3 | At which layers do Thai and English sentences with the same meaning come closest? | E3 |
| RQ4 | Can Thai word boundaries be read from the hidden states, and at which layer? | E4 |
| RQ5 | Does Thai reading comprehension match what the representations suggest? | E5 |

## Hypotheses, written before any run

- **H1, patches.** BLT uses clearly more patches per sentence for Thai than for English, and some patch boundaries fall inside characters or character clusters. Lee et al. (2026) report that BLT's parity is worse for abugida scripts, a group that includes Thai, than for Latin scripts (3.38 vs 2.36).
- **H2, cost.** The Thai to English cost ratio is larger for BLT and Bolmo than for Qwen3, which was trained on many more languages.
- **H3, shared space.** In Qwen3, Thai and English are closest in the middle layers. In BLT the similarity may stay low at every layer. Removing each language's mean vector should help matching.
- **H4, words.** Word-boundary information gets clearer from the early to the middle layers, even when patches do not match words.

## Models

| Model | Type | Unit seen by the main layers |
|---|---|---|
| [BLT-1B](https://huggingface.co/itazap/blt-1b-hf) | Byte-level, patches set by entropy | Patch |
| [Bolmo-1B](https://huggingface.co/allenai/Bolmo-1B) | Byte-level, learned boundaries | Patch |
| [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | Token-based (BPE), multilingual | Token |

The target hardware is one RTX 3060 with 12 GB, loading one model at a time in bf16.

## Data

We sampled from the first 30,000 rows of each [SCB-MT](https://huggingface.co/datasets/pythainlp/scb_mt_enth_2020) split for E1–E4. Only two source groups contributed to probe training. [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp) supplied word and character-cluster boundaries. E5 used [Belebele](https://huggingface.co/datasets/facebook/belebele).

The proposed full study would use [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) for E1–E4 and 300 matched Belebele questions for E5. E6 remains a follow-up experiment.

## Experiments

| | Method | Measures |
|---|---|---|
| E0 | Check byte offsets, patch lengths and hook shapes | Pass or fail |
| E1 | Compare patch and token boundaries with Thai units | Units per sentence, Thai/English parity, share of mid-character and mid-cluster cuts, word-boundary F1 against random boundaries |
| E2 | Score each sentence after the same prefix | Bits per sentence, Thai/English ratio on paired sentences |
| E3 | Mean-pool hidden states at every layer | Retrieval@1 before and after centering, linear CKA, language-ID probe |
| E4 | Logistic-regression probe for "this unit ends at a word boundary", split by sentence | Balanced accuracy and F1, minus a baseline that only sees the last character and unit length |
| E5 | Belebele by answer log-likelihood | Accuracy with 95% CI, Thai and English |
| E6 (optional) | Give BLT patches that follow Thai words or clusters | Bits per byte, retrieval@1 |

## Limits

- The three models were trained on different data, so a difference between them cannot be credited to architecture alone. Comparing OLMo-2-1B with Bolmo-1B, which was built from it, would be a cleaner test and is a planned extension.
- PyThaiNLP word boundaries are automatic labels, not human ones.
- A probe shows that information can be read from a layer, not that the model uses it. Activation patching is the next step for that.
- In E6, unusual patches are unfamiliar input for BLT, so a worse score would not prove that linguistic units are bad.

## References

- Pagnoni et al. [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871)
- Lee et al. [Equity with Efficiency: An Empirical Study of Tokenizers for Multilingual LLMs](https://arxiv.org/abs/2606.15044)
- Minixhofer et al. [Bolmo: Byteifying the Next Generation of Language Models](https://arxiv.org/abs/2512.15586)
- Libovický et al. [On the Language Neutrality of Pre-trained Multilingual Representations](https://arxiv.org/abs/2004.05160)
- Wu et al. [The Semantic Hub Hypothesis](https://arxiv.org/abs/2411.04986)
- Kaplan et al. [From Tokens to Words: On the Inner Lexicon of LLMs](https://arxiv.org/abs/2410.05864)
- Hewitt and Liang. [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368)
