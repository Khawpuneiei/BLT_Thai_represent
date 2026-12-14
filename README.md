# BLT-Thai: how does a byte-level model represent Thai?

**Status: planned.** This is the experiment plan. There is no code and there are no results yet.

This small project runs the released **BLT-1B** (Byte Latent Transformer) on parallel Thai and English sentences, without any further training, and looks at how Thai is represented inside the model. Thai is a useful test case: each Thai character takes 3 bytes in UTF-8, and Thai has no spaces between words.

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

- [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus): parallel Thai and English sentences, for E1 to E4
- [Belebele](https://huggingface.co/datasets/facebook/belebele): 300 questions with the same IDs in both languages, for E5
- [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp): silver labels for Thai words and character clusters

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
