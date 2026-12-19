# BLT-Thai pilot report

SCB-MT validation and aligned Belebele questions. Results are exploratory.

## Completion

| Model | Train pairs | Test pairs | Belebele per language |
|---|---:|---:|---:|
| qwen | 256 | 100 | 30 |
| blt | 256 | 100 | 30 |
| bolmo | 256 | 100 | 30 |

## E1–E2

| Model | TH/EN units | Mid-character | Mid-cluster | Word F1 | Random F1 | TH/EN bits |
|---|---:|---:|---:|---:|---:|---:|
| qwen | 2.164 | 0.013 | 0.399 | 0.514 | 0.112 | 1.363 |
| blt | 2.557 | 0.938 | 0.938 | 0.018 | 0.120 | 1.594 |
| bolmo | 3.520 | 0.951 | 0.951 | 0.045 | 0.121 | 2.018 |

## E5

| Model | Thai accuracy (95% Wilson CI) | English accuracy (95% Wilson CI) |
|---|---|---|
| qwen | 17/30 (0.567, 0.392–0.726) | 24/30 (0.800, 0.627–0.905) |
| blt | 7/30 (0.233, 0.118–0.409) | 11/30 (0.367, 0.219–0.545) |
| bolmo | 10/30 (0.333, 0.192–0.512) | 14/30 (0.467, 0.302–0.639) |

## Interpretation

E1 uses PyThaiNLP silver boundaries. Random boundaries are sampled uniformly over interior bytes with the same count.
E2 scores each target after the same separately encoded prefix. Bolmo scores marginal byte probabilities by summing both boundary forms.
E3 uses mean-pooled main-layer states, bidirectional cosine retrieval and language means fitted on training pairs. CKA is linear and centered.
E4 predicts lexical word ends at valid character-aligned unit ends. The baseline sees the final character and unit byte length. The probe uses logistic loss.
E5 selects the most likely answer letter. The small sample has wide uncertainty.
Models differ in training data and architecture. Probes show decodable information, not causal use. SCB-MT translations may be imperfect.
The pilot uses the first 30,000 rows per SCB split for stratified sampling and excludes texts over 512 UTF-8 bytes.
E6 and human-reviewed scores remain separate follow-up work.
