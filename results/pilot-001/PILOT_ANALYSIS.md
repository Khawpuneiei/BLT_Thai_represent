# Pilot analysis

These are exploratory results on the fixed SCB-MT validation sample. Layer peaks are selected on the evaluation sample and may be optimistic.

## Layer results

| Model | Best raw retrieval@1 | Best centered retrieval@1 | Best SGD probe balanced accuracy | Baseline at probe peak | Probe test units |
|---|---:|---:|---:|---:|---:|
| qwen | 0.435 (L24) | 0.660 (L1) | 0.901 (L22) | 0.739 | 3550 |
| blt | 0.555 (L15) | 0.855 (L15) | 0.793 (L19) | 0.668 | 170 |
| bolmo | 0.085 (L12) | 0.380 (L12) | 0.861 (L14) | 0.886 | 239 |

Retrieval is the mean of the two directions. Layer 0 is the input to the first main layer. Each model uses its own units, so probe sample sizes and class balance can differ.

## Probe optimizer check

The supplemental L-BFGS probes use the same train/test split and regularization as SGD. Differences below compare the two solvers at each corresponding layer.

| Model | L-BFGS peak balanced accuracy | Baseline at peak | Converged | Mean absolute difference | Max absolute difference |
|---|---:|---:|---:|---:|---:|
| qwen | 0.894 (L22) | 0.739 | 29/29 | 0.014 | 0.030 |
| blt | 0.766 (L12) | 0.668 | 26/26 | 0.026 | 0.090 |
| bolmo | 0.849 (L8) | 0.886 | 17/17 | 0.017 | 0.050 |

## Runtime

| Model | Inference seconds | Peak allocated VRAM (MiB) |
|---|---:|---:|
| qwen | 172.4 | 3347 |
| blt | 260.8 | 9060 |
| bolmo | 211.6 | 3170 |

## Limitations

- SGD probes used a 40-epoch cap. The L-BFGS check shows that some layer scores depend on the solver.
- Training samples come from the first 30,000 SCB-MT train rows, which contain only two source groups after filtering. Validation spans more groups.
- PyThaiNLP boundaries are automatic labels. The 100 human-review items remain pending until a reviewer edits them.
- The 30 Belebele questions have wide intervals. Models differ in pretraining data and architecture.
- E2 uses separately encoded prefixes. Bolmo uses marginal byte probabilities over its two boundary forms.
- E6 remains outside the pilot.
