# Reproducing the pilot

The pilot runs E0–E5 with frozen BLT, Bolmo and Qwen3 weights. E6 and human-reviewed evaluation are follow-up work. No model weights are trained. Logistic probes are trained on SCB-MT train only.

## Environment

The tested host uses Windows, Ubuntu 24.04 in WSL2 and one RTX 3060 12 GB at a time. The launcher picks the GPU with the most free VRAM and leaves other GPU services running. It requires WSL GPU support, Python 3.12 with venv, network access during setup and enough space for model snapshots and feature files. Model snapshots and run outputs live under `D:\\BLT-Thai` through `/mnt/d/BLT-Thai`. The Python environment lives in the WSL filesystem under `/root/.venvs/blt-thai`.

The bootstrap installs CUDA PyTorch 2.6 and the pinned packages. Its full resolved environment is saved in `logs/pip-freeze.txt`. Bolmo loads code from its pinned snapshot. Review the upstream code before using it in a new environment.

From the repository root in WSL

~~~bash
bash scripts/bootstrap-wsl.sh
export HF_HOME=/mnt/d/BLT-Thai/cache/huggingface
export HF_DATASETS_CACHE=/mnt/d/BLT-Thai/cache/datasets
export CUDA_HOME=/root/.venvs/blt-thai/lib/python3.12/site-packages/nvidia/cuda_runtime
/root/.venvs/blt-thai/bin/python scripts/fetch-resources.py
/root/.venvs/blt-thai/bin/python scripts/convert-blt-bf16.py
/root/.venvs/blt-thai/bin/python scripts/activate-blt-conversion.py
/root/.venvs/blt-thai/bin/python scripts/prepare-data.py
/root/.venvs/blt-thai/bin/python -m blt_thai preflight
/root/.venvs/blt-thai/bin/python -m blt_thai run
~~~

The downloader initializes `catalog.json` from the bundled [pilot catalog](../configs/pilot-001-catalog.json) and saves local snapshot paths in `resources.json`. Keep both files. To use a different set of revisions, create the catalog before downloading and use a separate `BLT_ROOT`. The optional `scripts/pin-resources.py` can create a catalog for an existing setup. If revisions disagree, reconcile them before starting a new run.

The BLT conversion streams its FP32 hash embedding into BF16 shards. This avoids mapping the original 15.4 GB file in a memory-limited WSL instance. The original snapshot is retained. Activation verifies shard checksums and records both paths in `resources.json`. Repeating conversion verifies completed shards and resumes unfinished work.

Bolmo imports xLSTM's optional CUDA support even when using its Triton mLSTM backend. The CUDA runtime wheel installed with PyTorch supplies the include and library paths for this import. Set `CUDA_HOME` as shown. A full CUDA toolkit is needed if an xLSTM CUDA extension is compiled.

## Windows commands

From PowerShell in the repository

~~~powershell
.\scripts\run-wsl.ps1 -Action preflight
.\scripts\run-wsl.ps1 -Action run
.\scripts\run-wsl.ps1 -Action status
.\scripts\run-wsl.ps1 -Action resume
.\scripts\run-wsl.ps1 -Action report
~~~

To run a single model use `-Models qwen`, `-Models blt` or `-Models bolmo`. Use `-Run pilot-002` for a new run. Keep the code, package versions, data and revision catalog unchanged when resuming. A fingerprint prevents mixing incompatible results.

## Verify and analyze the saved run

From WSL at the repository root

~~~bash
PY=/root/.venvs/blt-thai/bin/python
PYTHONDONTWRITEBYTECODE=1 "$PY" scripts/verify-run.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "$PY" scripts/refit-probes.py
PYTHONDONTWRITEBYTECODE=1 "$PY" scripts/summarize-results.py
PYTHONDONTWRITEBYTECODE=1 "$PY" scripts/prioritize-review.py
~~~

The verifier checks expected journal entries, feature checksums, offsets and saved probes. The supplemental L-BFGS fits use the saved features and resume per layer. They are stored separately from the original SGD probes. The `review` command below currently scores the original SGD probes.

The published snapshot is in [results/pilot-001](../results/pilot-001). Full features, model weights and per-layer probe files remain under the local data root.

The completed pilot had an RSS metadata unit correction. The original worker wrote bytes into a field named `rss_mib_at_end`. The corrected worker writes MiB. The one-time migration preserved the original source, manifest, journal and runtime metadata under `runs/pilot-001/provenance/rss-units-fix`. It changed no inference features or scores. Fresh runs need no migration.

## Checkpoints

Each completed pair has an activation array and JSON metadata under `runs/<run>/features`. Each Belebele question is saved separately. A SQLite journal records progress and checksums. An interrupted or corrupt item is recomputed on resume. Reports and per-layer probes are saved under `metrics`. Inspect `logs/<model>.log` for errors. Run one launcher at a time for a given run directory.

Model snapshots are cached by Hugging Face and downloads can be restarted. The launcher checks available GPU memory before starting each model. If a model is blocked, free GPU memory and run resume. Offloading may use disk and slow execution.

## Human review

The generated `annotations/review_100.jsonl` starts with PyThaiNLP suggestions. Follow `annotations/LABEL_GUIDELINES_TH.md`, save an edited copy in UTF-8 and retain the IDs and original text. Then run

~~~powershell
.\scripts\run-wsl.ps1 -Action review -ReviewFile "D:\BLT-Thai\annotations\reviewed.jsonl"
~~~

This scores accepted and corrected items using saved features and probes. Other statuses are excluded. One reviewer provides a reviewed sample for exploratory analysis.

The optional `scripts/prioritize-review.py` writes `review_priority.jsonl` with 20 suggested items to inspect first. It compares two automatic tokenizers and checks for boundaries inside Thai Character Clusters. Its flags are heuristic. Edit a copy of `review_100.jsonl` by ID and review all 100 items if possible.

## Measurement details

- The fixed seed is 42. SCB sampling uses the first 30,000 rows of each split, stratified by source after filtering and deduplication. Both languages are limited to 512 UTF-8 bytes per sentence.
- E1 compares interior model unit ends with lexical word ends from PyThaiNLP. The random baseline samples the same number of interior byte positions. Character and TCC cut rates include all interior model boundaries.
- E2 scores text after a separately encoded `Text:\\n` prefix. Bolmo combines the two output forms for each byte. Scores depend on the tokenization and context conventions.
- E3 pools the main transformer states over units containing text. Layer 0 is the input to the first main layer. Centering uses training means. Retrieval is reported in both directions.
- E4 excludes partial-character and sentence-final ends. The probe is a standardized logistic-loss classifier trained with SGD. The baseline uses final character and byte length. Each model has its own units.
- E5 compares answer-letter probabilities in a fixed prompt. The 30 aligned questions give wide confidence intervals. Results are exploratory and model training data differ.

## Tests

~~~bash
PYTHONDONTWRITEBYTECODE=1 /root/.venvs/blt-thai/bin/python -m unittest discover -s tests -v
~~~

The tests cover UTF-8 alignment, checkpoint corruption, metrics and human-reviewed scoring. The launcher also runs E0 on each model before processing the pilot.

## Attribution

[SCB-MT](https://huggingface.co/datasets/pythainlp/scb_mt_enth_2020) and [Belebele](https://huggingface.co/datasets/facebook/belebele) list CC BY-SA 4.0 on their dataset cards. Cite the cards and original papers when publishing results. Keep raw data, checkpoints and model weights out of Git. Model links are listed in the root README.
