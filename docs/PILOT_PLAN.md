# Pilot protocol

## Scope

Run E0–E5 with frozen BLT-1B, Bolmo-1B and Qwen3-1.7B-Base. Fit only the small evaluation probes. Use 256 SCB-MT training pairs, 100 validation pairs and 30 aligned Thai/English Belebele questions. The fixed seed is 42. E6 is outside this pilot.

## Procedure

1. Pin model and dataset revisions with `configs/pilot-001-catalog.json`. Download snapshots and prepare the fixed sample. Record revisions, code hashes, package versions and the data hash in the run manifest.
2. Run E0 on each model to check byte offsets, layer shapes, finite activations and answer scores. Load one model at a time on the available GPU.
3. Run E1 on validation pairs for unit counts, Thai boundary alignment and a matched random baseline. Run E2 for paired sentence bit costs with a fixed prefix.
4. Save pooled states and Thai unit states for E3 retrieval, CKA and language identification. Fit E4 word-boundary probes on training sentences and evaluate on validation sentences against the final-character and length baseline. Check sensitivity with a separate L-BFGS fit.
5. Run E5 by scoring the four answer letters for each aligned question. Report accuracy with Wilson intervals.
6. Verify every saved item and its checksum. Resume incomplete items from the journal. Generate reports and retain per-layer results.

## Human review

Review all 100 validation items in `D:\BLT-Thai\annotations\review_100.jsonl`. Start with the 20 IDs in `review_priority.jsonl`. Two pilot items have automatic boundaries inside a Thai Character Cluster. Other priorities include disagreements between tokenizers, names, numbers and mixed scripts. Follow the [Thai guide](../annotations/LABEL_GUIDELINES_TH.md). Save edits in a separate file and score them using the `review` action. Until then all scores use automatic labels.

## Interpretation

The sample is drawn from the first 30,000 rows of each SCB-MT split after filtering and deduplication. Training covers two source groups. The model-specific units and pretraining data differ. Layer peaks are selected on validation and can be optimistic. Thirty Belebele questions provide limited precision. The [pilot analysis](../results/pilot-001/PILOT_ANALYSIS.md) records optimizer sensitivity and additional limits.

See [reproduction instructions](REPRODUCE.md) for commands, file locations and recovery.
