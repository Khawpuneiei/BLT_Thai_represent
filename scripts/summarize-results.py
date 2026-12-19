"""Create an interpretation summary from completed pilot metrics."""
import csv
import json
import os
from pathlib import Path

root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
run = root / "runs" / os.environ.get("BLT_RUN", "pilot-001")
lines = ["# Pilot analysis", "",
         "These are exploratory results on the fixed SCB-MT validation sample. "
         "Layer peaks are selected on the evaluation sample and may be optimistic.", "",
         "## Layer results", "",
         "| Model | Best raw retrieval@1 | Best centered retrieval@1 | Best SGD probe balanced accuracy | "
         "Baseline at probe peak | Probe test units |",
         "|---|---:|---:|---:|---:|---:|"]
models = {}
for name in ("qwen", "blt", "bolmo"):
    path = run / "metrics" / name / "summary.json"
    if not path.exists():
        continue
    s = json.loads(path.read_text("utf-8"))
    layers = s["e3_e4_layers"]
    def avg(m, field):
        return sum(m[field]) / 2
    raw = max(layers, key=lambda m: avg(m, "retrieval_at_1"))
    centered = max(layers, key=lambda m: avg(m, "centered_retrieval_at_1"))
    probe = max(layers, key=lambda m: m["probe"]["balanced_accuracy"])
    lines.append(f"| {name} | {avg(raw, 'retrieval_at_1'):.3f} (L{raw['layer']}) | "
                 f"{avg(centered, 'centered_retrieval_at_1'):.3f} (L{centered['layer']}) | "
                 f"{probe['probe']['balanced_accuracy']:.3f} (L{probe['layer']}) | "
                 f"{probe['baseline']['balanced_accuracy']:.3f} | {probe['test_units']} |")
    models[name] = s
lines += ["", "Retrieval is the mean of the two directions. Layer 0 is the input to the first main layer. "
          "Each model uses its own units, so probe sample sizes and class balance can differ.", "",
          "## Probe optimizer check", "",
          "The supplemental L-BFGS probes use the same train/test split and regularization as SGD. "
          "Differences below compare the two solvers at each corresponding layer.", "",
          "| Model | L-BFGS peak balanced accuracy | Baseline at peak | Converged | "
          "Mean absolute difference | Max absolute difference |",
          "|---|---:|---:|---:|---:|---:|"]
optimizer_rows = []
for name, s in models.items():
    p = run / "metrics" / name / "lbfgs" / "summary.json"
    if not p.exists():
        lines.append(f"| {name} | pending | | | | |")
        continue
    rows = json.loads(p.read_text("utf-8"))
    sgd = {row["layer"]: row["probe"]["balanced_accuracy"] for row in s["e3_e4_layers"]}
    peak = max(rows, key=lambda row: row["scores"]["balanced_accuracy"])
    diffs = [abs(row["scores"]["balanced_accuracy"] - sgd[row["layer"]]) for row in rows]
    converged = sum(row["converged"] for row in rows)
    for row in rows:
        optimizer_rows.append({"model": name, "layer": row["layer"],
                               "sgd_balanced_accuracy": sgd[row["layer"]],
                               "lbfgs_balanced_accuracy": row["scores"]["balanced_accuracy"],
                               "lbfgs_f1": row["scores"]["f1"],
                               "baseline_balanced_accuracy": row["baseline"]["balanced_accuracy"],
                               "baseline_f1": row["baseline"]["f1"],
                               "iterations": row["iterations"], "converged": row["converged"]})
    lines.append(f"| {name} | {peak['scores']['balanced_accuracy']:.3f} (L{peak['layer']}) | "
                 f"{peak['baseline']['balanced_accuracy']:.3f} | {converged}/{len(rows)} | "
                 f"{sum(diffs) / len(diffs):.3f} | {max(diffs):.3f} |")
lines += ["", "## Runtime", "", "| Model | Inference seconds | Peak allocated VRAM (MiB) |",
          "|---|---:|---:|"]
for name in models:
    p = run / "metrics" / name / "runtime.json"
    if p.exists():
        r = json.loads(p.read_text("utf-8"))
        lines.append(f"| {name} | {r['elapsed_s']:.1f} | {r['peak_vram_mib']:.0f} |")
lines += ["", "## Limitations", "",
          "- SGD probes used a 40-epoch cap. The L-BFGS check shows that some layer scores depend on the solver.",
          "- Training samples come from the first 30,000 SCB-MT train rows, which contain only two source groups after filtering. Validation spans more groups.",
          "- PyThaiNLP boundaries are automatic labels. The 100 human-review items remain pending until a reviewer edits them.",
          "- The 30 Belebele questions have wide intervals. Models differ in pretraining data and architecture.",
          "- E2 uses separately encoded prefixes. Bolmo uses marginal byte probabilities over its two boundary forms.",
          "- E6 remains outside the pilot.", ""]
out = run / "reports" / "PILOT_ANALYSIS.md"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines), encoding="utf-8")
if optimizer_rows:
    with (out.parent / "lbfgs-layers.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(optimizer_rows[0]))
        writer.writeheader()
        writer.writerows(optimizer_rows)
print(out)
