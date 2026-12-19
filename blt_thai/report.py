import csv
from pathlib import Path

from .common import read_json
from .metrics import wilson


def report(run):
    run = Path(run)
    dest = run / "reports"
    dest.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for model in ("qwen", "blt", "bolmo"):
        path = run / "metrics" / model / "summary.json"
        if path.exists():
            summaries[model] = read_json(path)
    lines = ["# BLT-Thai pilot report", "",
             "SCB-MT validation and aligned Belebele questions. Results are exploratory.", "",
             "## Completion", "",
             "| Model | Train pairs | Test pairs | Belebele per language |",
             "|---|---:|---:|---:|"]
    for model, s in summaries.items():
        lines.append(f"| {model} | {s['n_train_pairs']} | {s['n_test_pairs']} | {s['e5']['th']['n']} |")
    if not summaries:
        lines.append("| No completed models | | | |")
    lines += ["", "## E1–E2", "",
              "| Model | TH/EN units | Mid-character | Mid-cluster | Word F1 | Random F1 | TH/EN bits |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for model, s in summaries.items():
        a, b = s["e1"], s["e2"]
        lines.append(f"| {model} | {a['mean_th_en_unit_ratio']:.3f} | {a['mid_character_rate']:.3f} | "
                     f"{a['mid_cluster_rate']:.3f} | {a['word_boundary_f1']:.3f} | "
                     f"{a['random_byte_boundary_f1']:.3f} | {b['mean_paired_th_en_ratio']:.3f} |")
    lines += ["", "## E5", "",
              "| Model | Thai accuracy (95% Wilson CI) | English accuracy (95% Wilson CI) |",
              "|---|---|---|"]
    for model, s in summaries.items():
        def display(lang):
            v = s["e5"][lang]
            lo, hi = v["wilson_95"]
            return f"{v['correct']}/{v['n']} ({v['accuracy']:.3f}, {lo:.3f}–{hi:.3f})"
        lines.append(f"| {model} | {display('th')} | {display('en')} |")
    lines += ["", "## Interpretation", "",
              "E1 uses PyThaiNLP silver boundaries. Random boundaries are sampled uniformly over interior bytes with the same count.",
              "E2 scores each target after the same separately encoded prefix. Bolmo scores marginal byte probabilities by summing both boundary forms.",
              "E3 uses mean-pooled main-layer states, bidirectional cosine retrieval and language means fitted on training pairs. CKA is linear and centered.",
              "E4 predicts lexical word ends at valid character-aligned unit ends. The baseline sees the final character and unit byte length. The probe uses logistic loss.",
              "E5 selects the most likely answer letter. The small sample has wide uncertainty.",
              "Models differ in training data and architecture. Probes show decodable information, not causal use. SCB-MT translations may be imperfect.",
              "The pilot uses the first 30,000 rows per SCB split for stratified sampling and excludes texts over 512 UTF-8 bytes.",
              "E6 and human-reviewed scores remain separate follow-up work.", ""]
    (dest / "PILOT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    with open(dest / "layers.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "layer", "retrieval_th_en", "retrieval_en_th",
                         "centered_th_en", "centered_en_th", "cka", "language_accuracy",
                         "probe_balanced_accuracy", "probe_f1", "baseline_balanced_accuracy",
                         "baseline_f1", "accuracy_delta", "f1_delta"])
        for model, s in summaries.items():
            for m in s["e3_e4_layers"]:
                p, b = m["probe"], m["baseline"]
                writer.writerow([model, m["layer"], *m["retrieval_at_1"], *m["centered_retrieval_at_1"],
                                 m["linear_cka"], m["language_id_accuracy"], p["balanced_accuracy"],
                                 p["f1"], b["balanced_accuracy"], b["f1"],
                                 p["balanced_accuracy_minus_baseline"], p["f1_minus_baseline"]])
    if summaries:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for model, s in summaries.items():
            ms = s["e3_e4_layers"]
            x = [m["layer"] for m in ms]
            axes[0].plot(x, [sum(m["retrieval_at_1"]) / 2 for m in ms], label=model)
            axes[1].plot(x, [sum(m["centered_retrieval_at_1"]) / 2 for m in ms], label=model)
            axes[2].plot(x, [m["probe"]["balanced_accuracy_minus_baseline"] for m in ms], label=model)
        for ax, title in zip(axes, ["Retrieval@1", "Centered retrieval@1", "Probe accuracy minus baseline"]):
            ax.set_title(title)
            ax.set_xlabel("Layer")
            ax.legend()
        fig.tight_layout()
        fig.savefig(dest / "layers.png", dpi=150)
        plt.close(fig)
