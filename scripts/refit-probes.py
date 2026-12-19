"""Refit logistic probes with L-BFGS to check the pilot's SGD results."""
import argparse
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from blt_thai.common import atomic_json, digest_file, read_json
from blt_thai.metrics import load_probe, read_rows, save_pickle, score_classifier

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="pilot-001")
parser.add_argument("--models", nargs="+", choices=("qwen", "blt", "bolmo"),
                    default=["qwen", "blt", "bolmo"])
args = parser.parse_args()
root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
run = root / "runs" / args.run
data = read_json(root / "data" / "pilot.json")
fingerprint = {"run": read_json(run / "manifest.json")["fingerprint"],
               "script": digest_file(__file__), "solver": "lbfgs", "alpha": 0.001,
               "max_iter": 1000, "tol": 0.0001}
for name in args.models:
    out = run / "metrics" / name / "lbfgs"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and read_json(manifest) != fingerprint:
        raise ValueError(f"Incompatible probe checkpoints at {out}")
    atomic_json(manifest, fingerprint)
    train = read_rows(run, name, "train", data["train"])
    test = read_rows(run, name, "test", data["test"])
    layers = np.load(train[0]["array"], mmap_mode="r").shape[0]
    results = []
    for layer in range(layers):
        result_path = out / f"layer-{layer:02d}.json"
        model_path = out / f"probe-{layer:02d}.pkl"
        if result_path.exists() and model_path.exists():
            results.append(read_json(result_path))
            continue
        x, y, _ = load_probe(train, layer)
        xt, yt, _ = load_probe(test, layer)
        probe = make_pipeline(StandardScaler(copy=False), LogisticRegression(
            C=1 / (0.001 * len(y)), class_weight="balanced", max_iter=1000, tol=0.0001))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            probe.fit(x, y)
        scores = score_classifier(yt, probe.predict(xt))
        baseline = read_json(run / "metrics" / name / f"layer-{layer:02d}.json")["baseline"]
        result = {"layer": layer, "scores": scores, "baseline": baseline,
                  "balanced_accuracy_minus_baseline": scores["balanced_accuracy"] - baseline["balanced_accuracy"],
                  "f1_minus_baseline": scores["f1"] - baseline["f1"],
                  "iterations": int(probe[-1].n_iter_[0]),
                  "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught)}
        save_pickle(model_path, probe)
        atomic_json(result_path, result)
        results.append(result)
        print(name, "L-BFGS", layer + 1, "/", layers, flush=True)
        del x, xt, probe
    atomic_json(out / "summary.json", results)
