"""Compare saved pilot probes with a second logistic optimizer on selected layers."""
import argparse
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blt_thai.common import atomic_json, read_json
from blt_thai.metrics import load_probe, read_rows, score_classifier

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=("qwen", "blt", "bolmo"))
parser.add_argument("--run", default="pilot-001")
args = parser.parse_args()
root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
run = root / "runs" / args.run
data = read_json(root / "data" / "pilot.json")
train = read_rows(run, args.model, "train", data["train"])
test = read_rows(run, args.model, "test", data["test"])
layers = np.load(train[0]["array"], mmap_mode="r").shape[0]
results = []
for layer in sorted({0, layers // 2, layers - 1}):
    x, y, _ = load_probe(train, layer)
    xt, yt, _ = load_probe(test, layer)
    with open(run / "metrics" / args.model / f"probe-{layer:02d}.pkl", "rb") as f:
        saved = pickle.load(f)
    old = score_classifier(yt, saved.predict(xt.copy()))
    # Match the regularization strength of the averaged SGD logistic objective.
    model = make_pipeline(StandardScaler(copy=False), LogisticRegression(
        C=1 / (1e-3 * len(y)), class_weight="balanced", max_iter=300, tol=1e-5))
    model.fit(x, y)
    new = score_classifier(yt, model.predict(xt))
    results.append({"layer": layer, "sgd": old, "lbfgs": new,
                    "lbfgs_iterations": int(model[-1].n_iter_[0])})
    print(args.model, results[-1], flush=True)
atomic_json(run / "metrics" / args.model / "optimizer-check.json", results)
