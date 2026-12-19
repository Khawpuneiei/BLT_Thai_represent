"""Verify saved pilot artifacts and journal checksums without loading a model."""
import argparse
import os
import pickle
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from blt_thai.common import digest_file, read_json

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="pilot-001")
args = parser.parse_args()
root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
run = root / "runs" / args.run
data = read_json(root / "data" / "pilot.json")
db = sqlite3.connect(f"file:{run / 'progress.sqlite'}?mode=ro", uri=True)
entries = {key: (status, path, sha) for key, status, path, sha in
           db.execute("SELECT key,status,path,sha FROM items")}
db.close()
errors = []

def check_item(key):
    if key not in entries or entries[key][0] != "completed":
        errors.append(f"{key}: incomplete")
        return None
    _, rel, sha = entries[key]
    path = run / rel
    if not path.is_file() or digest_file(path) != sha:
        errors.append(f"{key}: checksum mismatch")
        return None
    return path

for model in ("qwen", "blt", "bolmo"):
    check_item(f"{model}/e0")
    layers = None
    for split in ("train", "test"):
        for example in data[split]:
            key = f"{model}/{split}/{example['id']}"
            path = check_item(key)
            if not path:
                continue
            meta = read_json(path)
            array = path.with_suffix(".npy")
            if not array.is_file() or digest_file(array) != meta["array_sha256"]:
                errors.append(f"{key}: array checksum mismatch")
                continue
            shape = np.load(array, mmap_mode="r").shape
            if len(shape) != 3 or shape[1] != len(meta["spans_th"]) + 2:
                errors.append(f"{key}: unexpected array shape {shape}")
            if layers is None:
                layers = shape[0]
            elif shape[0] != layers:
                errors.append(f"{key}: layer count changed")
            for lang in ("th", "en"):
                spans = meta[f"spans_{lang}"]
                if (not spans or spans[0][0] != 0 or spans[-1][1] != len(example[lang].encode())
                        or any(a[1] != b[0] for a, b in zip(spans, spans[1:]))):
                    errors.append(f"{key}: invalid {lang} offsets")
    for question in data["belebele"]:
        check_item(f"{model}/belebele/{question['id']}")
    metrics = run / "metrics" / model
    if not (metrics / "summary.json").is_file():
        errors.append(f"{model}: missing summary")
    if layers is not None:
        for layer in range(layers):
            if not (metrics / f"layer-{layer:02d}.json").is_file():
                errors.append(f"{model}: missing layer {layer}")
            probe = metrics / f"probe-{layer:02d}.pkl"
            if not probe.is_file():
                errors.append(f"{model}: missing probe {layer}")
            else:
                # Probes are trusted files generated locally by the pilot.
                with open(probe, "rb") as f:
                    pickle.load(f)
    print(model, "layers", layers, flush=True)
if errors:
    print("\n".join(errors[:50]), flush=True)
    raise SystemExit(f"{len(errors)} integrity errors")
print("All expected artifacts verified", flush=True)
