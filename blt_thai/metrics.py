"""Metrics computed from saved activations. No model inference is required."""
import json
import math
import os
import pickle
import unicodedata
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, read_records
from .data import SEED, byte_offsets, token_boundaries


def lexical(char):
    return unicodedata.category(char)[0] in "LNM"


def word_ends(text, words):
    ends = token_boundaries(text, words)
    return {end for word, end in zip(words, ends) if word and lexical(word[-1]) and end < len(text.encode())}


def probe_units(text, spans, words):
    offsets = byte_offsets(text)
    chars = {offset: text[i - 1] for i, offset in enumerate(offsets) if i}
    ends = word_ends(text, words)
    result = []
    for i, (start, end) in enumerate(spans):
        char = chars.get(end)
        if char and lexical(char) and end < offsets[-1]:
            result.append((i, int(end in ends), char, end - start))
    return result


def f1_counts(pred, gold):
    return [len(pred & gold), len(pred - gold), len(gold - pred)]


def f1_from_counts(counts):
    tp, fp, fn = map(int, counts)
    return 2 * tp / max(1, 2 * tp + fp + fn)


def boundary_metrics(rows, word_override=None):
    import random
    totals = np.zeros(3, dtype=np.int64)
    random_totals = np.zeros(3, dtype=np.int64)
    units = {"th": 0, "en": 0, "mid_character": 0, "mid_cluster": 0, "boundaries": 0}
    ratios = []
    for row in rows:
        text = row["th"]
        words = (word_override or {}).get(row["id"], row["words"])
        gold = word_ends(text, words)
        char_ends = set(byte_offsets(text))
        cluster_ends = set(token_boundaries(text, row["clusters"]))
        predicted = {b for _, b in row["spans_th"] if b < len(text.encode())}
        units["th"] += len(row["spans_th"])
        units["en"] += len(row["spans_en"])
        units["boundaries"] += len(predicted)
        units["mid_character"] += len(predicted - char_ends)
        units["mid_cluster"] += len(predicted - cluster_ends)
        totals += f1_counts(predicted, gold)
        rng = random.Random(f"{SEED}:{row['id']}")
        population = list(range(1, len(text.encode())))
        random_pred = set(rng.sample(population, min(len(predicted), len(population))))
        random_totals += f1_counts(random_pred, gold)
        if row["spans_en"]:
            ratios.append(len(row["spans_th"]) / len(row["spans_en"]))
    return {**units, "mean_th_en_unit_ratio": float(np.mean(ratios)) if ratios else None,
            "aggregate_th_en_unit_ratio": units["th"] / max(1, units["en"]),
            "mid_character_rate": units["mid_character"] / max(1, units["boundaries"]),
            "mid_cluster_rate": units["mid_cluster"] / max(1, units["boundaries"]),
            "word_boundary_f1": f1_from_counts(totals),
            "random_byte_boundary_f1": f1_from_counts(random_totals)}


def cosine_matrix(a, b):
    def norm(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return norm(a) @ norm(b).T


def linear_cka(x, y):
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    k, l = x @ x.T, y @ y.T
    return float(np.sum(k * l) / max(float(np.linalg.norm(k) * np.linalg.norm(l)), 1e-12))


def wilson(correct, n):
    if not n:
        return [None, None]
    z, p = 1.959963984540054, correct / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [center - half, center + half]


def score_classifier(y, pred):
    from sklearn.metrics import balanced_accuracy_score, f1_score
    return {"balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0))}


def save_pickle(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_rows(root, model, split, examples):
    root = Path(root)
    rows = []
    for ex in examples:
        meta = read_json(root / "features" / model / split / (ex["id"] + ".json"))
        rows.append({**ex, **meta, "array": root / "features" / model / split / (ex["id"] + ".npy")})
    return rows


def load_pooled(rows, layer):
    return np.stack([np.array(np.load(r["array"], mmap_mode="r")[layer, :2], dtype=np.float32)
                     for r in rows])


def load_probe(rows, layer, overrides=None):
    xs, ys, bases = [], [], []
    for row in rows:
        words = (overrides or {}).get(row["id"], row["words"])
        units = probe_units(row["th"], row["spans_th"], words)
        if not units:
            continue
        indices = [i for i, _, _, _ in units]
        arr = np.load(row["array"], mmap_mode="r")
        xs.append(np.array(arr[layer, np.array(indices) + 2], dtype=np.float32))
        ys.extend(y for _, y, _, _ in units)
        bases.extend({"last=" + c: 1.0, "log_length": math.log1p(n)} for _, _, c, n in units)
    return np.concatenate(xs), np.asarray(ys), bases


def compute(root, model, data):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    root = Path(root)
    train = read_rows(root, model, "train", data["train"])
    test = read_rows(root, model, "test", data["test"])
    layers = np.load(train[0]["array"], mmap_mode="r").shape[0]
    out = root / "metrics" / model
    out.mkdir(parents=True, exist_ok=True)
    e1 = boundary_metrics(test)
    ratios = [r["bits_th"] / r["bits_en"] for r in test if r["bits_en"] > 0]
    e2 = {"mean_paired_th_en_ratio": float(np.mean(ratios)),
          "median_paired_th_en_ratio": float(np.median(ratios)),
          "mean_bits_th": float(np.mean([r["bits_th"] for r in test])),
          "mean_bits_en": float(np.mean([r["bits_en"] for r in test])),
          "bits_per_byte_th": sum(r["bits_th"] for r in test) / sum(len(r["th"].encode()) for r in test),
          "bits_per_byte_en": sum(r["bits_en"] for r in test) / sum(len(r["en"].encode()) for r in test)}
    layer_metrics = []
    for layer in range(layers):
        dest = out / f"layer-{layer:02d}.json"
        if dest.exists():
            layer_metrics.append(read_json(dest))
            continue
        tr, te = load_pooled(train, layer), load_pooled(test, layer)
        a, b = te[:, 0], te[:, 1]
        raw = cosine_matrix(a, b)
        centered_a = a - tr[:, 0].mean(axis=0)
        centered_b = b - tr[:, 1].mean(axis=0)
        centered = cosine_matrix(centered_a, centered_b)
        def retrieval(sim):
            truth = np.arange(len(sim))
            return [float(np.mean(sim.argmax(axis=1) == truth)),
                    float(np.mean(sim.argmax(axis=0) == truth))]
        lx, ly = tr.reshape(-1, tr.shape[-1]), np.tile([0, 1], len(tr))
        lang = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500, random_state=SEED))
        lang.fit(lx, ly)
        lang_acc = float(lang.score(te.reshape(-1, te.shape[-1]), np.tile([0, 1], len(te))))
        del tr, te, lx
        x, y, base = load_probe(train, layer)
        xt, yt, baset = load_probe(test, layer)
        if len(set(y)) < 2 or len(set(yt)) < 2:
            raise ValueError("Insufficient boundary classes for probe")
        vectorizer = DictVectorizer(sparse=False)
        bx = vectorizer.fit_transform(base)
        bt = vectorizer.transform(baset)
        baseline = LogisticRegression(class_weight="balanced", max_iter=500, random_state=SEED)
        baseline.fit(bx, y)
        baseline_scores = score_classifier(yt, baseline.predict(bt))
        probe = make_pipeline(StandardScaler(copy=False), SGDClassifier(
            loss="log_loss", alpha=1e-3, max_iter=40, tol=1e-3,
            class_weight="balanced", random_state=SEED, average=True))
        probe.fit(x, y)
        prediction = probe.predict(xt)
        scores = score_classifier(yt, prediction)
        scores["balanced_accuracy_minus_baseline"] = scores["balanced_accuracy"] - baseline_scores["balanced_accuracy"]
        scores["f1_minus_baseline"] = scores["f1"] - baseline_scores["f1"]
        save_pickle(out / f"probe-{layer:02d}.pkl", probe)
        entry = {"layer": layer, "retrieval_at_1": retrieval(raw),
                 "centered_retrieval_at_1": retrieval(centered),
                 "linear_cka": linear_cka(a, b), "language_id_accuracy": lang_acc,
                 "probe": scores, "baseline": baseline_scores,
                 "train_units": len(y), "test_units": len(yt)}
        atomic_json(dest, entry)
        layer_metrics.append(entry)
        print(f"{model} metrics layer {layer + 1}/{layers}", flush=True)
        del x, xt, probe
    questions = [read_json(root / "features" / model / "belebele" / (q["id"] + ".json"))
                 for q in data["belebele"]]
    e5 = {}
    for lang in ("th", "en"):
        correct = sum(q[lang]["predicted"] == q[lang]["answer"] for q in questions)
        e5[lang] = {"correct": correct, "n": len(questions), "accuracy": correct / len(questions),
                    "wilson_95": wilson(correct, len(questions))}
    result = {"model": model, "n_train_pairs": len(train), "n_test_pairs": len(test),
              "e1": e1, "e2": e2, "e3_e4_layers": layer_metrics, "e5": e5}
    atomic_json(out / "summary.json", result)
    return result


def reviewed_metrics(root, model, data, review_path):
    """Evaluate completed human edits against the saved features and probes."""
    root = Path(root)
    reviews = read_records(review_path)
    known = {r["id"]: r for r in data["test"]}
    overrides, statuses = {}, {}
    for item in reviews:
        ident, status = item["id"], item["review_status"]
        if ident not in known or ident in statuses:
            raise ValueError("Unknown or duplicate review ID")
        statuses[ident] = status
        if status in ("accepted", "corrected"):
            tokens = item["human_tokens"] if status == "corrected" else known[ident]["words"]
            token_boundaries(known[ident]["th"], tokens)
            overrides[ident] = tokens
    if not overrides:
        raise ValueError("No accepted or corrected reviews")
    subset = [r for r in data["test"] if r["id"] in overrides]
    rows = read_rows(root, model, "test", subset)
    result = {"reviewed": len(subset), "excluded": len(data["test"]) - len(subset),
              "e1": boundary_metrics(rows, overrides), "e4": []}
    for path in sorted((root / "metrics" / model).glob("probe-*.pkl")):
        layer = int(path.stem.split("-")[-1])
        # These files are produced locally by this program.
        with open(path, "rb") as f:
            probe = pickle.load(f)
        x, y, _ = load_probe(rows, layer, overrides)
        if len(set(y)) == 2:
            result["e4"].append({"layer": layer, **score_classifier(y, probe.predict(x))})
    atomic_json(root / "metrics" / model / "human-reviewed.json", result)
    return result
