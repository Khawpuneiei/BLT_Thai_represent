import argparse
import collections
import hashlib
import importlib.metadata
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .common import Journal, atomic_json, canonical, digest_bytes, digest_file, read_json, write_array

MODELS = ("qwen", "blt", "bolmo")
DEFAULT_ROOT = "/mnt/d/BLT-Thai"


def gpu_inventory():
    cmd = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free",
           "--format=csv,noheader,nounits"]
    output = subprocess.check_output(cmd, text=True)
    return [{"index": int(i), "uuid": uid, "name": name, "free_mib": int(free)}
            for line in output.splitlines()
            for i, uid, name, free in [[v.strip() for v in line.split(",")]]]


def resources_at(root, names=(*MODELS, "dolma")):
    downloaded = read_json(root / "resources.json")
    catalog_path = root / "catalog.json"
    r = read_json(catalog_path) if catalog_path.exists() else dict(downloaded)
    for name, item in downloaded.items():
        if name in r and item["revision"] != r[name]["revision"]:
            raise ValueError(f"Revision mismatch for {name}")
        r[name] = item
    for name in names:
        if not Path(r[name]["path"]).is_dir():
            raise ValueError(f"Missing snapshot {name}. Run scripts/fetch-resources.py")
    return r


def run_path(root, name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Run name must contain only letters, digits, underscores or hyphens")
    return root / "runs" / name


def fingerprint(resources, data):
    package = Path(__file__).parent
    code = {p.name: digest_file(p) for p in sorted(package.glob("*.py"))}
    versions = {p: importlib.metadata.version(p) for p in
                ("torch", "transformers", "pythainlp", "scikit-learn", "xlstm", "datasets")}
    revisions = {k: v["revision"] for k, v in resources.items()}
    manifest = {"code": code, "versions": versions, "revisions": revisions,
                "data_sha256": digest_bytes(canonical(data).encode()), "seed": 42}
    return digest_bytes(canonical(manifest).encode()), manifest


def valid_pair(journal, key, run):
    if not journal.valid(key, run):
        return False
    try:
        model, split, ident = key.split("/")
        folder = run / "features" / model / split
        meta = read_json(folder / (ident + ".json"))
        return digest_file(folder / (ident + ".npy")) == meta["array_sha256"]
    except (KeyError, ValueError, OSError):
        return False


def smoke(adapter):
    import numpy as np
    samples = ["ฉันไปโรงเรียน A🙂", "A short English sentence 120.50."]
    checks = []
    for text in samples:
        pooled, states, spans = adapter.features(text, units=True)
        assert spans[0][0] == 0 and spans[-1][1] == len(text.encode())
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        assert states.shape[0] == pooled.shape[0] == len(adapter.layers) + 1
        assert states.shape[1] == len(spans)
        assert np.isfinite(states).all() and np.isfinite(pooled).all()
        bits = adapter.score("Text:\n", text)
        assert np.isfinite(bits) and bits > 0
        checks.append({"text": text, "layers": int(states.shape[0]), "units": len(spans),
                       "hidden_size": int(states.shape[-1]), "bits": bits})
    choices = adapter.choices({"passage": "A cat sleeps.", "question": "What sleeps?",
                               "choices": ["cat", "dog", "bird", "fish"]})
    assert len(choices) == 4 and all(np.isfinite(choices))
    return {"checks": checks, "choice_scores": choices}


def worker(args, root, run):
    import numpy as np
    import psutil
    import torch
    from .adapters import Adapter
    data = read_json(root / "data" / "pilot.json")
    resources = resources_at(root, ("qwen",) if args.model == "qwen" else
                             ("blt",) if args.model == "blt" else ("bolmo", "dolma"))
    fp, _ = fingerprint(resources, data)
    journal = Journal(run / "progress.sqlite", fp)
    model = args.model
    e0key = model + "/e0"
    pairs = [(split, row) for split in ("train", "test") for row in data[split]]
    missing = [(split, row) for split, row in pairs
               if not valid_pair(journal, f"{model}/{split}/{row['id']}", run)]
    questions = [q for q in data["belebele"]
                 if not journal.valid(f"{model}/belebele/{q['id']}", run)]
    e0valid = journal.valid(e0key, run)
    if not missing and not questions and e0valid and not args.smoke_only:
        print(f"{model} inference already complete", flush=True)
        journal.close()
        return 0
    started = time.time()
    adapter = None
    failures = 0
    try:
        print(f"Loading {model}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        adapter = Adapter(model, resources, run / "offload" / model)
        if not e0valid or args.smoke_only:
            journal.mark(e0key, "running")
            try:
                result = smoke(adapter)
                result.update({"elapsed_s": time.time() - started,
                               "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
                               "rss_mib": psutil.Process().memory_info().rss / 2**20})
                dest = run / "features" / model / "e0.json"
                atomic_json(dest, result)
                journal.mark(e0key, "completed", dest.relative_to(run), digest_file(dest))
                print(f"{model} E0 passed", flush=True)
            except Exception as exc:
                journal.mark(e0key, "failed", error=str(exc))
                raise
        if args.smoke_only:
            return 0
        for number, (split, row) in enumerate(missing, 1):
            ident = row["id"]
            key = f"{model}/{split}/{ident}"
            folder = run / "features" / model / split
            journal.mark(key, "running")
            try:
                th, states, spans_th = adapter.features(row["th"], units=True)
                en, _, spans_en = adapter.features(row["en"])
                bits_th = adapter.score("Text:\n", row["th"])
                bits_en = adapter.score("Text:\n", row["en"])
                array = np.concatenate([th, en, states], axis=1)
                if not np.isfinite(array).all():
                    raise ValueError("Nonfinite activations")
                array_sha = write_array(folder / (ident + ".npy"), array)
                meta = {"id": ident, "spans_th": spans_th, "spans_en": spans_en,
                        "bits_th": bits_th, "bits_en": bits_en, "array_sha256": array_sha}
                dest = folder / (ident + ".json")
                atomic_json(dest, meta)
                journal.mark(key, "completed", dest.relative_to(run), digest_file(dest))
                print(f"{model} pair {number}/{len(missing)} {split} {ident}", flush=True)
                del th, en, states, array
            except Exception as exc:
                failures += 1
                journal.mark(key, "failed", error=traceback.format_exc())
                print(f"{key} failed: {exc}", flush=True)
                torch.cuda.empty_cache()
        for q in questions:
            key = f"{model}/belebele/{q['id']}"
            journal.mark(key, "running")
            try:
                result = {}
                for lang in ("th", "en"):
                    scores = adapter.choices(q[lang])
                    result[lang] = {"scores": scores, "predicted": max(range(4), key=scores.__getitem__),
                                    "answer": q[lang]["answer"]}
                dest = run / "features" / model / "belebele" / (q["id"] + ".json")
                atomic_json(dest, result)
                journal.mark(key, "completed", dest.relative_to(run), digest_file(dest))
                print(f"{model} Belebele {q['id']}", flush=True)
            except Exception as exc:
                failures += 1
                journal.mark(key, "failed", error=traceback.format_exc())
                print(f"{key} failed: {exc}", flush=True)
                torch.cuda.empty_cache()
        atomic_json(run / "metrics" / model / "runtime.json",
                    {"elapsed_s": time.time() - started, "failed_items": failures,
                     "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
                     "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                     "rss_mib_at_end": psutil.Process().memory_info().rss / 2**20,
                     "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES")})
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        if adapter:
            adapter.close()
        journal.close()
    return int(failures > 0)


def launch(args, root, run):
    data = read_json(root / "data" / "pilot.json")
    required = set(args.models) | ({"dolma"} if "bolmo" in args.models else set())
    resources = resources_at(root, required)
    fp, manifest = fingerprint(resources, data)
    run.mkdir(parents=True, exist_ok=True)
    check = Journal(run / "progress.sqlite", fp)
    check.close()
    atomic_json(run / "manifest.json", {"fingerprint": fp, **manifest})
    failed = []
    for model in args.models:
        gpus = gpu_inventory()
        gpu = max(gpus, key=lambda g: g["free_mib"])
        if gpu["free_mib"] < (9500 if model == "blt" else 5500):
            print(f"{model} blocked: only {gpu['free_mib']} MiB free", flush=True)
            failed.append(model)
            continue
        env = os.environ.copy()
        env.update({"CUDA_VISIBLE_DEVICES": gpu["uuid"],
                    "BLT_GPU_BUDGET_MIB": str(min(11000, gpu["free_mib"] - 700)),
                    "HF_HOME": str(root / "cache" / "huggingface"),
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "HF_MODULES_CACHE": "/root/.cache/blt-thai/modules",
                    "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                    "MKL_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1"})
        log = run / "logs" / (model + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "blt_thai", "_worker", "--root", str(root),
               "--run", args.run, "--model", model]
        if args.command == "smoke":
            cmd.append("--smoke-only")
        print(f"{model}: GPU {gpu['index']} ({gpu['free_mib']} MiB free), log {log}", flush=True)
        with open(log, "a", encoding="utf-8") as f:
            proc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode:
            failed.append(model)
            print(f"{model} failed with exit code {proc.returncode}", flush=True)
        elif args.command != "smoke":
            try:
                from .metrics import compute
                compute(run, model, data)
            except Exception:
                traceback.print_exc()
                failed.append(model)
    if args.command != "smoke":
        from .report import report
        report(run)
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["preflight", "prepare", "smoke", "run", "resume",
                                            "status", "report", "review", "_worker"])
    parser.add_argument("--root", default=os.environ.get("BLT_ROOT", DEFAULT_ROOT))
    parser.add_argument("--run", default="pilot-001")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--review-file")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    run = run_path(root, args.run)
    if args.command == "preflight":
        print("Root", root, "free GiB", round(shutil.disk_usage(root).free / 2**30, 1))
        print("GPUs", gpu_inventory())
        print("Resources", resources_at(root))
        return 0
    if args.command == "prepare":
        from .data import prepare
        prepare(root, resources_at(root))
        return 0
    if args.command == "_worker":
        return worker(args, root, run)
    if args.command in ("smoke", "run", "resume"):
        return launch(args, root, run)
    if args.command == "status":
        db = sqlite3.connect(f"file:{run / 'progress.sqlite'}?mode=ro", uri=True)
        for status, n in db.execute("SELECT status,COUNT(*) FROM items GROUP BY status"):
            print(status, n)
        for row in db.execute("SELECT key,status,error FROM items WHERE status IN ('failed','running')"):
            print(row)
        db.close()
        return 0
    if args.command == "report":
        from .report import report
        report(run)
        return 0
    if args.command == "review":
        from .metrics import reviewed_metrics
        data = read_json(root / "data" / "pilot.json")
        path = Path(args.review_file) if args.review_file else root / "annotations" / "review_100.jsonl"
        for model in args.models:
            reviewed_metrics(run, model, data, path)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
