"""Download public model snapshots and pin all upstream revisions."""
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
root.mkdir(parents=True, exist_ok=True)
lock = root / "resources.json"
api = HfApi()
resources = json.loads(lock.read_text("utf-8")) if lock.exists() else {}
catalog_path = root / "catalog.json"
if not catalog_path.exists():
    bundled = Path(__file__).resolve().parents[1] / "configs" / "pilot-001-catalog.json"
    temp = catalog_path.with_suffix(".tmp")
    temp.write_bytes(bundled.read_bytes())
    temp.replace(catalog_path)
catalog = json.loads(catalog_path.read_text("utf-8"))
for key, item in resources.items():
    if key in catalog and item["revision"] != catalog[key]["revision"]:
        raise ValueError(f"Existing resource {key} differs from the catalog")


def save():
    temp = lock.with_suffix(".tmp")
    temp.write_text(json.dumps(resources, indent=2), encoding="utf-8")
    temp.replace(lock)


models = {
    "qwen": "Qwen/Qwen3-1.7B-Base",
    "blt": "itazap/blt-1b-hf",
    "bolmo": "allenai/Bolmo-1B",
    "dolma": "allenai/dolma2-tokenizer",
}
datasets = {
    "scb": "pythainlp/scb_mt_enth_2020",
    "belebele": "facebook/belebele",
}
for key, repo in models.items():
    if key not in resources:
        resources[key] = catalog.get(key) or {"repo": repo, "revision": api.model_info(repo).sha}
        save()
    item = resources[key]
    print(f"Downloading {repo} at {item['revision']}", flush=True)
    path = snapshot_download(
        repo, revision=item["revision"],
        allow_patterns=["*.json", "*.safetensors", "*.py", "*.model", "*.txt", "*.tiktoken"],
    )
    if key == "blt" and item.get("source_path"):
        item["source_path"] = path
    else:
        item["path"] = path
    save()
for key, repo in datasets.items():
    if key not in resources:
        resources[key] = catalog.get(key) or {"repo": repo, "revision": api.dataset_info(repo).sha}
        save()
print(f"Resource revisions saved to {lock}", flush=True)
