"""Pin the complete experiment catalog while snapshots are being downloaded."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from huggingface_hub import HfApi
from blt_thai.common import atomic_json, read_json

root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
catalog = root / "catalog.json"
if catalog.exists():
    raise SystemExit("Catalog already exists; keep it for reproducibility")
api = HfApi()
existing = read_json(root / "resources.json")
data = read_json(root / "data" / "pilot.json")
items = {key: {"repo": repo, "revision": existing[key]["revision"] if key in existing else api.model_info(repo).sha}
         for key, repo in {"qwen": "Qwen/Qwen3-1.7B-Base", "blt": "itazap/blt-1b-hf",
                           "bolmo": "allenai/Bolmo-1B", "dolma": "allenai/dolma2-tokenizer"}.items()}
for key, repo in {"scb": "pythainlp/scb_mt_enth_2020", "belebele": "facebook/belebele"}.items():
    items[key] = {"repo": repo, "revision": data["revisions"][key]}
atomic_json(catalog, items)
print("Pinned", catalog, flush=True)
