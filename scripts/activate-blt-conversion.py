"""Validate and select the converted BLT snapshot after downloads finish."""
import hashlib
import json
import os
from pathlib import Path

from safetensors import safe_open

root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
path = root / "converted" / "blt-bf16"
resources_path = root / "resources.json"
resources = json.loads(resources_path.read_text("utf-8"))
if not all(k in resources for k in ("qwen", "blt", "bolmo", "dolma", "scb", "belebele")):
    raise SystemExit("Wait for the resource download to complete")
info = json.loads((path / "conversion.json").read_text("utf-8"))
if info["identity"]["revision"] != resources["blt"]["revision"]:
    raise ValueError("Converted revision differs from downloaded revision")
index = json.loads((path / "model.safetensors.index.json").read_text("utf-8"))
for filename, expected in info["shards_sha256"].items():
    with open(path / filename, "rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {filename}")
    with safe_open(path / filename, framework="pt", device="cpu") as f:
        if set(f.keys()) != {k for k, v in index["weight_map"].items() if v == filename}:
            raise ValueError(f"Tensor names differ in {filename}")
    print("Verified", filename, flush=True)
item = resources["blt"]
item.setdefault("source_path", item["path"])
item["path"] = str(path)
item["conversion"] = "streamed-fp32-to-bf16-rne"
tmp = resources_path.with_name("resources.json.tmp")
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(resources, f, indent=2)
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp, resources_path)
print("Selected converted BLT", flush=True)
