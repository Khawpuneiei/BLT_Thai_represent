"""Run E0 against one downloaded snapshot before starting the full pilot."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blt_thai.__main__ import gpu_inventory, smoke
from blt_thai.common import atomic_json, read_json

root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
name = sys.argv[1]
if name not in ("qwen", "blt", "bolmo"):
    raise SystemExit("Choose qwen, blt or bolmo")
gpu = max(gpu_inventory(), key=lambda g: g["free_mib"])
os.environ.update({"CUDA_VISIBLE_DEVICES": gpu["uuid"],
                   "BLT_GPU_BUDGET_MIB": str(min(11000, gpu["free_mib"] - 700)),
                   "HF_HOME": str(root / "cache" / "huggingface"),
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "HF_MODULES_CACHE": "/root/.cache/blt-thai/modules"})
from blt_thai.adapters import Adapter

resources = read_json(root / "resources.json")
if name == "blt" and (root / "converted" / "blt-bf16" / "conversion.json").is_file():
    resources["blt"]["path"] = str(root / "converted" / "blt-bf16")
adapter = Adapter(name, resources, root / "checks" / "offload" / name)
try:
    result = smoke(adapter)
    result["gpu"] = gpu
    atomic_json(root / "checks" / (name + ".json"), result)
    print("E0 passed", name, flush=True)
finally:
    adapter.close()
