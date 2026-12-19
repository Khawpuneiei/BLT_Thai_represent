"""Start the remaining models as their pinned snapshots finish downloading."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
env = os.environ.copy()
env.update({"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
env.setdefault("CUDA_HOME", str(Path(sys.prefix) / "lib" / "python3.12" / "site-packages" / "nvidia" / "cuda_runtime"))
failed = []
while True:
    try:
        resources = json.loads((root / "resources.json").read_text("utf-8"))
        if (all(k in resources for k in ("qwen", "blt", "bolmo", "dolma", "scb", "belebele"))
                and (root / "converted" / "blt-bf16" / "conversion.json").is_file()):
            break
    except (OSError, ValueError):
        pass
    time.sleep(15)
subprocess.run([sys.executable, str(repo / "scripts" / "activate-blt-conversion.py")],
               env=env, check=True)
for model, required in (("blt", ("blt",)), ("bolmo", ("bolmo", "dolma"))):
    while True:
        try:
            resources = json.loads((root / "resources.json").read_text("utf-8"))
            if all(Path(resources[key]["path"]).is_dir() for key in required):
                break
        except (KeyError, OSError, ValueError):
            pass
        time.sleep(15)
    print("Starting", model, flush=True)
    result = subprocess.run([sys.executable, "-m", "blt_thai", "run", "--models", model],
                            cwd=repo, env=env)
    if result.returncode:
        failed.append(model)
        print("Failed", model, result.returncode, flush=True)
print("Finished remaining models. Failed:", failed, flush=True)
sys.exit(bool(failed))
