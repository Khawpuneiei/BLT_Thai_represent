"""Prepare the pilot using the pinned dataset revisions."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blt_thai.data import prepare

root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
catalog = root / "catalog.json"
if not catalog.exists():
    catalog = Path(__file__).resolve().parents[1] / "configs" / "pilot-001-catalog.json"
resources = json.loads(catalog.read_text("utf-8"))
prepare(root, resources)
print("Pilot data prepared", flush=True)
