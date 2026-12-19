"""Migrate only the pilot's RSS metadata correction, preserving provenance.

The original worker wrote bytes into a field named MiB. This migration accepts
only that exact source change and leaves inference artifacts untouched.
"""
import argparse
import copy
import hashlib
import os
import sqlite3
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from blt_thai.__main__ import fingerprint, resources_at, run_path
from blt_thai.common import atomic_json, canonical, digest_bytes, read_json

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="pilot-001")
parser.add_argument("--apply", action="store_true")
args = parser.parse_args()
root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
run = run_path(root, args.run)
provenance = run / "provenance" / "rss-units-fix"
old_manifest_path = provenance / "manifest-before.json"
original = read_json(old_manifest_path if old_manifest_path.exists() else run / "manifest.json")
new_fp, new_manifest = fingerprint(resources_at(root), read_json(root / "data" / "pilot.json"))

source = (repo / "blt_thai" / "__main__.py").read_bytes()
old_line = b'"rss_mib_at_end": psutil.Process().memory_info().rss,'
new_line = b'"rss_mib_at_end": psutil.Process().memory_info().rss / 2**20,'
if source.count(new_line) != 1:
    raise ValueError("The expected RSS correction is absent")
old_source = source.replace(new_line, old_line, 1)
old_payload = {k: original[k] for k in new_manifest}
expected = copy.deepcopy(new_manifest)
expected["code"]["__main__.py"] = hashlib.sha256(old_source).hexdigest()
if old_payload != expected or digest_bytes(canonical(old_payload).encode()) != original["fingerprint"]:
    raise ValueError("Other code, versions, data or revisions changed. Migration refused.")
old_fp = original["fingerprint"]
db = sqlite3.connect(run / "progress.sqlite")
current = db.execute("SELECT value FROM settings WHERE key='fingerprint'").fetchone()[0]
if current not in (old_fp, new_fp):
    raise ValueError("Unexpected journal fingerprint")
if db.execute("SELECT COUNT(*) FROM items WHERE status='running'").fetchone()[0]:
    raise ValueError("Stop active workers before migrating")
print("RSS metadata migration", old_fp, "to", new_fp, flush=True)
if not args.apply:
    db.close()
    print("Dry run. Pass --apply to update metadata and preserve backups.")
    raise SystemExit(0)

provenance.mkdir(parents=True, exist_ok=True)
if not old_manifest_path.exists():
    atomic_json(old_manifest_path, original)
source_backup = provenance / "main-before.py"
if not source_backup.exists():
    source_backup.write_bytes(old_source)
backup_db = provenance / "progress-before.sqlite"
if not backup_db.exists():
    if current != old_fp:
        raise ValueError("Missing original journal backup")
    with sqlite3.connect(backup_db) as dest:
        db.backup(dest)

for model in ("qwen", "blt", "bolmo"):
    runtime = run / "metrics" / model / "runtime.json"
    backup = provenance / f"{model}-runtime-before.json"
    if runtime.exists():
        if not backup.exists():
            atomic_json(backup, read_json(runtime))
        value = read_json(backup)
        if value["rss_mib_at_end"] < 2**20:
            raise ValueError(f"Unexpected original RSS units for {model}")
        value["rss_mib_at_end"] /= 2**20
        atomic_json(runtime, value)
    supplemental = run / "metrics" / model / "lbfgs" / "manifest.json"
    backup = provenance / f"{model}-lbfgs-manifest-before.json"
    if supplemental.exists():
        if not backup.exists():
            atomic_json(backup, read_json(supplemental))
        value = read_json(backup)
        if value["run"] != old_fp:
            raise ValueError(f"Unexpected supplemental fingerprint for {model}")
        value["run"] = new_fp
        atomic_json(supplemental, value)

atomic_json(run / "manifest.json", {"fingerprint": new_fp, **new_manifest})
with db:
    db.execute("UPDATE settings SET value=? WHERE key='fingerprint' AND value=?", (new_fp, old_fp))
db.close()
atomic_json(provenance / "migration.json", {"before": old_fp, "after": new_fp,
            "change": "Convert runtime RSS bytes to MiB. Inference artifacts unchanged."})
print("Migration complete. Original manifest, source and journal are backed up.", flush=True)
