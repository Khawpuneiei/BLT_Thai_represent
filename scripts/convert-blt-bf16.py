"""Stream BLT's large FP32 embedding into BF16 safetensors shards.

The original checkpoint has one 12 GB FP32 tensor. This converter never
materializes a full tensor in RAM. Other tensors retain their original dtype.
"""
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np

root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
resources = json.loads((root / "resources.json").read_text("utf-8"))
source_dir = Path(resources["blt"].get("source_path", resources["blt"]["path"]))
source = source_dir / "model.safetensors"
dest = root / "converted" / "blt-bf16"
dest.mkdir(parents=True, exist_ok=True)
chunk_size = 8 * 1024 * 1024


def save_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def bf16(raw):
    u = np.frombuffer(raw, dtype="<u4")
    rounded = ((u + np.uint32(0x7fff) + ((u >> 16) & 1)) >> 16).astype("<u2")
    nan = ((u & 0x7f800000) == 0x7f800000) & ((u & 0x007fffff) != 0)
    rounded[nan] = ((u[nan] >> 16) | 0x40).astype("<u2")
    return rounded.tobytes()


with open(source, "rb") as f:
    header_size = struct.unpack("<Q", f.read(8))[0]
    header_bytes = f.read(header_size)
    header = json.loads(header_bytes)
identity = {"revision": resources["blt"]["revision"], "size": source.stat().st_size,
            "header_sha256": hashlib.sha256(header_bytes).hexdigest()}
progress_path = dest / "conversion-progress.json"
progress = json.loads(progress_path.read_text("utf-8")) if progress_path.exists() else {}
if progress and progress["source"] != identity:
    raise ValueError("Existing conversion belongs to a different source")
progress.setdefault("source", identity)
progress.setdefault("shards", {})

entries = sorted(((name, info) for name, info in header.items() if name != "__metadata__"),
                 key=lambda item: item[1]["data_offsets"][0])
groups, group, size = [], [], 0
limit = 512 * 1024 * 1024
for name, info in entries:
    start, end = info["data_offsets"]
    out_size = (end - start) // (2 if info["dtype"] == "F32" else 1)
    if group and size + out_size > limit:
        groups.append(group)
        group, size = [], 0
    group.append((name, info, out_size))
    size += out_size
    if size >= limit:
        groups.append(group)
        group, size = [], 0
if group:
    groups.append(group)

weight_map, total = {}, 0
with open(source, "rb") as src:
    for number, group in enumerate(groups, 1):
        filename = f"model-{number:05d}-of-{len(groups):05d}.safetensors"
        shard = dest / filename
        out_header = {"__metadata__": {"format": "pt"}}
        offset = 0
        for name, info, out_size in group:
            out_header[name] = {"dtype": "BF16" if info["dtype"] == "F32" else info["dtype"],
                                "shape": info["shape"], "data_offsets": [offset, offset + out_size]}
            offset += out_size
            weight_map[name] = filename
        total += offset
        encoded = json.dumps(out_header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        expected = 8 + len(encoded) + offset
        done = progress["shards"].get(filename)
        if done and shard.exists() and shard.stat().st_size == expected:
            with open(shard, "rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual == done:
                print("Verified", filename, flush=True)
                continue
        print("Writing", filename, f"{offset / 2**30:.2f} GiB", flush=True)
        tmp = shard.with_name(shard.name + ".tmp")
        h = hashlib.sha256()
        with open(tmp, "wb") as out:
            prefix = struct.pack("<Q", len(encoded)) + encoded
            out.write(prefix)
            h.update(prefix)
            for name, info, _ in group:
                start, end = info["data_offsets"]
                src.seek(8 + header_size + start)
                remaining = end - start
                while remaining:
                    raw = src.read(min(chunk_size, remaining))
                    if not raw:
                        raise EOFError(name)
                    remaining -= len(raw)
                    block = bf16(raw) if info["dtype"] == "F32" else raw
                    out.write(block)
                    h.update(block)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, shard)
        progress["shards"][filename] = h.hexdigest()
        save_json(progress_path, progress)

for file in source_dir.iterdir():
    if file.is_file() and file.name not in ("model.safetensors", "model.safetensors.index.json"):
        shutil.copyfile(file, dest / file.name)
save_json(dest / "model.safetensors.index.json", {"metadata": {"total_size": total}, "weight_map": weight_map})
save_json(dest / "conversion.json", {"source": str(source), "identity": identity,
                                      "conversion": "F32 to BF16 round-to-nearest-even",
                                      "shards_sha256": progress["shards"]})
print("Converted checkpoint ready:", dest, flush=True)
