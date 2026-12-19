"""Rank pilot review items for human inspection without changing their labels."""
import argparse
from collections import Counter
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pythainlp.tokenize import word_tokenize
from blt_thai.common import atomic_jsonl
from blt_thai.data import token_boundaries

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=20)
args = parser.parse_args()
if args.limit < 1:
    parser.error("--limit must be positive")
root = Path(os.environ.get("BLT_ROOT", "/mnt/d/BLT-Thai"))
data = json.loads((root / "data" / "pilot.json").read_text("utf-8"))
items = []
for row in data["test"]:
    text = row["th"]
    alternative = word_tokenize(text, engine="longest", keep_whitespace=True)
    silver = set(token_boundaries(text, row["words"])[0:-1])
    joined = "".join(alternative)
    if (len(joined) == len(text) and joined.lower() == text.lower()
            and all(len(a.encode()) == len(b.encode()) for a, b in zip(joined, text))):
        offset, restored = 0, []
        for token in alternative:
            restored.append(text[offset:offset + len(token)])
            offset += len(token)
        alternative = restored
    lossless = "".join(alternative) == text
    other = set(token_boundaries(text, alternative)[0:-1]) if lossless else silver
    clusters = set(token_boundaries(text, row["clusters"]))
    disagreement = sorted(silver ^ other)
    inside_cluster = sorted(silver - clusters)
    flags = []
    if not lossless:
        flags.append("alternative_not_lossless")
    if disagreement:
        flags.append("tokenizer_disagreement")
    if inside_cluster:
        flags.append("silver_boundary_inside_tcc")
    if re.search(r"[A-Za-z0-9]", text):
        flags.append("latin_or_number")
    if re.search(r"[ๆฯ]", text):
        flags.append("thai_repetition_or_abbreviation")
    items.append({"id": row["id"], "text_th": text, "text_en": row["en"],
                  "silver_tokens": row["words"], "alternative_tokens": alternative if lossless else None,
                  "priority_flags": flags, "different_boundary_byte_offsets": disagreement,
                  "inside_tcc_byte_offsets": inside_cluster})

items.sort(key=lambda x: ("alternative_not_lossless" in x["priority_flags"],
                          bool(x["inside_tcc_byte_offsets"]),
                          len(x["different_boundary_byte_offsets"]), len(x["priority_flags"]),
                          x["id"]), reverse=True)
out = root / "annotations" / "review_priority.jsonl"
atomic_jsonl(out, items[:args.limit])
print(f"Wrote {min(args.limit, len(items))} priority items to {out}")
print("Flags across all items", dict(Counter(flag for item in items for flag in item["priority_flags"])))
