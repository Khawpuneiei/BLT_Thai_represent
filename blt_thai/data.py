import collections
import hashlib
import random
import shutil
from pathlib import Path

from .common import atomic_json, atomic_jsonl, canonical, digest_bytes, read_json

SEED = 42
MAX_BYTES = 512


def byte_offsets(text):
    result = [0]
    for char in text:
        result.append(result[-1] + len(char.encode("utf-8")))
    return result


def token_boundaries(text, tokens):
    if "".join(tokens) != text:
        raise ValueError("Tokens do not reconstruct the original text")
    offsets, pos = [], 0
    for token in tokens:
        pos += len(token.encode("utf-8"))
        offsets.append(pos)
    return offsets


def annotate(text):
    from pythainlp.tokenize import subword_tokenize, word_tokenize
    words = word_tokenize(text, engine="newmm", keep_whitespace=True)
    clusters = subword_tokenize(text, engine="tcc", keep_whitespace=True)
    token_boundaries(text, words)
    token_boundaries(text, clusters)
    return words, clusters


def sample_scb(resource, split, count, excluded):
    from datasets import load_dataset
    ds = load_dataset(resource["repo"], revision=resource["revision"], split=split, streaming=True)
    # Bounded deterministic stratified sample from the first 30,000 rows.
    groups = collections.defaultdict(list)
    seen = set(excluded)
    rng = random.Random(SEED + (0 if split == "train" else 1))
    for row in ds.take(30000):
        tr = row.get("translation") or {}
        th, en = tr.get("th", ""), tr.get("en", "")
        if not isinstance(th, str) or not isinstance(en, str):
            continue
        if not th.strip() or not en.strip() or not any("\u0e00" <= c <= "\u0e7f" for c in th):
            continue
        if max(len(th.encode()), len(en.encode())) > MAX_BYTES:
            continue
        keys = {"th:" + digest_bytes(th.encode()), "en:" + digest_bytes(en.encode())}
        if keys & seen:
            continue
        seen.update(keys)
        source = str(row.get("subdataset", "unknown"))
        ident = digest_bytes(canonical([th, en]).encode())[:24]
        groups[source].append({"id": ident, "th": th, "en": en, "source": source})
    total = sum(map(len, groups.values()))
    if total < count:
        raise ValueError(f"Only {total} usable examples in {split}")
    quotas = {key: int(count * len(rows) / total) for key, rows in groups.items()}
    remaining = count - sum(quotas.values())
    for key in sorted(groups, key=lambda k: (-(count * len(groups[k]) / total - quotas[k]), k))[:remaining]:
        quotas[key] += 1
    selected = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        selected.extend(groups[key][:quotas[key]])
    rng.shuffle(selected)
    return selected, seen, {k: len(v) for k, v in groups.items()}


def prepare(root, resources):
    root = Path(root)
    output = root / "data" / "pilot.json"
    if output.exists():
        saved = read_json(output)
        if saved["revisions"] != {k: resources[k]["revision"] for k in ("scb", "belebele")}:
            raise ValueError("Data revision changed. Use a separate data directory.")
        prepare_annotations(root, saved)
        return saved
    train, seen, counts1 = sample_scb(resources["scb"], "train", 256, set())
    # Exclude selected training strings. Other scanned rows do not enter training.
    used = {lang + ":" + digest_bytes(r[lang].encode()) for r in train for lang in ("th", "en")}
    test, _, counts2 = sample_scb(resources["scb"], "validation", 100, used)
    for row in train + test:
        row["words"], row["clusters"] = annotate(row["th"])
    from datasets import load_dataset
    b = resources["belebele"]
    maps = {}
    for lang in ("tha_Thai", "eng_Latn"):
        ds = load_dataset(b["repo"], lang, revision=b["revision"], split="test")
        mapping = {}
        for row in ds:
            key = (row["link"], str(row.get("split", "test")), str(row["question_number"]))
            if key in mapping:
                raise ValueError(f"Duplicate Belebele ID {key}")
            mapping[key] = dict(row)
        maps[lang] = mapping
    shared = sorted(set(maps["tha_Thai"]) & set(maps["eng_Latn"]))
    if len(shared) < 30:
        raise ValueError("Fewer than 30 aligned Belebele questions")
    chosen = sorted(shared, key=lambda k: hashlib.sha256(canonical([SEED, k]).encode()).digest())[:30]
    questions = []
    for key in chosen:
        pair = {"id": digest_bytes(canonical(key).encode())[:24]}
        for lang, code in (("th", "tha_Thai"), ("en", "eng_Latn")):
            row = maps[code][key]
            correct = int(row["correct_answer_num"])
            choices = [row[f"mc_answer{i}"] for i in range(1, 5)]
            if correct not in range(1, 5) or not all(choices):
                raise ValueError(f"Invalid Belebele question {key}")
            pair[lang] = {"passage": row["flores_passage"], "question": row["question"],
                          "choices": choices, "answer": correct - 1}
        questions.append(pair)
    result = {"seed": SEED, "max_bytes": MAX_BYTES, "train": train, "test": test,
              "belebele": questions, "scan_counts": [counts1, counts2],
              "revisions": {k: resources[k]["revision"] for k in ("scb", "belebele")}}
    atomic_json(output, result)
    prepare_annotations(root, result)
    return result


def prepare_annotations(root, data):
    folder = Path(root) / "annotations"
    folder.mkdir(parents=True, exist_ok=True)
    review = [{"id": r["id"], "text_th": r["th"], "text_en": r["en"],
               "silver_tokens": r["words"], "human_tokens": None, "review_status": "pending",
               "translation_quality": None, "notes": ""} for r in data["test"]]
    if not (folder / "review_100.jsonl").exists():
        atomic_jsonl(folder / "review_100.jsonl", review)
    if not (folder / "silver.jsonl").exists():
        atomic_jsonl(folder / "silver.jsonl", ({"id": r["id"], "text": r["th"],
                     "words": r["words"], "clusters": r["clusters"]} for r in data["test"]))
    guide = Path(__file__).resolve().parents[1] / "annotations" / "LABEL_GUIDELINES_TH.md"
    if guide.is_file() and not (folder / guide.name).exists():
        shutil.copy2(guide, folder / guide.name)
