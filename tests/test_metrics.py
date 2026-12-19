import tempfile
import unittest
from pathlib import Path

import numpy as np

from blt_thai.common import atomic_json, write_array
from blt_thai.data import byte_offsets
from blt_thai.metrics import compute, reviewed_metrics


class MetricsTests(unittest.TestCase):
    def test_saved_features_and_human_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {"train": [], "test": [], "belebele": []}
            rng = np.random.default_rng(42)
            for split, count in (("train", 12), ("test", 5)):
                for i in range(count):
                    ident = f"{split}-{i}"
                    text = "ฉันไปบ้านแล้ว"
                    offsets = byte_offsets(text)
                    spans = list(zip(offsets[:-1], offsets[1:]))
                    words = ["ฉัน", "ไป", "บ้าน", "แล้ว"]
                    data[split].append({"id": ident, "th": text, "en": "I went home.",
                                        "words": words, "clusters": list(text)})
                    folder = root / "features" / "qwen" / split
                    write_array(folder / (ident + ".npy"), rng.normal(
                        size=(3, len(spans) + 2, 8)).astype(np.float16))
                    atomic_json(folder / (ident + ".json"), {
                        "spans_th": spans, "spans_en": [(0, 1), (1, 2)],
                        "bits_th": 30.0, "bits_en": 12.0})
            q = {"id": "q1", "th": {"answer": 1}, "en": {"answer": 0}}
            data["belebele"].append(q)
            atomic_json(root / "features" / "qwen" / "belebele" / "q1.json",
                        {"th": {"answer": 1, "predicted": 1},
                         "en": {"answer": 0, "predicted": 2}})
            result = compute(root, "qwen", data)
            self.assertEqual(len(result["e3_e4_layers"]), 3)
            self.assertEqual(result["e5"]["th"]["accuracy"], 1)
            reviews = [{"id": r["id"], "review_status": "accepted"} for r in data["test"]]
            atomic_json(root / "review.json", reviews)
            human = reviewed_metrics(root, "qwen", data, root / "review.json")
            self.assertEqual(human["reviewed"], 5)
            self.assertEqual(len(human["e4"]), 3)


if __name__ == "__main__":
    unittest.main()
