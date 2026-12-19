import tempfile
import unittest
from pathlib import Path

import numpy as np

from blt_thai.common import Journal, atomic_json, digest_file, write_array
from blt_thai.data import annotate, byte_offsets, token_boundaries
from blt_thai.metrics import boundary_metrics, f1_from_counts, probe_units, wilson


class PilotTests(unittest.TestCase):
    def test_utf8_and_token_reconstruction(self):
        text = "ก้ A🙂"
        self.assertEqual(byte_offsets(text), [0, 3, 6, 7, 8, 12])
        words, clusters = annotate(text)
        self.assertEqual("".join(words), text)
        self.assertEqual("".join(clusters), text)
        self.assertEqual(token_boundaries(text, [text]), [12])
        with self.assertRaises(ValueError):
            token_boundaries(text, ["ก"])

    def test_probe_excludes_partial_characters(self):
        units = probe_units("ฉันไป", [(0, 1), (1, 3), (3, 9), (9, 15)], ["ฉัน", "ไป"])
        self.assertEqual([(i, y) for i, y, _, _ in units], [(1, 0), (2, 1)])

    def test_boundary_metrics_and_intervals(self):
        row = {"id": "test", "th": "ฉันไป", "words": ["ฉัน", "ไป"],
               "clusters": ["ฉั", "น", "ไ", "ป"], "spans_th": [(0, 9), (9, 15)],
               "spans_en": [(0, 1), (1, 2)]}
        result = boundary_metrics([row])
        self.assertEqual(result["word_boundary_f1"], 1.0)
        self.assertEqual(result["mid_character"], 0)
        self.assertEqual(f1_from_counts([1, 0, 0]), 1.0)
        lo, hi = wilson(15, 30)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_checkpoint_integrity_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            journal = Journal(root / "progress.sqlite", "config-1")
            path = root / "sample.npy"
            sha = write_array(path, np.zeros((2, 3), dtype=np.float16))
            journal.mark("sample", "completed", path.name, sha)
            self.assertTrue(journal.valid("sample", root))
            path.write_bytes(b"corrupt")
            self.assertFalse(journal.valid("sample", root))
            journal.close()
            with self.assertRaises(ValueError):
                Journal(root / "progress.sqlite", "config-2")

    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            atomic_json(path, {"text": "ภาษาไทย"})
            self.assertTrue(path.exists())
            self.assertEqual(len(digest_file(path)), 64)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_restart_after_interrupted_item(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            journal = Journal(root / "progress.sqlite", "same")
            sha = write_array(root / "done.npy", np.ones((2, 2), dtype=np.float16))
            journal.mark("done", "completed", "done.npy", sha)
            journal.mark("interrupted", "running")
            journal.close()
            reopened = Journal(root / "progress.sqlite", "same")
            self.assertTrue(reopened.valid("done", root))
            self.assertFalse(reopened.valid("interrupted", root))
            reopened.close()


if __name__ == "__main__":
    unittest.main()
