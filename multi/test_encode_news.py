"""CPU-only contract tests; no torch/model downloads."""
import unittest
from unittest.mock import Mock
from encode_news import shard_indices, merge_rows
from config.common import cfg
from config.generate_sid import cfg as sid
from utils.artifacts import publish
import tempfile
from pathlib import Path


class ContractTests(unittest.TestCase):
    def test_no_clobber(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output"
            writer = lambda p: Path(p).write_text("new")
            publish(path, writer)
            with self.assertRaises(FileExistsError):
                publish(path, writer)
            self.assertEqual(path.read_text(), "new")
            publish(path, lambda p: Path(p).write_text("replace"), overwrite=True)
            self.assertEqual(path.read_text(), "replace")
    def test_eight_shards(self):
        for size in (3, 17, 32):
            ids = list(range(101, 101 + size))
            encoder = Mock(side_effect=lambda i: [float(i)] * 1024)
            parts = [[{"position": i, "item_id": ids[i], "embedding": encoder(i)}
                      for i in shard_indices(size, rank, 8)] for rank in range(8)]
            rows = merge_rows(parts[::-1], ids, 1024)
            self.assertEqual([r["item_id"] for r in rows], ids)
            self.assertEqual([r["embedding"][0] for r in rows], list(range(size)))

    def test_reject_mismatch(self):
        for row in ({"position": 0, "item_id": 2, "embedding": [0] * 1024},
                    {"position": 0, "item_id": 1, "embedding": [0] * 384}):
            with self.assertRaises(ValueError):
                merge_rows([[row]], [1], 1024)
        with self.assertRaises(ValueError):
            merge_rows([[], []], [1], 1024)

    def test_config(self):
        self.assertEqual(sid["in_dim"], cfg["embedding_dim"])
        self.assertNotIn("/tmp/", cfg["embed_path"])
        self.assertIn("stella" if cfg["encoder"] == "stella" else "minilm", cfg["embed_path"])


if __name__ == "__main__":
    unittest.main()
