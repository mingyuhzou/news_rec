"""Offline tests only: no real ModelScope, Hadoop or AFS calls."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("cache", Path(__file__).with_name("model_cache.py"))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def fake_sdk_download(model, revision, local_dir):
    p = Path(local_dir)
    p.mkdir(parents=True, exist_ok=True)
    for name, data in {"config.json": "{}", "tokenizer_config.json": "{}",
                       "tokenizer.json": "{}", "model.safetensors": "fake-weight"}.items():
        (p / name).write_text(data)


class FakeHub:
    def get_model_files(self, *args, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            fake_sdk_download(None, None, tmp)
            return [{"Path": n, "Size": v["size"], "Sha256": v["sha256"], "Type": "blob"}
                    for n, v in c.inventory(Path(tmp)).items()]


class FakeHadoop:
    def __init__(self, root):
        self.root, self.commands, self.fail_put = root, [], False

    def path(self, name):
        return self.root / name.lstrip("/")

    def exists(self, name):
        return self.path(name).exists()

    def run(self, op, *args):
        self.commands.append(op)
        if op == "-mkdir":
            self.path(args[0]).mkdir()
        elif op == "-put":
            if self.fail_put:
                raise RuntimeError("Hadoop operation failed: -put")
            target = self.path(args[1])
            if target.exists():
                raise AssertionError("overwrite")
            shutil.copyfile(args[0], target)
        elif op == "-get":
            shutil.copytree(self.path(args[0]), args[1])
        else:
            raise AssertionError(op)
        return subprocess.CompletedProcess([], 0, "", "")


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        fixture_path = patch.object(c, "AFS_PATH", "/fixture/stella")
        fixture_path.start()
        self.addCleanup(fixture_path.stop)
        self.h = FakeHadoop(self.root / "afs")
        self.h.path(c.AFS_PATH).parent.mkdir(parents=True)
        self.local = self.root / "local"
        sdk = types.ModuleType("modelscope")
        sdk.snapshot_download = fake_sdk_download
        api = types.ModuleType("modelscope.hub.api")
        api.HubApi = FakeHub
        self.modules = patch.dict(sys.modules, {"modelscope": sdk, "modelscope.hub.api": api})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_first_publish_repeat_and_remote_get(self):
        c.prepare(self.h, self.local)
        c.verify(self.local)
        self.assertTrue(self.h.exists(c.AFS_PATH + "/_COMPLETE"))
        with patch.object(c, "download", side_effect=AssertionError("repeat download")):
            c.prepare(self.h, self.local)
            c.prepare(self.h, self.root / "another")
        self.assertFalse(any(op in ("-mv", "-rm", "-rmr") for op in self.h.commands))

    def test_incomplete_remote_stops_before_download(self):
        self.h.path(c.AFS_PATH).mkdir()
        with patch.object(c, "download", side_effect=AssertionError("download")):
            with self.assertRaises(RuntimeError):
                c.prepare(self.h, self.local)

    def test_failed_upload_no_marker(self):
        self.h.fail_put = True
        with self.assertRaises(RuntimeError):
            c.prepare(self.h, self.local)
        self.assertFalse(self.h.exists(c.AFS_PATH + "/_COMPLETE"))

    def test_corruption_and_partial_local_not_replaced(self):
        c.prepare(self.h, self.local)
        (self.local / "model.safetensors").write_text("bad")
        with self.assertRaises(ValueError):
            c.prepare(self.h, self.local)
        self.assertEqual((self.local / "model.safetensors").read_text(), "bad")

    def test_sdk_missing_shard_or_failed_download(self):
        self.local.mkdir()
        with patch.object(FakeHub, "get_model_files", return_value=[
                {"Path": "missing.bin", "Size": 10, "Sha256": "bad"}]):
            with self.assertRaises(ValueError):
                c.download(self.local)
        self.assertFalse((self.local / "_COMPLETE").exists())
        with patch.dict(sys.modules, {"modelscope": types.SimpleNamespace(
                snapshot_download=lambda *a, **k: (_ for _ in ()).throw(OSError("network")))}):
            with self.assertRaises(OSError):
                c.download(self.local)

    def test_test_failure_never_means_network_absence(self):
        h = object.__new__(c.Hadoop)
        h.run = lambda *a, **k: subprocess.CompletedProcess([], 1, "", "permission denied")
        with self.assertRaises(RuntimeError):
            h.exists(c.AFS_PATH)
        results = iter([subprocess.CompletedProcess([], 1, "", ""),
                        subprocess.CompletedProcess([], 0, "", "")])
        h.run = lambda *a, **k: next(results)
        self.assertFalse(h.exists(c.AFS_PATH))


if __name__ == "__main__":
    unittest.main()
