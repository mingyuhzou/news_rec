"""Offline pipeline tests: filesystem fixtures only, no pip, GPU, or Hadoop."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from script.pdc import model_cache, run_inputs as inputs, run_pipeline as pipe
from script.pdc.package import FILES, stage as package


class FakeHadoop:
    uri = "afs://fixture.invalid/stella"

    def __init__(self, remote):
        self.remote = remote
        self.read = []

    def run(self, op, uri, *args):
        assert op in ("-ls", "-get") and uri.startswith(self.uri)
        relative = uri[len(self.uri):].lstrip("/")
        path = self.remote / relative
        if op == "-get":
            self.read.append(relative)
            shutil.copyfile(path, args[0])
            return
        text = "\n".join(f"{'d' if p.is_dir() else '-'}rwxr-xr-x 1 x y {p.stat().st_size}"
                         f" 2020-01-01 00:00 {uri}/{p.name}" for p in path.iterdir())
        return subprocess.CompletedProcess([], 0, text, "")


class Tests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def put(self, name, data="file"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        return path

    def test_zip_check_extract_local_first_and_partial(self):
        zip_path = self.root / "MINDlarge_train.zip"
        with zipfile.ZipFile(zip_path, "w") as z:
            for name in inputs.TSVS:
                z.writestr("MINDlarge_train/" + name, "example\n")
        def no_afs():
            self.fail("unexpected AFS")
        inputs.mind_input(self.root, True, no_afs)
        self.assertEqual(list(self.root.iterdir()), [zip_path])
        inputs.mind_input(self.root, False, no_afs)
        inputs.mind_input(self.root, False, no_afs)
        self.put("MINDlarge_train/news.tsv", "short")
        with self.assertRaisesRegex(inputs.Stop, "大小不符"):
            inputs.mind_input(self.root, False, no_afs)
        (self.root / inputs.MIND / "news.tsv").unlink()
        with self.assertRaisesRegex(inputs.Stop, "解压目录不完整"):
            inputs.mind_input(self.root, False, no_afs)

    def test_missing_mind_never_falls_back_to_write(self):
        class Missing:
            def run(self, op, *args):
                assert op == "-get"
                raise RuntimeError("private Hadoop message")
        with patch.dict(os.environ, {"NEWS_REC_MIND_AFS_URI": "afs://fixture.invalid/train.zip"}):
            with self.assertRaisesRegex(inputs.Stop, "可能未上传"):
                inputs.mind_input(self.root, False, Missing)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_prefers_pytorch_shards_and_validates_stella_without_marker(self):
        types = "sentence_transformers.models."
        remote = self.root / "remote"
        for name, data in {
            "modules.json": [{"type": types + kind, "path": path} for kind, path in
                             [("Transformer", ""), ("Pooling", "1_Pooling"), ("Dense", "2_Dense_1024")]],
            "config.json": {"auto_map": {"AutoModel": "modeling_qwen.Encoder"}},
            "tokenizer_config.json": {}, "tokenizer.json": {}, "modeling_qwen.py": "# mock",
            "1_Pooling/config.json": {}, "2_Dense_1024/config.json": {"in_features": 1536, "out_features": 1024},
            "2_Dense_1024/pytorch_model.bin": "dense",
            "model.safetensors.index.json": {"weight_map": {"x": "model-00001.safetensors"}},
            "model-00001.safetensors": "shard", "pytorch_model.bin": "unused", "model.onnx": "unused",
            "2_Dense_768/pytorch_model.bin": "unused",
        }.items():
            self.put("remote/" + name, data)
        afs = FakeHadoop(remote)
        local = self.root / "local"
        with patch.dict(os.environ, {"NEWS_REC_STELLA_AFS_URI": afs.uri}):
            loaded = inputs.stella_input(local, False, lambda: afs)
            self.assertEqual(inputs.stella_input(local, True, lambda: self.fail("AFS read")), loaded)
            self.assertIn("model-00001.safetensors", afs.read)
            self.assertNotIn("model.onnx", afs.read)
            self.assertNotIn("pytorch_model.bin", afs.read)
            self.assertFalse((local / "_COMPLETE").exists())
            (local / "model-00001.safetensors").unlink()
            with self.assertRaisesRegex(inputs.Stop, "结构不完整"):
                inputs.stella_input(local, False, lambda: self.fail("overwrite/fallback"))

    def test_hadoop_credentials_in_conf_not_argv_or_child_env(self):
        secret = "fixture-secret"
        env = {"AFS_UGI": secret, "HADOOP_BIN": "/mock/hadoop", "AFS_FS_NAME": "afs://fixture.invalid"}

        def fake_run(argv, **kwargs):
            self.assertNotIn(secret, repr(argv))
            self.assertNotIn("AFS_UGI", kwargs["env"])
            conf = Path(argv[argv.index("-conf") + 1])
            self.assertEqual(conf.stat().st_mode & 0o777, 0o600)
            self.assertIn(secret, conf.read_text())
            return subprocess.CompletedProcess([], 0, "-get -ls", "")

        with patch.dict(os.environ, env), patch.object(model_cache.subprocess, "run", side_effect=fake_run) as call:
            client = model_cache.Hadoop(read_only=True)
            try:
                with self.assertRaisesRegex(RuntimeError, "Read-only"):
                    client.run("-put", "x", "y")
                self.assertEqual(call.call_count, 1)
            finally:
                client.close()
            self.assertFalse(Path(client.tmp.name).exists())

    def test_environment_check_never_calls_pip(self):
        with patch.object(pipe.sys, "version_info", (3, 12)), patch.object(pipe, "missing_pins", return_value=["something==2"]), patch.object(pipe.subprocess, "run") as run:
            with self.assertRaisesRegex(inputs.Stop, "不运行 pip"):
                pipe.environment(False, True)
            run.assert_not_called()

    def test_install_only_when_needed_without_pip_credentials_in_argv(self):
        env = {"PIP_INDEX_URL": "https://mock.invalid/private-token", "AFS_UGI": "fixture-secret"}
        with patch.dict(os.environ, env), patch.object(pipe.sys, "version_info", (3, 12)), \
                patch.object(pipe, "missing_pins", side_effect=[["fixture==2"], [], []]), \
                patch.object(pipe, "probe"), patch.object(pipe.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
            pipe.environment(True, False)
            pipe.environment(True, False)
            self.assertEqual(run.call_count, 1)
            cmd = run.call_args[0][0]
            self.assertIn("pip", cmd)
            self.assertNotIn("private-token", " ".join(cmd))
            self.assertNotIn("AFS_UGI", run.call_args[1]["env"])

    def test_checkpoint_requires_validated_record_and_matching_files(self):
        prerequisite = self.put("source")
        output = self.root / "output"
        state = pipe.Stage("embed", self.root / "complete", (output,), (prerequisite,))
        with patch.object(pipe, "CODE_ID", "mock", create=True):
            self.assertFalse(state.ready())
            self.put("output")
            with self.assertRaisesRegex(inputs.Stop, "无法安全跳过"):
                state.ready()
            output.unlink()
            def worker(cmd, **kwargs):
                self.assertIn("--nproc_per_node=8", cmd)
                self.put("output")
                return subprocess.CompletedProcess(cmd, 0)
            with patch.object(pipe.subprocess, "run", side_effect=worker) as mock:
                state.run("encode_news.py", 8)
                state.run("encode_news.py", 8)
                self.assertEqual(mock.call_count, 1)
            self.put("source", "changed")
            with self.assertRaisesRegex(inputs.Stop, "无法安全跳过"):
                state.ready()

    def test_pipeline_modes_order_and_shared_reader(self):
        commands = []
        stages = [pipe.Stage(str(i), self.root / f"marker{i}", (self.root / f"out{i}",)) for i in range(4)]
        cfg = {"emb_model_path": str(self.root / "model"), "raw_data_path": self.root}

        @contextmanager
        def hadoop():
            fake = type("Fake", (), {"close": lambda self: None})()
            commands.append("reader")
            yield fake

        def touch_input(path, check, reader):
            commands.append("input")
            if not check:
                reader()
            return ()

        with patch.dict(os.environ, {"NEWS_ENCODER": "stella", "NPROC_PER_NODE": "8"}), \
                patch.object(pipe, "build_stages", return_value=(cfg, stages, self.root / "run")), \
                patch.object(pipe, "environment") as env, patch.object(pipe, "afs_reader", hadoop), \
                patch.object(pipe, "mind_input", side_effect=touch_input), patch.object(pipe, "stella_input", side_effect=touch_input), \
                patch.object(pipe.Stage, "run", side_effect=lambda program, *a, **kw: commands.append(program)):
            pipe.pipeline(check=True)
            env.assert_called_with(False, True)
            self.assertEqual(commands, ["input", "input"])
            commands.clear()
            pipe.pipeline(prepare_only=True)
            env.assert_called_with(True, False)
            self.assertEqual(commands, ["input", "reader", "input"])
            commands.clear()
            pipe.pipeline()
            env.assert_called_with(True, True)
            self.assertEqual(commands, ["input", "reader", "input", "preprocessData.py", "encode_news.py",
                                        "rec/semantic/generate_code.py", "rec/transformer/GR_T5.py"])

    def test_exact_package_files(self):
        fixture = self.root / "src"
        for name in FILES:
            self.put("src/" + name)
        self.put("src/.local/runtime.sh", "fixture-secret")
        self.put("src/script/pdc/runtime-private.sh", "fixture-secret")
        self.put("src/config/runtime_private.py", "fixture-secret")
        built = package(fixture, self.root)
        actual = {p.relative_to(built).as_posix() for p in built.rglob("*") if p.is_file()}
        self.assertEqual(actual, (set(FILES) - {"script/pdc/.pdcignore"}) | {".pdcignore"})
        self.assertNotIn("fixture-secret", "".join((built / p).read_text() for p in actual))


if __name__ == "__main__":
    unittest.main()
