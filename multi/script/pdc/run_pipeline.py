"""Orchestrate PDC stages; never infer completion from file existence alone."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.pdc.run_inputs import Stop, afs_reader, mind_input, stella_input, local_stella_files, present, file_ok
from script.pdc.package import FILES
from utils.artifacts import publish

REQUIREMENTS = ROOT / "requirements.txt"
MODULES = {"sentence-transformers": "sentence_transformers", "scikit-learn": "sklearn"}
WORKERS = 8


def pins():
    for line in REQUIREMENTS.read_text().splitlines():
        if "==" in line:
            yield line.split("==", 1)


def missing_pins():
    missing = []
    for name, expected in pins():
        try:
            current = version(name)
        except PackageNotFoundError:
            current = None
        if current != expected:
            missing.append(f"{name}=={expected}")
    return missing


def probe(gpu):
    for name, _ in pins():
        try:
            importlib.import_module(MODULES.get(name, name))
        except Exception:
            raise Stop(f"训练依赖 {name} 已安装但无法导入；请检查镜像中的 ABI 或冲突包。") from None
    import torch
    try:
        if torch.__version__ != "2.3.1+cu121" or torch.version.cuda != "12.1":
            raise Stop("需要 torch 2.3.1+cu121（CUDA 12.1 wheel）。")
        if gpu and (not torch.cuda.is_available() or torch.cuda.device_count() < WORKERS
                    or not torch.distributed.is_nccl_available() or not torch.distributed.is_gloo_available()):
            raise Stop("需要至少 8 张可见 GPU 及 NCCL/Gloo；检查设备、驱动与 CUDA_VISIBLE_DEVICES。")
    except Stop:
        raise
    except Exception:
        raise Stop("CUDA 检查失败；请在实际 PDC 容器核对驱动与 PyTorch wheel。") from None


def training_pip_env():
    env = dict(os.environ)
    for key in tuple(env):
        if key.lower() in {"http_proxy", "https_proxy", "all_proxy"} or key.startswith("AFS_"):
            env.pop(key)
    for key in ("PIP_CONFIG_FILE", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_TRUSTED_HOST",
                "PIP_PROXY", "PIP_CONSTRAINT", "PIP_NO_BINARY"):
        env.pop(key, None)
    # Without an explicit override, use the container image's pip configuration.
    index = env.get("NEWS_REC_PIP_INDEX_URL")
    trusted = env.get("NEWS_REC_PIP_TRUSTED_HOST")
    if index or env.get("PIP_NO_INDEX") == "1":
        env["PIP_CONFIG_FILE"] = os.devnull
    if index:
        env["PIP_INDEX_URL"] = index
    if trusted:
        env["PIP_TRUSTED_HOST"] = trusted
    env["NO_PROXY"] = env["no_proxy"] = "*"
    return env


def environment(install, gpu):
    if sys.version_info[:2] != (3, 12):
        raise Stop("需要 Python 3.12；可通过 NEWS_REC_PYTHON 指定容器内解释器。")
    missing = missing_pins()
    if missing:
        if not install:
            raise Stop("训练依赖未就绪：" + ", ".join(missing) + "；--check 不运行 pip。")
        print("补齐训练依赖：" + ", ".join(missing), flush=True)
        # No implicit user-site fallback, no source build, and no credential-bearing pip log.
        pip = subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check",
                              "--no-input", "--log", os.devnull, "install", "--no-user",
                              "--timeout", "120", "--retries", "3",
                              "-r", str(REQUIREMENTS)], env=training_pip_env(),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        importlib.invalidate_caches()
        if pip.returncode or missing_pins():
            raise Stop("训练依赖安装失败；请在私密终端检查包源连通性、TLS/代理、Python 写权限和 cu121 wheel。")
    probe(gpu)
    print("训练环境检查通过。", flush=True)


def signature(paths):
    result = {}
    for path in paths:
        if not file_ok(path):
            raise Stop(f"产物缺失或为空：{path}")
        s = path.stat()
        result[str(path)] = [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
    return result


class Stage:
    def __init__(self, name, marker, outputs, inputs=(), footprints=(), validate=lambda: None):
        self.name, self.marker = name, marker
        self.outputs, self.inputs, self.footprints = outputs, inputs, footprints
        self.validate = validate

    def record(self):
        return {"producer": code_id(self.name), "files": signature((*self.inputs, *self.outputs))}

    def ready(self):
        if not any(present(p) for p in (self.marker, *self.outputs, *self.footprints)):
            return False
        try:
            if file_ok(self.marker):
                saved, current = json.loads(self.marker.read_text()), self.record()
                compatible = (LEGACY_COMPATIBLE.get(self.name, {}).get(current["producer"], ()))
                if saved == current or any(saved == {**current, "producer": version} for version in compatible):
                    return True
        except (ValueError, OSError, Stop):
            pass
        raise Stop(f"{self.name} 有历史或部分产物，无法安全跳过：{self.marker.parent}（目标 {self.outputs[0]}）。"
                   f"请人工核对/归档相关产物后重跑，或明确使用 stage.sh {self.name} / 下游阶段；不会覆盖。")

    def run(self, program, workers=0, extra_env=None, args=()):
        if self.ready():
            print(f"跳过 {self.name}：已有本入口验证的产物。", flush=True)
            return
        before = signature(self.inputs)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("AFS_", "HADOOP_", "PIP_", "NEWS_REC_PIP_"))
               and k not in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"}}
        env.update(extra_env or {})
        command = [sys.executable]
        if workers:
            # The PDC torch build can crash in --standalone's c10d rendezvous.
            command += ["-m", "torch.distributed.run", "--nnodes=1", "--rdzv_backend=static",
                        "--master_addr=127.0.0.1",
                        f"--master_port={env.get('NEWS_REC_MASTER_PORT', '29617')}",
                        f"--nproc_per_node={workers}"]
        print(f"运行 {self.name}，目标：{self.outputs[0]}", flush=True)
        if subprocess.run([*command, str(ROOT / program), *args], cwd=ROOT, env=env).returncode:
            raise Stop(f"阶段 {self.name} 失败；保留已有产物，请查看阶段日志。")
        if before != signature(self.inputs):
            raise Stop(f"{self.name} 运行期间上游产物变化；不记录完成。")
        self.validate()
        record = self.record()
        publish(self.marker, lambda p: Path(p).write_text(json.dumps(record, sort_keys=True)))


def parquet(path, columns):
    import pyarrow.parquet as pq
    table = pq.ParquetFile(path)
    if table.metadata.num_rows < 1 or not set(columns) <= set(table.schema_arrow.names):
        raise Stop(f"Parquet 行数或列名不符合阶段要求：{path}")
    return table


def mapping_size(path):
    import numpy as np
    # Only called on a mapping freshly produced by this process, not legacy pickle artifacts.
    values = np.load(path, allow_pickle=True).item().values()
    if not values or set(values) != set(range(1, len(values) + 1)):
        raise Stop(f"映射为空或 ID 不连续：{path}")
    return len(values)


def build_stages():
    from config.common import cfg
    from config.generate_code import cfg as code
    from config.generate_sid import cfg as sid
    from config.tf import cfg as tf
    from config.transformer import architecture
    arch = architecture()
    data, raw = cfg["data_path"], cfg["raw_data_path"] / cfg["file_name"]
    emb = Path(cfg["embed_path"]) / "item_emb_title.parquet"
    train = Path(cfg["train_data_path"]) / "train.parquet"
    test = Path(cfg["test_data_path"]) / "test.parquet"
    user, item = Path(cfg["user_dict"]), Path(cfg["item_dict"])
    sid_file = Path(code["output_file"])
    ckpt = Path(sid["ckpt_dir"])
    sid_outputs = (sid_file, Path(code["model_weight_path"])) if sid["sid_method"] == "RQ-VAE" else (sid_file,)
    run_key = f"NEWS_REC_{arch.upper()}_RUN_NAME"
    run_name = os.environ.get(run_key, "default")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", run_name):
        raise Stop(f"{run_key} 只允许最多 48 位字母、数字、下划线和短横线。")
    run = ROOT / "runs" / data.name / f"{arch}-{run_name}"
    result = tuple(run / n for n in ("best_model.pth", "train.log", "config.json"))

    def prep_ok():
        mapping_size(user)
        mapping_size(item)
        for p in (train, test):
            parquet(p, ("user_id", "history", "target", "click", "unclick"))

    def embed_ok():
        import pyarrow.compute as pc
        import numpy as np
        table = parquet(emb, ("item_id", "embedding"))
        if table.metadata.num_rows != mapping_size(item):
            raise Stop(f"embedding 行数与新闻映射不符：{emb}")
        offset = 1
        for batch in table.iter_batches(batch_size=1024, columns=["item_id", "embedding"]):
            ids, vectors = batch.columns
            end = offset + len(ids)
            if (not np.array_equal(ids.to_numpy(), np.arange(offset, end)) or
                    not pc.all(pc.equal(pc.list_value_length(vectors), cfg["embedding_dim"])).as_py()
                    or vectors.null_count):
                raise Stop(f"embedding 行 ID 或维度不正确：{emb}")
            offset = end

    def sid_ok():
        import numpy as np
        rows = parquet(emb, ("item_id", "embedding")).metadata.num_rows
        array = np.load(sid_file, mmap_mode="r", allow_pickle=False)
        if (array.shape != (rows, tf["code_len"]) or array.dtype.kind not in "iu" or np.any(array < 0)
                or np.any(array[:, :-1] >= np.asarray(sid["num_emb_list"]))
                or np.any(array[:, -1] >= tf["vocab_size"] - ((tf["code_len"] - 1) * 256 + 2))):
            raise Stop(f"SID 形状/类型与 embedding 或 T5 配置不符：{sid_file}")

    history = data / ".pdc-state"
    ckpt_footprints = tuple(ckpt.iterdir()) if ckpt.is_dir() and not ckpt.is_symlink() else (ckpt,)
    stages = (
        Stage("raw-preprocess", history / "raw.json", (user, item, train, test),
              (raw / "news.tsv", raw / "behaviors.tsv"), validate=prep_ok),
        Stage("embed", history / "embed.json", (emb,), (history / "raw.json", item, raw / "news.tsv"),
              tuple(emb.parent.glob(".encode-*")), embed_ok),
        Stage("sid", history / "sid.json", sid_outputs, (history / "embed.json", emb),
              (*ckpt_footprints, Path(sid["log_dir"]) / "train.log"), sid_ok),
        Stage(f"train-{arch}", run / ".pdc-complete.json", result,
              (history / "sid.json", sid_file, train, test), (run,)),
    )
    return cfg, stages, run


# Old runs used a single repository-wide fingerprint. Allow only this verified
# pre-change version, and only when the relevant current sources still match.
LEGACY_CODE_ID = "24602c09bd9b8fb97f6cf2483a426ae57d6bbfcfe34e6b9549a6ddbbf129205d"
LEGACY_UPSTREAM = "982f285b4dec9bcab3e0f22f70506180226d5bb7e5e83f5036d6bdc6b10fd313"
LEGACY_COMPATIBLE = dict.fromkeys(("raw-preprocess", "embed", "sid"), {
    LEGACY_UPSTREAM: (LEGACY_CODE_ID,),
    # Logging-only changes; still require exact input/output signatures.
    "b5941c179b3bb6fbe1684a91c31dc774c65ccfca40cf82e7051dedddd60cc638": (LEGACY_CODE_ID, LEGACY_UPSTREAM),
})
# The T5 refactor only parameterizes the model factory and reads the same
# code_len from the model. The in-flight baseline can finish with its old marker.
LEGACY_COMPATIBLE["train-t5"] = {
    "9e6dfc6f42d9363f829d4e4192a0a2b2bfa19da6b45db1555ba5effb1d564551": (LEGACY_CODE_ID,),
    "3f1071028f2de5ca34b5b35e199f2138df7820bfbe87dc7b194d90469bbbb4ad": (
        "f3b0e4e85e285a8a9b3af7bed4e6ba41b45217337efb68d7af29de5e5824c796",),
}
LEGACY_COMPATIBLE["train-decoder"] = {
    "0605cb2063efbaa1cb19dfc3a9c83a1ce74e1d7e8a42356d395525d0cbb3eea6": (
        "5bd41c2f361e652c160ad732cb5054bae9d0ba02817ab6145597ecaf1b564e01",),
}


def code_id(stage):
    h = hashlib.sha256()
    routing = {"script/pdc/run_pipeline.py", "script/pdc/stage.sh", "script/pdc/evaluate.py",
               "script/pdc/package.py", "config/transformer.py"}
    for name in sorted(FILES):
        if name in routing or not (name.endswith((".py", ".sh")) or name == "requirements.txt"):
            continue
        if stage not in {"train-t5", "train-decoder"} and (
                name.startswith("rec/transformer/") or name in {"config/tf.py", "config/decoder.py", "config/dpo_decoder.py"}):
            continue
        if name in {"config/dpo_decoder.py", "rec/transformer/DPO_Decoder.py", "rec/transformer/dpo.py",
                    "rec/transformer/data/preference_dataset.py"}:
            continue  # independent post-training stage
        if stage != "train-decoder" and name in {"config/decoder.py", "rec/transformer/GR_Decoder.py",
                                                 "rec/transformer/model/Decoder.py"}:
            continue
        h.update(name.encode() + b"\0" + (ROOT / name).read_bytes() + b"\0")
    return h.hexdigest()


def pipeline(check=False, prepare_only=False):
    from config.transformer import ENTRYPOINTS, architecture
    os.environ.setdefault("NEWS_ENCODER", "stella")
    if os.environ["NEWS_ENCODER"] != "stella":
        raise Stop("一键入口使用 Stella；其他 encoder 请显式使用 stage.sh。")
    if not prepare_only and os.environ.get("NPROC_PER_NODE", "8") != "8":
        raise Stop("一键入口固定八卡；其他进程数请显式使用 stage.sh。")
    with ExitStack() as stack:
        fd = os.open(ROOT, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, fd)
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if check else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop("已有一键流程或显式阶段运行；请勿并行操作同一目录。") from None
        cfg, stages, run = build_stages()
        model = Path(cfg["emb_model_path"])
        embed_inputs = stages[1].inputs
        if not prepare_only:
            if present(stages[1].marker) and present(model):
                stages[1].inputs = (*embed_inputs, *local_stella_files(model))
            elif present(stages[1].marker):
                raise Stop("已有 embedding 完成记录但本地 Stella 不在；请恢复原模型或归档相关产物后重跑。")
            for s in stages:
                s.ready()  # fail before installation/AFS if any downstream partial output exists
        environment(not check, not prepare_only)
        with ExitStack() as reads:
            client = None

            def reader():
                nonlocal client
                if client is None:
                    client = reads.enter_context(afs_reader())
                return client

            mind_input(cfg["raw_data_path"], check, reader)
            model_files = stella_input(model, check, reader)
        stages[1].inputs = (*embed_inputs, *model_files)
        os.environ.pop("AFS_UGI", None)
        if check or prepare_only:
            print("检查通过；未启动预处理、embedding、SID 或训练。" if check else
                  "准备完成；未启动预处理、embedding、SID 或训练。")
            return
        stages[0].run("preprocessData.py", args=("--skip-embedding",))
        stages[1].run("encode_news.py", WORKERS)
        stages[2].run("rec/semantic/generate_code.py")
        arch = architecture()
        stages[3].run(ENTRYPOINTS[arch], WORKERS, {f"NEWS_REC_{arch.upper()}_RUN_DIR": str(run)})
        print(f"{arch} 流程完成：{run}")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--environment", choices=("check", "install"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    try:
        if args.environment:
            environment(args.environment == "install", True)
        else:
            pipeline(args.check, args.prepare_only)
    except Stop as e:
        print(f"停止：{e}", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as e:
        print(f"停止：本地环境或产物校验失败（{type(e).__name__}）；检查阶段输出及目录权限。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
