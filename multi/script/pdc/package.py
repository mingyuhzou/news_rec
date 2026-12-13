"""Create an allowlisted CLI file-dir, optionally with one MIND training ZIP."""
import argparse
from pathlib import Path
import shutil
import tempfile
import zipfile
import zlib


MIND_NAME = "MINDlarge_train.zip"


def copy_mind_zip(source, target):
    source = Path(source)
    if source.name != MIND_NAME or source.is_symlink() or not source.is_file():
        raise ValueError(f"请指定普通文件 {MIND_NAME}")
    dest = target / "tmp" / MIND_NAME
    dest.parent.mkdir()
    shutil.copyfile(source, dest)
    try:
        with zipfile.ZipFile(dest) as archive:
            for name in ("news.tsv", "behaviors.tsv"):
                matches = [item for item in archive.infolist()
                           if item.filename in (name, f"MINDlarge_train/{name}")]
                if len(matches) != 1 or matches[0].file_size == 0:
                    raise ValueError(f"MIND ZIP 缺少非空且唯一的 {name}")
            if archive.testzip() is not None:
                raise ValueError("MIND ZIP CRC 校验失败")
    except (zipfile.BadZipFile, EOFError, RuntimeError, zlib.error, NotImplementedError):
        raise ValueError("MIND ZIP 损坏、不完整或使用了不支持的压缩格式") from None


# Exact file allowlist: a new .sh/.py under a public directory can still be private.
FILES = """
README.md build_env.sh requirements.txt preprocessData.py encode_news.py
config/__init__.py config/common.py config/generate_code.py
config/generate_sid.py config/model_cache.py config/tf.py
config/decoder.py config/transformer.py config/dpo_decoder.py
rec/__init__.py rec/semantic/__init__.py rec/semantic/generate_code.py
rec/semantic/data/__init__.py rec/semantic/data/rqave_dataset.py rec/semantic/kernels/quantize.py
rec/semantic/model/__init__.py rec/semantic/model/kmeans.py rec/semantic/model/RQ_VAE.py
rec/semantic/model/components/__init__.py rec/semantic/model/components/layers.py
rec/semantic/model/components/rq.py rec/semantic/model/components/vq.py
rec/semantic/trainer/__init__.py rec/semantic/trainer/sid_trainer.py
rec/transformer/__init__.py rec/transformer/GR_T5.py
rec/transformer/GR_Decoder.py rec/transformer/model/Decoder.py
rec/transformer/DPO_Decoder.py rec/transformer/dpo.py
rec/transformer/data/__init__.py rec/transformer/data/preference_dataset.py rec/transformer/data/tf_dataset.py
rec/transformer/model/__init__.py rec/transformer/model/T5.py
rec/utils/__init__.py rec/utils/collision.py rec/utils/metrics.py rec/utils/rqave.py rec/utils/tf_processor.py
utils/__init__.py utils/artifacts.py utils/distributed.py utils/logger.py utils/metric.py
utils/run_log.py
script/pdc/env.sh script/pdc/evaluate.py script/pdc/local_submit.py script/pdc/model_cache.py
script/pdc/model_cache.sh script/pdc/package.py script/pdc/prepare.sh script/pdc/run.sh
script/pdc/run_inputs.py script/pdc/run_pipeline.py script/pdc/runtime.sh script/pdc/stage.sh
script/pdc/start_manual.sh script/pdc/submit.sh script/pdc/.pdcignore
""".split()


def stage(root, parent, mind_zip=None):
    for name in FILES:
        source = root / name
        if (not source.is_file() or source.resolve() != root.resolve() / name
                or source.stat().st_size > 1024 * 1024):
            raise ValueError(f"Missing, linked or oversized allowlisted file: {name}")
    target = Path(tempfile.mkdtemp(prefix="news-rec-code-", dir=parent))
    try:
        for name in FILES:
            dest = target / (".pdcignore" if name == "script/pdc/.pdcignore" else name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, dest)
        if mind_zip is not None:
            copy_mind_zip(mind_zip, target)
    except (Exception, KeyboardInterrupt):
        shutil.rmtree(target)
        raise
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", required=True)
    parser.add_argument("--mind-zip", type=Path)
    args = parser.parse_args()
    print(stage(Path(__file__).resolve().parents[2], args.parent, args.mind_zip))
