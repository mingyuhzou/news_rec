"""Read credentials only at explicit submit time; never source shell config."""
import argparse
import getpass
import os
from pathlib import Path
import re
import subprocess
import tempfile
import warnings

from package import stage

UPLOAD_ROOT = os.environ.get("PDC_OUTPUT_PATH", "")


def parse_config(text):
    # Match installed paddlecli ConfigParser's string handling, without eval.
    result = {}
    for line in text.splitlines():
        line = line.strip().replace('"', '').replace("'", "")
        if line and not line.startswith("#") and line.count("=") == 1:
            key, value = line.split("=")
            result[key.strip()] = value.strip()
    return result


def override_config(text, target, fs_ugi=None):
    values = {"output_path": target, "JOB_NAME": os.environ.get("PDC_JOB_NAME", "news-rec")}
    if fs_ugi is not None:
        values["fs_ugi"] = fs_ugi
    replaced = set(values) | {"PDC_AK", "PDC_SK", "AK", "SK"}
    lines = [line for line in text.splitlines()
             if line.partition("=")[0].strip() not in replaced]
    return "\n".join(lines + [f'{key}="{value}"' for key, value in values.items()]) + "\n"


def prompt_fs_ugi():
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            value = getpass.getpass("Tianqi AFS UGI (用户名,密码): ")
        except (getpass.GetPassWarning, EOFError):
            raise SystemExit("需要支持隐藏输入的交互终端；未提交。") from None
    if not re.fullmatch(r"[^,\s=\"']+,[^,\s=\"']+", value):
        raise SystemExit("AFS UGI 格式无效；未提交。")
    return value


def submit(reference, command, mind_zip=None):
    if not UPLOAD_ROOT:
        raise ValueError("Set PDC_OUTPUT_PATH in local settings")
    text = Path(reference).read_text()
    config = parse_config(text)
    if not config.get("fs_name", "").startswith("afs://"):
        raise ValueError("参考配置必须使用 AFS")
    fs_ugi = prompt_fs_ugi() if os.environ.get("PDC_PROMPT_AFS_UGI") == "1" else None
    if fs_ugi is None and not config.get("fs_ugi"):
        raise ValueError("参考配置缺少 fs_ugi")
    target = UPLOAD_ROOT
    # CLI upload_dir_to_fs treats output_path as a path, fs_name separately.
    root = Path(__file__).resolve().parents[2]
    # Both temporary directories live outside repo; private conf never in staging.
    with tempfile.TemporaryDirectory(prefix="news-rec-local-", dir="/tmp") as local:
        os.chmod(local, 0o700)
        conf = Path(local) / "job.conf"
        fd = os.open(conf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(override_config(text, target, fs_ugi))
        try:
            staging = stage(root, local, mind_zip)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"打包失败，未提交：{exc}") from None
        command = [str(conf) if p == "LOCAL_PRIVATE_JOB_CONF"
                   else str(staging) if p == "CODE_ONLY_STAGING" else p
                   for p in command]
        # AFS fs_ugi is independent of PaddleCloud user authentication.
        # Use the client's configured identity, as in the original successful
        # submission; the reference project's PDC keys belong to another user.
        # Never print authenticated argv; do not include it in an exception.
        return subprocess.call(command, cwd=root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--mind-zip", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    raise SystemExit(submit(args.reference, command, args.mind_zip))
