"""Local-first input checks and explicit, read-only AFS downloads."""
from contextlib import contextmanager
import getpass
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
from urllib.parse import urlsplit
import warnings
import zipfile
import zlib

from script.pdc.model_cache import Hadoop, safe_name


class Stop(RuntimeError):
    """Message is safe to show; never attach Hadoop output or a URI."""


MIND = "MINDlarge_train"
TSVS = {"news.tsv", "behaviors.tsv"}


def present(path):
    return os.path.lexists(path)


def file_ok(path):
    return not path.is_symlink() and path.is_file() and path.stat().st_size > 0


def afs_uri(key):
    value = os.environ.get(key, "").rstrip("/")
    try:
        p = urlsplit(value)
        if (p.scheme in ("afs", "hdfs") and p.netloc and not p.username
                and "@" not in p.netloc and not (p.query or p.fragment)
                and p.path.startswith("/") and ".." not in PurePosixPath(p.path).parts
                and re.fullmatch(r"[A-Za-z0-9_./:-]+", value)):
            return value
    except ValueError:
        pass
    raise Stop(f"请在私密运行时配置中设置 {key} 为完整且不含凭据的 AFS URI。")


@contextmanager
def afs_reader():
    fs, ugi = os.environ.get("AFS_FS_NAME"), os.environ.get("AFS_UGI")
    if fs and not ugi:
        try:
            # Never fall back to visible input (including non-interactive PDC tasks).
            with open("/dev/tty", "w") as tty, warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                ugi = getpass.getpass("AFS UGI（隐藏输入）: ", stream=tty)
        except (OSError, EOFError, getpass.GetPassWarning):
            raise Stop("无可安全读取的交互终端；请用私密运行时配置注入 AFS_UGI。") from None
    try:
        hadoop = Hadoop(read_only=True, credentials=(fs, ugi))
    except (RuntimeError, OSError):
        raise Stop("AFS 客户端未就绪；检查 HADOOP_BIN、AFS_FS_NAME/AFS_UGI 或已授权的容器配置。") from None
    try:
        yield hadoop
    finally:
        hadoop.close()


def mind_zip(path, extract=None, compare=None):
    try:
        with zipfile.ZipFile(path) as z:
            entries = {}
            for item in z.infolist():
                parts = PurePosixPath(safe_name(item.filename)).parts
                if item.is_dir() or (len(parts) == 2 and parts[0] != MIND):
                    continue
                if len(parts) not in (1, 2) or parts[-1] not in TSVS:
                    continue
                name = parts[-1]
                if (name in entries or not item.file_size
                        or stat.S_ISLNK(item.external_attr >> 16)):
                    raise ValueError("ambiguous MIND TSV")
                entries[name] = item
            if set(entries) != TSVS:
                raise ValueError("missing MIND TSV")
            for name, item in entries.items():
                if compare is not None:
                    if (compare / name).stat().st_size != item.file_size:
                        raise ValueError("extracted MIND size mismatch")
                    continue
                with z.open(item) as src:
                    if extract is None:
                        while src.read(8 * 1024 * 1024):
                            pass  # checks length and CRC, even in --check
                    else:
                        with (extract / name).open("xb") as dst:
                            shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile, EOFError, zlib.error):
        raise Stop("MIND ZIP/TSV 不完整或与解压文件大小不符；保留原文件，请检查来源或更换本地输入目录。") from None


def mind_input(raw, check, reader=None):
    extracted = raw / MIND
    archive = raw / f"{MIND}.zip"
    if present(extracted):
        if (extracted.is_symlink() or not extracted.is_dir()
                or not all(file_ok(extracted / n) for n in TSVS)):
            raise Stop(f"MIND 解压目录不完整：{extracted}；请先人工检查/移走，不会覆盖或回退。")
        if file_ok(archive):
            mind_zip(archive, compare=extracted)
        return
    if present(archive):
        if not file_ok(archive):
            raise Stop(f"本地 MIND ZIP 路径无效：{archive}；保留原文件。")
        if check:
            mind_zip(archive)
            return
    elif check or reader is None:
        raise Stop(f"缺少本地 MIND：{archive}；当前模式不访问 AFS。")
    else:
        if not os.environ.get("NEWS_REC_MIND_AFS_URI"):
            raise Stop(f"缺少本地 MIND：{archive}。目前不能假设 AFS ZIP 已上传；请提供本地有效 ZIP 或显式配置已确认可读的 NEWS_REC_MIND_AFS_URI。")
        uri = afs_uri("NEWS_REC_MIND_AFS_URI")
    raw.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mind-get-", dir=raw) as tmp:
        tmp = Path(tmp)
        staged = tmp / MIND
        staged.mkdir()
        remote = not present(archive)
        source = tmp / archive.name if remote else archive
        if remote:
            try:
                reader().run("-get", uri, str(source))
            except (OSError, RuntimeError) as error:
                if isinstance(error, Stop):
                    raise
                raise Stop("MIND AFS 读取失败：目标可能未上传、无读取权限或网络不可达；请提供本地有效 ZIP 或已确认可读的 URI。不尝试写入 AFS。") from None
        mind_zip(source, staged)
        if present(extracted):
            raise Stop("MIND 解压目标已出现；拒绝覆盖。")
        if remote:
            os.link(source, archive)
        staged.rename(extracted)


def remote_listing(hadoop, folder):
    result = {}
    for line in hadoop.run("-ls", folder).stdout.splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r"[-d][rwxstST-]{9}[+.]?", fields[0]):
            continue
        name = PurePosixPath(fields[-1]).name
        if re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in (".", ".."):
            result[name] = 0 if fields[0].startswith("d") else int(fields[-4])
    return result


class ModelFiles:
    def __init__(self, root, reader=None, uri=None):
        self.root, self.reader, self.uri = root, reader, uri
        self.listings = {}
        self.selected = set()

    def listing(self, folder):
        if folder not in self.listings:
            if self.reader:
                self.listings[folder] = remote_listing(self.reader, self.uri + ("/" + folder if folder else ""))
            else:
                path = self.root / folder
                if path.is_symlink():
                    raise ValueError("symlinked module")
                self.listings[folder] = {p.name: p.stat().st_size if file_ok(p) else 0
                                         for p in path.iterdir()}
        return self.listings[folder]

    def get(self, name):
        p = PurePosixPath(safe_name(name))
        if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in p.parts):
            raise ValueError("invalid model filename")
        size = self.listing("/".join(p.parts[:-1])).get(p.name, 0)
        if size <= 0:
            raise ValueError("missing model file")
        dest = self.root / name
        if self.reader and not present(dest):
            dest.parent.mkdir(parents=True, exist_ok=True)
            self.reader.run("-get", self.uri + "/" + name, str(dest))
        if not file_ok(dest) or dest.stat().st_size != size:
            raise ValueError("incomplete model file")
        self.selected.add(dest)
        return dest

    def optional(self, folder, names):
        return [self.get(f"{folder}/{n}" if folder else n) for n in names
                if self.listing(folder).get(n, 0) > 0]

    def weights(self, folder, choices):
        prefix = folder + "/" if folder else ""
        for name in choices:
            if self.listing(folder).get(name, 0) <= 0:
                continue
            path = self.get(prefix + name)
            if name.endswith(".index.json"):
                shards = json.loads(path.read_text())["weight_map"]
                if not shards:
                    raise ValueError("empty weight index")
                for shard in sorted(set(shards.values())):
                    if PurePosixPath(shard).name != shard or not shard.endswith("." + name.split(".")[-3]):
                        raise ValueError("invalid shard name")
                    self.get(prefix + shard)
            return
        raise ValueError("missing PyTorch weights")


def validate_stella(files):
    modules = json.loads(files.get("modules.json").read_text())
    if (not modules or modules[0]["type"] != "sentence_transformers.models.Transformer"
            or modules[0]["path"] != ""):
        raise ValueError("missing root Transformer")
    dense = [m for m in modules if m["type"] == "sentence_transformers.models.Dense"]
    if len(dense) != 1 or dense[0]["path"] != "2_Dense_1024":
        raise ValueError("wrong Stella projection module")
    # Validate/collect metadata before fetching the large root weights.
    config = json.loads(files.get("config.json").read_text())
    tokenizer = json.loads(files.get("tokenizer_config.json").read_text())
    if not files.optional("", ("tokenizer.json", "tokenizer.model", "sentencepiece.bpe.model")):
        files.get("vocab.json")
        files.get("merges.txt")
    files.optional("", ("merges.txt", "vocab.json", "special_tokens_map.json", "added_tokens.json",
                        "config_sentence_transformers.json", "sentence_bert_config.json",
                        "generation_config.json", "chat_template.jinja"))
    for obj in (config, tokenizer):
        for refs in (obj.get("auto_map") or {}).values():
            for ref in ([refs] if isinstance(refs, str) else refs or []):
                if ref:
                    module, _, _ = ref.rpartition(".")
                    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", module):
                        raise ValueError("nonlocal dynamic module")
                    files.get(module + ".py")
    files.optional("", sorted(n for n in files.listing("") if n.endswith(".py")))
    for module in modules:
        folder, kind = module["path"], module["type"]
        if kind == "sentence_transformers.models.Transformer" and not folder:
            continue
        if kind == "sentence_transformers.models.Normalize" and not folder:
            continue
        if (kind not in ("sentence_transformers.models.Pooling", "sentence_transformers.models.Dense",
                         "sentence_transformers.models.Normalize")
                or not re.fullmatch(r"\d+_[A-Za-z0-9_]+", folder)):
            raise ValueError("unsupported Stella module")
        if kind == "sentence_transformers.models.Normalize":
            continue  # no parameters
        cfg = json.loads(files.get(folder + "/config.json").read_text())
        if kind.endswith(".Dense"):
            if (cfg.get("in_features"), cfg.get("out_features")) != (1536, 1024):
                raise ValueError("wrong Dense shape")
            files.weights(folder, ("model.safetensors", "pytorch_model.bin"))
    files.weights("", ("model.safetensors", "model.safetensors.index.json",
                       "pytorch_model.bin", "pytorch_model.bin.index.json"))
    return tuple(sorted(files.selected))


def local_stella_files(local):
    try:
        if local.is_symlink() or not local.is_dir():
            raise ValueError("invalid Stella path")
        return validate_stella(ModelFiles(local))
    except (ValueError, OSError, TypeError, KeyError, AttributeError, IndexError):
        raise Stop(f"本地 Stella 结构不完整：{local}；请检查模块/投影/分片或换用新本地目录，不覆盖。") from None


def stella_input(local, check, reader):
    if present(local):
        return local_stella_files(local)
    if check:
        raise Stop(f"缺少本地 Stella：{local}；--check 不访问 AFS。")
    uri = afs_uri("NEWS_REC_STELLA_AFS_URI")
    local.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stella-read-", dir=local.parent) as tmp:
        staged = Path(tmp) / "model"
        staged.mkdir()
        try:
            validate_stella(ModelFiles(staged, reader(), uri))
        except Stop:
            raise
        except (RuntimeError, ValueError, OSError, TypeError, KeyError, AttributeError, IndexError):
            raise Stop("Stella 只读拉取失败：检查 AFS 读权限、目录结构、投影和 PyTorch 分片；不访问公网模型站点、不写 AFS。") from None
        if present(local):
            raise Stop("Stella 本地目标已出现；拒绝覆盖。")
        staged.rename(local)
    return local_stella_files(local)
