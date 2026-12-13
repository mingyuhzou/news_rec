"""Fail-closed AFS cache. No remote move/delete/overwrite operations."""
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from config.model_cache import MODEL_ID, AFS_PATH, LOCAL_PATH, REVISION


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts or "\\" in name:
        raise ValueError("Unsafe manifest path")
    return name


def inventory(path):
    result = {}
    for p in sorted(path.rglob("*")):
        if p.is_symlink():
            raise ValueError("Symlinks are not accepted")
        if p.is_file() and p.name not in ("_COMPLETE", "manifest.json"):
            name = p.relative_to(path).as_posix()
            result[name] = {"size": p.stat().st_size, "sha256": digest(p)}
    return result


def validate_structure(path, files):
    for name in ("config.json", "tokenizer_config.json"):
        if name not in files:
            raise ValueError("Missing model/tokenizer config")
        json.loads((path / name).read_text())
    if not any(n in files for n in ("tokenizer.json", "tokenizer.model",
                                    "sentencepiece.bpe.model", "vocab.json")):
        raise ValueError("Missing tokenizer data")
    indexes = [n for n in files if n.endswith((".safetensors.index.json", ".bin.index.json"))]
    for name in indexes:
        weights = json.loads((path / name).read_text())["weight_map"]
        if not weights or not all(safe_name(n) in files and files[n]["size"] > 0
                                  for n in weights.values()):
            raise ValueError("Missing weight shards")
    if not indexes and not any(n in files and files[n]["size"] > 0
                               for n in ("model.safetensors", "pytorch_model.bin")):
        raise ValueError("Missing weights/index")
    if any(".incomplete" in n or n.endswith(".tmp") for n in files):
        raise ValueError("Partial download present")


def verify(path):
    raw = (path / "manifest.json").read_bytes()
    if (path / "_COMPLETE").read_text().strip() != hashlib.sha256(raw).hexdigest():
        raise ValueError("Marker does not match manifest")
    manifest = json.loads(raw)
    if manifest["model_id"] != MODEL_ID or not manifest["files"]:
        raise ValueError("Wrong model/empty manifest")
    for name in manifest["files"]:
        safe_name(name)
    if inventory(path) != manifest["files"]:
        raise ValueError("Manifest/file checksum mismatch")
    validate_structure(path, manifest["files"])
    return manifest


class Hadoop:
    def __init__(self, read_only=False, credentials=None):
        self.binary = os.environ.get("HADOOP_BIN") or shutil.which("hadoop")
        if not self.binary:
            raise RuntimeError("Set HADOOP_BIN to the container Hadoop executable")
        self.read_only = read_only
        fs, ugi = credentials or (os.environ.get("AFS_FS_NAME"), os.environ.get("AFS_UGI"))
        self.tmp = tempfile.TemporaryDirectory(prefix="news-rec-afs-private-")
        self.prefix = [self.binary, "fs"]
        if fs or ugi:
            if not fs or not ugi or not fs.startswith(("afs://", "hdfs://")):
                raise RuntimeError("Both research AFS_FS_NAME and AFS_UGI are required")
            tree = ET.Element("configuration")
            for key, value in (("fs.default.name", fs), ("hadoop.job.ugi", ugi)):
                prop = ET.SubElement(tree, "property")
                ET.SubElement(prop, "name").text = key
                ET.SubElement(prop, "value").text = value
            conf = Path(self.tmp.name) / "hadoop-private.xml"
            conf.touch(mode=0o600)
            ET.ElementTree(tree).write(conf, encoding="utf-8")
            self.prefix += ["-conf", str(conf)]
        elif os.environ.get("AFS_USE_CONTAINER_CONFIG") != "1":
            raise RuntimeError("Confirm research cluster/permissions; set AFS credentials "
                               "or AFS_USE_CONTAINER_CONFIG=1 with container Hadoop config")
        # Do not print argv or stderr: either may contain credentials.
        help_text = self.run("-help").stdout
        for token in (("-get", "-ls") if read_only else ("-test", "-get", "-put", "-mkdir", "-ls")):
            if token not in help_text:
                raise RuntimeError("Unsupported Hadoop CLI")

    def run(self, *args, check=True):
        if self.read_only and args[0] not in ("-help", "-get", "-ls"):
            raise RuntimeError("Read-only Hadoop operation rejected")
        env = {k: v for k, v in os.environ.items() if k != "AFS_UGI"}
        result = subprocess.run(self.prefix + list(args), capture_output=True, text=True,
                                errors="replace", env=env)
        if check and result.returncode:
            raise RuntimeError("Hadoop operation failed: %s (rc=%s); check cluster, "
                               "permissions and network privately" % (args[0], result.returncode))
        return result

    def exists(self, path):
        result = self.run("-test", "-e", path, check=False)
        if result.returncode == 0:
            return True
        if result.returncode != 1 or result.stderr.strip():
            raise RuntimeError("AFS existence check failed; not treated as missing")
        # A failed test alone never establishes absence. Require parent read access.
        listing = self.run("-ls", str(PurePosixPath(path).parent)).stdout
        if any(path in line.split() for line in listing.splitlines()):
            raise RuntimeError("AFS test/list inconsistency")
        return False

    def close(self):
        self.tmp.cleanup()


def download(path):
    from modelscope.hub.api import HubApi
    from modelscope import snapshot_download
    # SDK success plus remote file coverage/hash validation, not directory existence.
    # SDK logging can contain signed URLs. Keep third-party output off task logs.
    import logging
    previous = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            remote = HubApi().get_model_files(MODEL_ID, revision=REVISION, recursive=True)
            snapshot_download(MODEL_ID, revision=REVISION, local_dir=str(path))
    finally:
        logging.disable(previous)
    files = inventory(path)
    expected = [item for item in remote if item.get("Type") != "tree"]
    if not expected:
        raise ValueError("SDK returned no file metadata")
    for item in expected:
        name = safe_name(item["Path"])
        if name not in files or files[name]["size"] != int(item["Size"]):
            raise ValueError("SDK download file coverage mismatch")
        sha = item.get("Sha256")
        if not sha or files[name]["sha256"].lower() != sha.lower():
            raise ValueError("SDK hash missing/mismatch; cannot publish")
    validate_structure(path, files)
    raw = json.dumps({"model_id": MODEL_ID, "revision": REVISION, "files": files},
                     sort_keys=True).encode()
    (path / "manifest.json").write_bytes(raw)
    (path / "_COMPLETE").write_text(hashlib.sha256(raw).hexdigest() + "\n")
    verify(path)


def publish(hadoop, path):
    # Fixed target: exclusive claim. An existing incomplete target is never reused.
    if hadoop.exists(AFS_PATH):
        raise RuntimeError("AFS target appeared during download; refusing overwrite")
    hadoop.run("-mkdir", AFS_PATH)
    files = verify(path)["files"]
    directories = sorted({str(PurePosixPath(n).parent) for n in files
                          if str(PurePosixPath(n).parent) != "."},
                         key=lambda n: (n.count("/"), n))
    created = set()
    for directory in directories:
        for parent in reversed(PurePosixPath(directory).parents):
            if str(parent) != "." and str(parent) not in created:
                hadoop.run("-mkdir", AFS_PATH + "/" + str(parent))
                created.add(str(parent))
        if directory not in created:
            hadoop.run("-mkdir", AFS_PATH + "/" + directory)
            created.add(directory)
    for name in list(files) + ["manifest.json"]:
        hadoop.run("-put", str(path / name), AFS_PATH + "/" + name)
    # Read back and hash all uploaded bytes before publishing the final marker.
    with tempfile.TemporaryDirectory(prefix="afs-verify-", dir=path.parent) as tmp:
        copy = Path(tmp) / "model"
        hadoop.run("-get", AFS_PATH, str(copy))
        shutil.copyfile(path / "_COMPLETE", copy / "_COMPLETE")
        verify(copy)
    hadoop.run("-put", str(path / "_COMPLETE"), AFS_PATH + "/_COMPLETE")


def prepare(hadoop, local):
    local.parent.mkdir(parents=True, exist_ok=True)
    if hadoop.exists(AFS_PATH):
        if not hadoop.exists(AFS_PATH + "/_COMPLETE"):
            raise RuntimeError("Existing incomplete AFS target; manual inspection required")
        with tempfile.TemporaryDirectory(prefix="stella-get-", dir=local.parent) as tmp:
            copy = Path(tmp) / "model"
            hadoop.run("-get", AFS_PATH, str(copy))
            verify(copy)
            if local.exists():
                verify(local)  # Never replace existing complete or partial local data.
                if (local / "manifest.json").read_bytes() != (copy / "manifest.json").read_bytes():
                    raise RuntimeError("Existing local model differs; refusing overwrite")
            else:
                copy.rename(local)
        return
    if local.exists():
        if (local / "_COMPLETE").exists():
            verify(local)
        else:
            # SDK resumes existing download; old files are not removed or replaced by us.
            download(local)
    else:
        with tempfile.TemporaryDirectory(prefix="stella-download-", dir=local.parent) as tmp:
            copy = Path(tmp) / "model"
            copy.mkdir()
            download(copy)
            copy.rename(local)
    publish(hadoop, local)


def main():
    hadoop = None
    try:
        if not AFS_PATH:
            raise RuntimeError("Set MODEL_CACHE_AFS_PATH to enable the AFS cache")
        hadoop = Hadoop()
        local = ROOT / LOCAL_PATH
        # Only one cache writer per shared local root; lock is automatically released.
        import fcntl
        local.parent.mkdir(parents=True, exist_ok=True)
        with (local.parent / ".stella-cache.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            prepare(hadoop, local)
        print("Stella cache verified:", local, "(no encoder/training started)")
        return 0
    except Exception as error:
        # Third-party SDK exceptions may include tokens/URLs. Do not dump them.
        if isinstance(error, RuntimeError) and str(error).startswith(
                ("AFS ", "Hadoop ", "Existing ", "Set ", "Both ", "Confirm ", "Unsupported ")):
            print("Cache stopped:", str(error), file=sys.stderr)
        else:
            print("Cache stopped; SDK/filesystem validation failed. No training started.",
                  file=sys.stderr)
        return 1
    finally:
        if hadoop:
            hadoop.close()


if __name__ == "__main__":
    sys.exit(main())
