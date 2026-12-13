"""Atomic single-file publication; no implicit replacement."""
import os
import tempfile
from pathlib import Path


def publish(path, writer, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    try:
        writer(temporary)
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)  # atomic no-clobber, including concurrent runs
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
