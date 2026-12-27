"""Fetch only the published file. Revalidate it before reading any serialized objects."""

import hashlib
import re
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

from breath_gate.config import Config

PUBLISHED_MD5 = "3cca57d393d5be55d803db70ade9c5b5"


def validate(path: Path, config: Config) -> None:
    if path.stat().st_size != config["size"]:
        raise ValueError(f"Unexpected download length: {path.stat().st_size}")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    if digest != config["md5"]:
        raise ValueError(f"MD5 mismatch ({digest}). Preserve file for inspection.")


def download(target: Path, config: Config) -> None:
    if target.exists():
        validate(target, config)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    size = config["size"]
    if offset < size:
        headers = {"Accept-Encoding": "identity", "Range": f"bytes={offset}-"}
        request = Request(config["url"], headers=headers)
        with urlopen(request, timeout=config["timeout_s"]) as response:
            if response.status == 206:
                match = re.fullmatch(
                    r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                )
                if not match or tuple(map(int, match.groups())) != (offset, size - 1, size):
                    raise ValueError("Content-Range does not match the requested file")
            elif response.status == 200 and offset == 0:
                pass
            else:
                raise ValueError("Server did not honor resume. Preserved partial file.")
            with partial.open("ab") as out:
                shutil.copyfileobj(response, out)
    validate(partial, config)
    target.hardlink_to(partial)
    partial.unlink()
