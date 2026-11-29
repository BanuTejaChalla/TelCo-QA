"""Fetch only the Telugu (te) files from the Dakshina tar, without downloading the whole archive.

The archive (dakshina_dataset_v1.0.tar) is an UNCOMPRESSED tar, so we can hop from one
tar header to the next with HTTP Range requests and download only the members we need.

Dakshina: Roark et al., 2020 (LREC). License: CC BY-SA 4.0.
https://github.com/google-research-datasets/dakshina

Usage (from the repo root):
    python scripts/fetch_dakshina_te.py --list                      # show Telugu members + sizes, download nothing
    python scripts/fetch_dakshina_te.py --out C:\\TelcoQA_external   # download the default Telugu subset
    python scripts/fetch_dakshina_te.py --out ... --all-te          # every Telugu file (large)

Re-running is safe: files already downloaded with the right size are skipped.
"""

from __future__ import annotations

import argparse
import http.client
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Iterator, Tuple

URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
BLOCK = 512
CHUNK = 4 * 1024 * 1024

# Default subset: lexicons (word <-> romanizations), romanized sentences, and the native
# Wikipedia training text (for a word-frequency prior).
DEFAULT_PATTERNS = (
    "/te/lexicons/",
    "/te/romanized/",
    "/te/native_script_wikipedia/te.wiki-filt.train.text.shuf.txt.gz",
)


class HttpSource:
    """Reads byte ranges from a URL, reusing one connection and retrying on errors."""

    def __init__(self, url: str):
        parts = urllib.parse.urlparse(url)
        self.host, self.path = parts.netloc, parts.path
        self.conn = None

    def read(self, start: int, length: int) -> bytes:
        if length <= 0:
            return b""
        last_err: Exception | None = None
        for attempt in range(6):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPSConnection(self.host, timeout=60)
                self.conn.request("GET", self.path, headers={"Range": f"bytes={start}-{start + length - 1}"})
                resp = self.conn.getresponse()
                if resp.status == 206:
                    return resp.read()
                if resp.status == 416:  # past end of file
                    resp.read()
                    return b""
                # A 200 means the server ignored Range and would stream the whole file.
                self.conn.close()
                self.conn = None
                raise RuntimeError(f"Server did not honour Range request (HTTP {resp.status})")
            except RuntimeError:
                raise
            except (OSError, http.client.HTTPException) as err:
                last_err = err
                self.conn = None
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Failed to read bytes {start}+{length}: {last_err}")


class LocalSource:
    """Same interface as HttpSource, backed by a local file (used for tests)."""

    def __init__(self, path: str):
        self.path = path

    def read(self, start: int, length: int) -> bytes:
        with open(self.path, "rb") as fh:
            fh.seek(start)
            return fh.read(length)


def _padded(size: int) -> int:
    return (size + BLOCK - 1) // BLOCK * BLOCK


def _parse_size(field: bytes) -> int:
    if field[0] & 0x80:  # base-256 encoding for very large files
        return int.from_bytes(bytes([field[0] & 0x7F]) + field[1:], "big")
    text = field.split(b"\0")[0].strip()
    return int(text, 8) if text else 0


def _parse_pax(payload: bytes) -> dict:
    records, pos = {}, 0
    while pos < len(payload):
        space = payload.index(b" ", pos)
        length = int(payload[pos:space])
        record = payload[space + 1 : pos + length - 1].decode("utf-8", "replace")
        key, _, value = record.partition("=")
        records[key] = value
        pos += length
    return records


def iter_members(src) -> Iterator[Tuple[str, bytes, int, int]]:
    """Yield (name, typeflag, data_offset, size) for each tar member, reading headers only."""
    offset = 0
    pending_name = None
    pending_size = None
    while True:
        header = src.read(offset, BLOCK)
        if len(header) < BLOCK or header == b"\0" * BLOCK:
            return
        name = header[0:100].split(b"\0")[0].decode("utf-8", "replace")
        if header[257:262] == b"ustar":
            prefix = header[345:500].split(b"\0")[0].decode("utf-8", "replace")
            if prefix:
                name = prefix + "/" + name
        size = _parse_size(header[124:136])
        typeflag = header[156:157]
        data_offset = offset + BLOCK

        if typeflag in (b"x", b"L"):  # pax extended header / GNU long name: metadata for the NEXT member
            payload = src.read(data_offset, size)
            if typeflag == b"L":
                pending_name = payload.split(b"\0")[0].decode("utf-8", "replace")
            else:
                records = _parse_pax(payload)
                pending_name = records.get("path", pending_name)
                if "size" in records:
                    pending_size = int(records["size"])
            offset = data_offset + _padded(size)
            continue
        if typeflag == b"g":  # global pax header
            offset = data_offset + _padded(size)
            continue

        if pending_name:
            name = pending_name
        if pending_size is not None:
            size = pending_size
        pending_name = pending_size = None

        yield name, typeflag, data_offset, size
        offset = data_offset + _padded(size)


def wanted(name: str, all_te: bool) -> bool:
    norm = "/" + name.lstrip("./")
    if "/te/" not in norm:
        return False
    return True if all_te else any(p in norm for p in DEFAULT_PATTERNS)


def relative_target(name: str, out_dir: Path) -> Path:
    norm = "/" + name.lstrip("./")
    return out_dir / "te" / norm.split("/te/", 1)[1]


def download_member(src, data_offset: int, size: int, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    with open(part, "wb") as fh:
        done = 0
        while done < size:
            chunk = src.read(data_offset + done, min(CHUNK, size - done))
            if not chunk:
                raise RuntimeError(f"Unexpected end of data while fetching {target.name}")
            fh.write(chunk)
            done += len(chunk)
            print(f"\r  {target.name}: {done / 1e6:.1f}/{size / 1e6:.1f} MB", end="", flush=True)
    part.replace(target)
    print()


def run(src, out_dir: Path | None, list_only: bool, all_te: bool) -> int:
    n_found = 0
    for name, typeflag, data_offset, size in iter_members(src):
        if typeflag not in (b"0", b"\0") or not wanted(name, True):
            continue
        n_found += 1
        in_default = wanted(name, False)
        if list_only:
            print(f"{'*' if in_default else ' '} {size / 1e6:9.2f} MB  {name}")
            continue
        if not (all_te or in_default):
            continue
        print(f"{size / 1e6:9.2f} MB  {name}")
        target = relative_target(name, out_dir)
        if target.exists() and target.stat().st_size == size:
            print(f"  already present, skipping: {target}")
            continue
        download_member(src, data_offset, size, target)
    if list_only:
        print("(* = included in the default download)")
    if n_found == 0:
        print("No Telugu members found - the archive layout may differ from what this script expects.", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="Directory to write the te/ folder into")
    ap.add_argument("--list", action="store_true", help="List matching members and sizes; download nothing")
    ap.add_argument("--all-te", action="store_true", help="Fetch every Telugu file, not just the default subset")
    ap.add_argument("--source", default=URL, help="URL of the tar, or a local tar path (for testing)")
    args = ap.parse_args()
    if not args.list and args.out is None:
        ap.error("--out is required unless --list is given")
    src = LocalSource(args.source) if Path(args.source).exists() else HttpSource(args.source)
    return run(src, args.out, args.list, args.all_te)


if __name__ == "__main__":
    sys.exit(main())
