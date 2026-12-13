"""Download DHALSIM's C-Town archive from Zenodo, check it and extract the members the keys read.

    python -m lynceus.dhalsim.fetch [--root DIR] [--members needed|all|none]
    python -m lynceus.dhalsim.fetch --list                   list the members by range request
    python -m lynceus.dhalsim.fetch --member NAME [--out DIR] fetch single members by range request

The archive (8,069,221,529 bytes) downloads through data/raw/dhalsim/ctown_dataset.zip.part and
resumes from there whenever the transfer breaks off; the complete file must match the MD5 that
Zenodo publishes. "needed" extracts every file of the eight recorded scenarios, the loss and
delay tables and the network file of the normal batches, scada_values.csv, ground_truth.csv and
batch_readme.md of every normal batch, and the PLC and SCADA captures of the normal batches the
case sets and the calibration read. The listing and the single-member fetch read the archive's ZIP64 central
directory and one member at a time with HTTP range requests, without the full download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .. import fetch as _fetch
from ..fetch import ROOT, DownloadError, download
from . import plant as P

URL = "https://zenodo.org/records/7957058/files/ctown_dataset.zip?download=1"
SIZE = 8_069_221_529
MD5 = "d74ac686b16f30282c648ea50d1dd070"
ARCHIVE = "ctown_dataset.zip"
DEFAULT_ROOT = ROOT / "data" / "raw" / "dhalsim"
TAIL = 262_144
CHUNK = 1 << 22

__all__ = ["fetch", "verify", "remote_members", "fetch_member", "needed", "Member", "DownloadError"]


@dataclass(frozen=True)
class Member:
    name: str
    size: int            # uncompressed bytes
    compressed: int
    offset: int          # offset of the member's local header in the archive
    method: int          # 0 stored, 8 deflated
    crc: int


def md5_of(path: Path, log: Callable[[str], None] | None = None) -> str:
    """The MD5 of path; with log, a line at least every 30 seconds while it reads."""
    path, h, done = Path(path), hashlib.md5(), 0
    total, last = path.stat().st_size, _fetch._clock()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
            done += len(block)
            now = _fetch._clock()
            if log and now - last >= _fetch.REPORT_SECONDS:
                log(f"{path.name}: checking the MD5, {done / 2**20:,.1f} of {total / 2**20:,.1f} MiB")
                last = now
    return h.hexdigest()


def extract(z: zipfile.ZipFile, infos: list, root: Path, log: Callable[[str], None] | None = None) -> list[Path]:
    """Extract the members `infos` of z under root, skipping a member already there at full size;
    with log, a line at least every 30 seconds and after the last member."""
    out, last = [], _fetch._clock()
    for k, info in enumerate(infos, 1):
        dest = _inside(Path(root), info.filename)
        if not (dest.exists() and dest.stat().st_size == info.file_size):
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            with z.open(info) as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
            part.replace(dest)
        out.append(Path(root) / info.filename)
        now = _fetch._clock()
        if log and (now - last >= _fetch.REPORT_SECONDS or k == len(infos)):
            log(f"extracting: {k} of {len(infos)} members")
            last = now
    return out


def pcap_batches() -> list[int]:
    from .cases import pcap_batches as batches
    return batches()


def needed(name: str, batches: set[int]) -> bool:
    """Whether the keys read this archive member."""
    scen = re.match(rf"{re.escape(P.ANOMALY_DIR)}/([^/]+)/.+", name)
    if scen:
        return scen.group(1) in P.SCENARIOS
    if name in (f"{P.NORMAL_DIR}/network_loss_data.csv", f"{P.NORMAL_DIR}/network_delay_data.csv",
                f"{P.NORMAL_DIR}/output/configuration/map.inp"):
        return True
    m = re.fullmatch(rf"{re.escape(P.NORMAL_DIR)}/output/batch_(\d+)/(.+)", name)
    if not m:
        return False
    batch, rest = int(m.group(1)), m.group(2)
    if rest in ("scada_values.csv", "ground_truth.csv", "configuration/batch_readme.md"):
        return True
    return batch in batches and re.fullmatch(r"(PLC\d+|scada)-eth0\.pcap", rest) is not None


def _marker(archive: Path) -> Path:
    return archive.with_name(archive.name + ".verified")


def _verified(archive: Path, md5: str) -> bool:
    """A marker written after the last MD5 check spares hashing 8 GB on every call."""
    if not archive.exists() or not _marker(archive).exists():
        return False
    st = archive.stat()
    return json.loads(_marker(archive).read_text()) == {"md5": md5, "size": st.st_size,
                                                        "mtime_ns": st.st_mtime_ns}


def _inside(root: Path, name: str) -> Path:
    dest = (root / name).resolve()
    if root.resolve() not in dest.parents:
        raise DownloadError(f"{name}: the member would land outside {root}")
    return dest


def fetch(root: Path = DEFAULT_ROOT, members: str = "needed", log: Callable[[str], None] = print, *,
          url: str = URL, size: int = SIZE, md5: str = MD5) -> list[Path]:
    """Make the archive present and verified under root, then extract the chosen members
    ("needed", "all" or "none"). Returns the extracted paths, or the archive for "none"."""
    if members not in ("needed", "all", "none"):
        raise ValueError(f"members must be needed, all or none, not {members}")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / ARCHIVE
    if _verified(archive, md5):
        log(f"{ARCHIVE}: present, MD5 verified")
    else:
        if not archive.exists():
            log(f"{ARCHIVE}: downloading {size / 2**30:,.1f} GiB from {url}")
            download(url, archive, None, size, log)
        log(f"{ARCHIVE}: checking the MD5")
        got = md5_of(archive, log)
        if got != md5:
            archive.unlink()
            raise DownloadError(f"{ARCHIVE}: MD5 {got} does not match the expected {md5}; the file "
                                "was removed, run the command again")
        st = archive.stat()
        _marker(archive).write_text(json.dumps({"md5": md5, "size": st.st_size,
                                                "mtime_ns": st.st_mtime_ns}))
    if members == "none":
        return [archive]
    batches = set(pcap_batches()) if members == "needed" else set()
    with zipfile.ZipFile(archive) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        pick = infos if members == "all" else [i for i in infos if needed(i.filename, batches)]
        out = extract(z, pick, root, log)
    log(f"{ARCHIVE}: {len(out)} members ready under {root}")
    return out


def verify(root: Path = DEFAULT_ROOT, md5: str = MD5) -> list[str]:
    """What is missing for the DHALSIM keys, without downloading or rehashing: the verified
    archive (its marker must match the file) and every needed member, extracted at full size."""
    root, archive = Path(root), Path(root) / ARCHIVE
    if not _verified(archive, md5):
        return [f"data/raw/dhalsim/{ARCHIVE}"]
    batches = set(pcap_batches())
    with zipfile.ZipFile(archive) as z:
        return [f"data/raw/dhalsim/{i.filename}" for i in z.infolist()
                if not i.is_dir() and needed(i.filename, batches)
                and not ((root / i.filename).exists() and (root / i.filename).stat().st_size == i.file_size)]


# ---------------------------------------------------------------- range requests

def _range(url: str, spec: str, timeout: float = 120.0) -> tuple[bytes, int | None]:
    """Bytes of one HTTP range ("a-b" or "-n"), with the total size from Content-Range."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={spec}", "User-Agent": "lynceus"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 206:
            raise DownloadError(f"{url}: the server ignored the range request (HTTP {resp.status})")
        total = resp.headers.get("Content-Range", "").rpartition("/")[2]
        return resp.read(), int(total) if total.isdigit() else None


def _zip64_extra(extra: bytes, size: int, csize: int, offset: int) -> tuple[int, int, int]:
    pos = 0
    while pos + 4 <= len(extra):
        tag, n = struct.unpack_from("<HH", extra, pos)
        if tag == 0x0001:
            body, k = extra[pos + 4:pos + 4 + n], 0
            vals = []
            for field_value in (size, csize, offset):
                if field_value == 0xFFFFFFFF and k + 8 <= len(body):
                    vals.append(struct.unpack_from("<Q", body, k)[0])
                    k += 8
                else:
                    vals.append(field_value)
            return vals[0], vals[1], vals[2]
        pos += 4 + n
    return size, csize, offset


def remote_members(url: str = URL) -> list[Member]:
    """The archive's members, read from its central directory with range requests."""
    tail, total = _range(url, f"-{TAIL}")
    if total is None:
        raise DownloadError(f"{url}: the server did not report the archive size")
    base = total - len(tail)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise DownloadError(f"{url}: no end of central directory in the last {TAIL} bytes")
    count, cd_size, cd_offset = struct.unpack_from("<HII", tail, eocd + 10)
    loc = tail.rfind(b"PK\x06\x07", 0, eocd)
    if loc >= 0 and loc + 20 == eocd:               # a ZIP64 end record takes precedence
        z64 = struct.unpack_from("<Q", tail, loc + 8)[0]
        rec = tail[z64 - base:z64 - base + 56] if z64 >= base else _range(url, f"{z64}-{z64 + 55}")[0]
        if rec[:4] != b"PK\x06\x06":
            raise DownloadError(f"{url}: the ZIP64 end record is not where its locator points")
        count, cd_size, cd_offset = struct.unpack_from("<QQQ", rec, 32)
    cd = (tail[cd_offset - base:cd_offset - base + cd_size] if cd_offset >= base
          else _range(url, f"{cd_offset}-{cd_offset + cd_size - 1}")[0])
    out, pos = [], 0
    for _ in range(count):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            raise DownloadError(f"{url}: damaged central directory at entry {len(out)}")
        flags, method = struct.unpack_from("<HH", cd, pos + 8)
        crc, csize, size, nlen, xlen, clen = struct.unpack_from("<IIIHHH", cd, pos + 16)
        offset = struct.unpack_from("<I", cd, pos + 42)[0]
        raw = cd[pos + 46:pos + 46 + nlen]
        name = raw.decode("utf-8" if flags & 0x800 else "cp437")
        size, csize, offset = _zip64_extra(cd[pos + 46 + nlen:pos + 46 + nlen + xlen], size, csize, offset)
        out.append(Member(name, size, csize, offset, method, crc))
        pos += 46 + nlen + xlen + clen
    return out


def fetch_member(url: str, member: Member, dest: Path) -> Path:
    """Fetch and unpack one member with two range requests; the CRC-32 must match."""
    head, _ = _range(url, f"{member.offset}-{member.offset + 29}")
    if head[:4] != b"PK\x03\x04":
        raise DownloadError(f"{member.name}: no local header at offset {member.offset}")
    nlen, xlen = struct.unpack_from("<HH", head, 26)
    start = member.offset + 30 + nlen + xlen
    raw = _range(url, f"{start}-{start + member.compressed - 1}")[0] if member.compressed else b""
    if member.method == 8:
        data = zlib.decompressobj(-15).decompress(raw)
    elif member.method == 0:
        data = raw
    else:
        raise DownloadError(f"{member.name}: compression method {member.method} is not supported")
    if len(data) != member.size or zlib.crc32(data) != member.crc:
        raise DownloadError(f"{member.name}: the unpacked bytes do not match the archive's CRC-32")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m lynceus.dhalsim.fetch",
                                description="Download and extract DHALSIM's C-Town archive.")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--members", choices=["needed", "all", "none"], default="needed")
    p.add_argument("--list", action="store_true", help="list the members by range request")
    p.add_argument("--member", action="append", default=[], help="fetch one member by range request")
    p.add_argument("--out", type=Path, help="folder for --member (default: --root)")
    a = p.parse_args(argv)
    if a.list or a.member:
        members = {m.name: m for m in remote_members()}
        if a.list:
            for m in members.values():
                print(f"{m.size:>14,} {m.compressed:>14,} {m.offset:>14,} {m.name}")
        for name in a.member:
            if name not in members:
                raise SystemExit(f"{name}: not in the archive")
            print(fetch_member(URL, members[name], _inside(a.out or a.root, name)))
        return
    fetch(a.root, a.members)


if __name__ == "__main__":
    main()
