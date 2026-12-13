"""Download the public datasets into data/raw/, resuming broken downloads and checking hashes.

    python -m lynceus fetch            download what is missing or does not match its hash
    python -m lynceus fetch --force    download everything again

The same downloader fetches the model file (lynceus/localmodel.py).
"""
from __future__ import annotations

import hashlib
import http.client
import socket
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1 << 20
REPORT_SECONDS = 30.0  # a slow transfer still shows it is moving
_clock = time.monotonic


class DownloadError(Exception):
    pass


@dataclass(frozen=True)
class Remote:
    url: str
    path: str                      # destination, relative to the project root
    sha256: str
    size: int | None = None
    member: str | None = None      # zip member to unpack next to the archive
    member_sha256: str | None = None


_BATADAL = "https://www.batadal.net/data/"
DATASETS = [
    Remote(_BATADAL + "BATADAL_dataset03.csv", "data/raw/batadal/BATADAL_dataset03.csv",
           "8ca6cb851242254d2605b5a53ba3ba5009e2213a545d65396615f1ce0b426e1b", 2940389),
    Remote(_BATADAL + "BATADAL_dataset04.csv", "data/raw/batadal/BATADAL_dataset04.csv",
           "4746beab2cfcdb5e68c7fa197a7522aecb70189d61dcc3eb1f870d2ce387068b", 1225392),
    Remote(_BATADAL + "BATADAL_test_dataset.zip", "data/raw/batadal/BATADAL_test_dataset.zip",
           "27e4a15eca583fca8bf133360866189f50af982899ad18b66dff70fb78d1a6fa", 112186,
           member="BATADAL_test_dataset.csv",
           member_sha256="184dfc1581df52193b2acb79164f7ce094f2bb00b1bc2e3c2e70050095065fa5"),
    Remote(_BATADAL + "CTOWN.INP", "data/raw/batadal/CTOWN.INP",
           "9198b0bb43f551b29bfb550e206ff95f1df220118fc0068c7f130cec78d58d9e", 116999),
]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _mib(n: int) -> str:
    return f"{n / 2**20:,.1f} MiB"


# A broken transfer is retried from where it stopped; an HTTP error such as 404 is not.
_RETRY = (ConnectionError, TimeoutError, socket.timeout, http.client.HTTPException)


def _transfer(url: str, part: Path, total: int | None, log, timeout: float) -> int | None:
    """Append the missing bytes of url to part. Returns the total size once known."""
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "lynceus"}
    if have:
        headers["Range"] = f"bytes={have}-"
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 416 and total is not None and have >= total:
            return total  # the partial file already holds every byte
        if e.code >= 500:
            raise ConnectionError(f"HTTP {e.code}") from e
        raise DownloadError(f"{part.name.removesuffix('.part')}: HTTP {e.code} from {url}") from e
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, socket.timeout, ConnectionError)):
            raise ConnectionError(str(e.reason)) from e
        raise DownloadError(f"cannot reach {url} ({e.reason})") from e
    with resp:
        if have and resp.status != 206:  # the server ignored the range: start over
            have = 0
        length = resp.headers.get("Content-Length")
        if total is None and length is not None:
            total = have + int(length)
        if have:
            log(f"{part.name.removesuffix('.part')}: resuming at {_mib(have)}")
        step = max(total // 20, CHUNK) if total else None
        next_report = (have // step + 1) * step if step else None
        last = _clock()
        with open(part, "ab" if have else "wb") as f:
            while block := resp.read(CHUNK):
                f.write(block)
                have += len(block)
                now = _clock()
                if (next_report and have >= next_report) or now - last >= REPORT_SECONDS:
                    done = f"{_mib(have)} of {_mib(total)}" if total else f"{_mib(have)} so far"
                    log(f"{part.name.removesuffix('.part')}: {done}")
                    last = now
                    while next_report and have >= next_report:
                        next_report += step
    return total


def download(url: str, dest: Path, sha256: str | None, size: int | None = None,
             log: Callable[[str], None] | None = None, timeout: float = 60.0,
             attempts: int = 10, sleep=time.sleep) -> Path:
    """Fetch url into dest through dest.part, resuming whenever the transfer breaks off, then
    check SHA-256 (skipped only when the source publishes no hash, as for some release
    assets). A partial file is kept for the next run; only a complete file that fails its hash
    is deleted."""
    log = log or (lambda s: None)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    total = size
    for attempt in range(1, attempts + 1):
        if part.exists() and total is not None and part.stat().st_size > total:
            part.unlink()
        try:
            total = _transfer(url, part, total, log, timeout)
        except _RETRY as e:
            log(f"{dest.name}: transfer broke off ({e}); retrying")
            sleep(min(30.0, 2.0 * attempt))
            continue
        have = part.stat().st_size if part.exists() else 0
        if total is None or have >= total:
            break
        log(f"{dest.name}: the server closed the transfer at {_mib(have)} of {_mib(total)}; resuming")
        sleep(min(30.0, 2.0 * attempt))
    else:
        raise DownloadError(f"{dest.name}: the transfer kept breaking off; run the same command "
                            "again to resume from the partial file")
    got = sha256_of(part) if sha256 else None
    if sha256 and got != sha256:
        part.unlink()
        raise DownloadError(f"{dest.name}: SHA-256 {got[:16]}... does not match the expected "
                            f"{sha256[:16]}...; the file was removed, run the command again")
    part.replace(dest)
    return dest


def _ok(path: Path, sha256: str | None) -> bool:
    return path.exists() and (sha256 is None or sha256_of(path) == sha256)


def fetch(force: bool = False, log: Callable[[str], None] = print, root: Path = ROOT,
          remotes: list[Remote] | None = None) -> list[Path]:
    """Make every dataset file present and verified. Returns the destination paths."""
    out = []
    for r in remotes or DATASETS:
        dest = root / r.path
        member = dest.with_name(r.member) if r.member else None
        if not force and _ok(dest, r.sha256) and (member is None or _ok(member, r.member_sha256)):
            log(f"{r.path}: present, hash verified")
            out.append(member or dest)
            continue
        if force:
            dest.unlink(missing_ok=True)
        log(f"{r.path}: downloading from {r.url}")
        download(r.url, dest, r.sha256, r.size, log)
        if member is not None:
            with zipfile.ZipFile(dest) as z:
                member.write_bytes(z.read(r.member))
            if r.member_sha256 and sha256_of(member) != r.member_sha256:
                member.unlink()
                raise DownloadError(f"{r.member}: unpacked file does not match its SHA-256")
        out.append(member or dest)
    return out


def verify(root: Path = ROOT, remotes: list[Remote] | None = None) -> list[str]:
    """Dataset files that are missing or do not match their hash (empty when all is well)."""
    bad = []
    for r in remotes or DATASETS:
        p = root / r.path
        member = p.with_name(r.member) if r.member else None
        if not _ok(p, r.sha256) or (member is not None and not _ok(member, r.member_sha256)):
            bad.append(r.path)
    return bad
