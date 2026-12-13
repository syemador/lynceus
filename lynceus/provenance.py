"""What produced a derived file, so a stale copy is rebuilt rather than read.

Two derived files feed later steps: the simulation blue team (data/processed/models/sim_blue.pkl),
which the case builds read, and the BATADAL evidence store (data/processed/evidence.sqlite),
which the contamination keys read. Each gets a sidecar `<file>.provenance.json` holding the
fingerprint of what produced it: the SHA-256 of its source files, with Windows line endings read
as Unix ones, and the versions of the packages that fit its models. fresh() holds only while the
sidecar matches the sources as they are now, so a pull that changes the simulation or the
detectors makes setup rebuild the file and makes a run refuse the stale copy.
"""
from __future__ import annotations

import hashlib
import json
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCES: dict[str, tuple[str, ...]] = {
    "blue": ("lynceus/redteam/sim.py", "lynceus/redteam/blue.py",
             "lynceus/detect/process_batadal.py", "lynceus/assets.py",
             "data/raw/batadal/CTOWN.INP"),
    "batadal_store": ("lynceus/pipeline.py", "lynceus/data/batadal.py",
                      "lynceus/detect/process_batadal.py", "lynceus/assets.py",
                      "lynceus/fusion.py", "lynceus/schema.py", "lynceus/store.py",
                      "data/raw/batadal/BATADAL_dataset03.csv",
                      "data/raw/batadal/BATADAL_dataset04.csv",
                      "data/raw/batadal/BATADAL_test_dataset.csv"),
}
PACKAGES = ("numpy", "pandas", "scikit-learn", "wntr")


def fingerprint(kind: str, root: Path = ROOT) -> str:
    """The SHA-256 of the sources of `kind` and of the package versions."""
    h = hashlib.sha256()
    for rel in SOURCES[kind]:
        path = Path(root) / rel
        h.update(rel.encode() + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") if path.exists() else b"<missing>")
        h.update(b"\0")
    for name in PACKAGES:
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = "-"
        h.update(f"{name}={version}\0".encode())
    return h.hexdigest()


def sidecar(path: Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".provenance.json")


def stamp(path: Path, kind: str, root: Path = ROOT) -> None:
    """Record that `path` was just produced from the current sources of `kind`."""
    sidecar(path).write_text(json.dumps({"kind": kind, "fingerprint": fingerprint(kind, root)},
                                        indent=2) + "\n", encoding="utf-8")


def fresh(path: Path, kind: str, root: Path = ROOT) -> bool:
    """Whether `path` exists and was produced from the current sources of `kind`."""
    side = sidecar(path)
    if not (Path(path).exists() and side.exists()):
        return False
    try:
        recorded = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return recorded.get("kind") == kind and recorded.get("fingerprint") == fingerprint(kind, root)
