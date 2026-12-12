"""Parse the C-Town EPANET model (CTOWN.INP) into nodes and links for the live view."""
from __future__ import annotations

from pathlib import Path

INP = Path(__file__).resolve().parents[1] / "data" / "raw" / "batadal" / "CTOWN.INP"


def _sections(text: str) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    cur = None
    for raw in text.splitlines():
        line = raw.split(";")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            cur = line.strip("[]").upper()
            out.setdefault(cur, [])
            continue
        if cur:
            out[cur].append(line.split())
    return out


def load(path: Path = INP) -> dict:
    s = _sections(path.read_text())
    coords = {r[0]: (float(r[1]), float(r[2])) for r in s.get("COORDINATES", [])}
    kind = {r[0]: "junction" for r in s.get("JUNCTIONS", [])}
    kind.update({r[0]: "tank" for r in s.get("TANKS", [])})
    kind.update({r[0]: "reservoir" for r in s.get("RESERVOIRS", [])})
    nodes = [{"id": n, "x": round(x, 1), "y": round(y, 1), "kind": kind.get(n, "junction")}
             for n, (x, y) in coords.items()]
    links = []
    for r in s.get("PIPES", []):
        links.append({"id": r[0], "a": r[1], "b": r[2], "kind": "pipe"})
    for r in s.get("PUMPS", []):
        links.append({"id": r[0], "a": r[1], "b": r[2], "kind": "pump"})
    for r in s.get("VALVES", []):
        links.append({"id": r[0], "a": r[1], "b": r[2], "kind": "valve"})
    return {"nodes": nodes, "links": [l for l in links if l["a"] in coords and l["b"] in coords]}
