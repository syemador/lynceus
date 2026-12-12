"""Render the README figures from the exported pages. Nothing is computed here: the live view
is written from the evidence store and the attack sweep from a case set, then photographed.

    python -m lynceus figures [--cases CASE_SET_FOLDER]
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from .browser import launch

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
VIEWPORT = {"width": 1500, "height": 900}


def _truth(cases_root: Path) -> list[dict]:
    lines = (Path(cases_root) / "truth.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def pick(truth: list[dict], injection: str, caught: bool) -> str | None:
    """The page address (?ep=ACTION/VARIANT) of a plant-wide replay at one injection point.

    With caught=True: the first harmful case that the whole stack detects and the process
    detectors alone miss, which is what the wire witness adds. With caught=False: the first
    harmful case nothing detects, the bound of passive detection."""
    cand = [t for t in truth if t["kind"] == "attack" and t["level"] == "replay_plant"
            and t["injection"] == injection and t.get("impacts")]
    hit = [t for t in cand if (t["detected_full"] and not t["detected_process"]) == caught
           and (caught or not t["detected_full"])]
    best = (hit or sorted(cand, key=lambda t: t["peak_over_threshold"] or 0.0))[:1]
    return f"{best[0]['action']}/replay_plant@{injection}" if best else None


def shots(truth: list[dict] | None) -> list[tuple[str, str, str]]:
    """(file, page, query): BATADAL attack 8 in the live view, then, from a case set, a
    plant-wide replay the wire exposes and one that no passive witness can expose."""
    out = [("live-view.png", "live", "?attack=8")]
    if truth:
        wire, bound = pick(truth, "scada_server", True), pick(truth, "plc", False)
        out += [(name, "redteam", f"?ep={ep}") for name, ep in
                (("sweep-wire.png", wire), ("sweep-bound.png", bound)) if ep]
    return out


async def _shoot(pages: dict[str, Path], todo: list, out_dir: Path, browser: str | None) -> list[Path]:
    from playwright.async_api import async_playwright
    done = []
    async with async_playwright() as p:
        b = await launch(p, browser)
        page = await b.new_page(viewport=VIEWPORT)
        for name, which, query in todo:
            await page.goto(pages[which].as_uri() + query)
            await page.wait_for_timeout(1000)
            out = out_dir / name
            await page.screenshot(path=str(out))
            done.append(out)
        await b.close()
    return done


def render_figures(browser: str | None = None, out_dir: Path = DOCS,
                   cases: Path | None = None, log=print) -> list[Path]:
    from .demo import export as export_live
    from .redteam.view import export as export_sweep, latest_cases
    pages = {"live": export_live()}
    cases = cases or latest_cases()
    truth = None
    if cases is None:
        log("no case set yet: only the live view is photographed")
    else:
        pages["redteam"] = export_sweep(cases)
        truth = _truth(cases)
    out_dir.mkdir(parents=True, exist_ok=True)
    return asyncio.run(_shoot(pages, shots(truth), out_dir, browser))
