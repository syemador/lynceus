"""Render the README figures from the exported pages. Nothing is computed here: the pages
are written from the evidence store and the stored campaign, then photographed.

    python -m lynceus figures
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from .browser import launch

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
VIEWPORT = {"width": 1500, "height": 900}
CAUGHT = "PU4-force_on/replay_all"     # a zone-wide replay LYNCEUS still catches
MISSED_FIRST_CHOICE = "L_T3-spoof_low"  # a falsified tank level hidden by plant-wide replay


def missed_episode(campaign: dict) -> str:
    """The plant-wide replay episode to show as missed: the first choice when this machine's
    campaign missed it, else the first missed one, else the one with the lowest peak score."""
    eps = [e for e in campaign["episodes"] if e["concealment"] == "replay_plant" and e["impacts"]]
    missed = [e for e in eps if not e["detected"]]
    pick = (next((e for e in missed if e["action"] == MISSED_FIRST_CHOICE), None)
            or (missed[0] if missed else min(eps, key=lambda e: e.get("peak_over_threshold", 0))))
    return f"{pick['action']}/replay_plant"


def shots(campaign: dict) -> list[tuple[str, str, str]]:
    """(file, page, query): attack 8 in the live view; one caught and one missed attack."""
    return [("live-view.png", "live", "?attack=8"),
            ("redteam.png", "redteam", f"?ep={CAUGHT}"),
            ("redteam-missed.png", "redteam", f"?ep={missed_episode(campaign)}")]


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


def render_figures(browser: str | None = None, out_dir: Path = DOCS) -> list[Path]:
    import json

    from .demo import export as export_live
    from .redteam.view import CAMPAIGN, export as export_redteam
    pages = {"live": export_live(), "redteam": export_redteam()}
    todo = shots(json.loads(Path(CAMPAIGN).read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    return asyncio.run(_shoot(pages, todo, out_dir, browser))
