"""The browser and the ffmpeg binary that render the figures and the video.

Playwright drives the first browser that starts: an explicit path, Playwright's own Chromium
(python -m playwright install chromium), Microsoft Edge, then Google Chrome. Windows always
has Edge, so the figures render there without a browser download. ffmpeg comes from the
imageio-ffmpeg package, so no system install is needed; a system ffmpeg is the fallback.
"""
from __future__ import annotations

import platform
import shutil


def browser_candidates(explicit: str | None, system: str) -> list[str]:
    order = ["bundled", "msedge", "chrome"] if system == "Windows" else ["bundled", "chrome", "msedge"]
    return ([explicit] if explicit else []) + order


def _launch_kwargs(candidate: str) -> dict:
    kw = {"args": ["--no-sandbox"]} if platform.system() == "Linux" else {}
    if candidate in ("msedge", "chrome"):
        kw["channel"] = candidate
    elif candidate != "bundled":
        kw["executable_path"] = candidate
    return kw


def _no_browser(errors: list[str]) -> RuntimeError:
    return RuntimeError("no browser starts for the figures; run: python -m playwright install "
                        "chromium\n" + "\n".join(errors))


async def launch(p, explicit: str | None = None):
    """Start the first browser that works through an async Playwright instance."""
    errors = []
    for candidate in browser_candidates(explicit, platform.system()):
        try:
            return await p.chromium.launch(**_launch_kwargs(candidate))
        except Exception as e:  # Playwright raises its own error types per failure
            errors.append(f"{candidate}: {str(e).strip().splitlines()[0]}")
    raise _no_browser(errors)


def find_browser(explicit: str | None = None) -> str | None:
    """Name of the first browser that starts, or None."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    with sync_playwright() as p:
        for candidate in browser_candidates(explicit, platform.system()):
            try:
                p.chromium.launch(**_launch_kwargs(candidate)).close()
                return candidate
            except Exception:
                continue
    return None


def ffmpeg_path() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise RuntimeError("ffmpeg not found; run: python -m pip install imageio-ffmpeg")
