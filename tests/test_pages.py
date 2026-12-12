import re

from lynceus import browser as B
from lynceus.htmlkit import inline_fonts
from lynceus.demo import TEMPLATE as LIVE
from lynceus.redteam.view import TEMPLATE as REDTEAM


def test_inline_fonts_removes_remote_links():
    for template in (LIVE, REDTEAM):
        html = inline_fonts(template.read_text(encoding="utf-8"))
        assert "googleapis" not in html and "gstatic" not in html
        assert html.count("@font-face") == 6
        assert "data:font/woff2;base64," in html
        urls = set(re.findall(r"https?://[^\s\"')]+", html))
        assert urls <= {"http://www.w3.org/2000/svg"}, urls


def test_browser_candidates_order():
    assert B.browser_candidates(None, "Windows") == ["bundled", "msedge", "chrome"]
    assert B.browser_candidates("/opt/chrome", "Linux")[0] == "/opt/chrome"


def test_ffmpeg_path_falls_back_to_the_system(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_imageio(name, *args, **kwargs):
        if name == "imageio_ffmpeg":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_imageio)
    monkeypatch.setattr(B.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    assert B.ffmpeg_path() == "/usr/bin/ffmpeg"
