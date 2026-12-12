"""Make the exported pages work without network access: the Barlow fonts (SIL Open Font
License, lynceus/fonts/OFL.txt) are embedded in the page instead of loaded from Google Fonts."""
from __future__ import annotations

import base64
import re
from pathlib import Path

FONTS = Path(__file__).resolve().parent / "fonts"
FACES = [("Barlow", 400, "barlow-latin-400-normal.woff2"),
         ("Barlow", 500, "barlow-latin-500-normal.woff2"),
         ("Barlow", 600, "barlow-latin-600-normal.woff2"),
         ("Barlow Condensed", 500, "barlow-condensed-latin-500-normal.woff2"),
         ("Barlow Condensed", 600, "barlow-condensed-latin-600-normal.woff2"),
         ("Barlow Condensed", 700, "barlow-condensed-latin-700-normal.woff2")]
_REMOTE = re.compile(r'[ \t]*<link[^>]+fonts\.(?:googleapis|gstatic)\.com[^>]*>\n?')


def font_css() -> str:
    rules = []
    for family, weight, name in FACES:
        data = base64.b64encode((FONTS / name).read_bytes()).decode("ascii")
        rules.append(f'@font-face{{font-family:"{family}";font-style:normal;font-weight:{weight};'
                     f'font-display:swap;src:url(data:font/woff2;base64,{data}) format("woff2")}}')
    return "<style>\n" + "\n".join(rules) + "\n</style>\n"


def inline_fonts(html: str) -> str:
    """Drop the Google Fonts links and embed the same faces before </head>."""
    html = _REMOTE.sub("", html)
    return html.replace("</head>", font_css() + "</head>", 1)
