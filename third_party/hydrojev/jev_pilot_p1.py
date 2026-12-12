"""Subset of hydrojev/benchmarks/jev_pilot_p1.py from github.com/mutianwei521/hydrojev at commit
891d39037f20035dfdc586d87102d090121bac7c
(MIT license, see LICENSE in this folder).

Copied verbatim from upstream lines 244-245, except where a comment starting with "LYNCEUS change" marks a change.
"""

from __future__ import annotations

import json
from typing import Any, Mapping


def canonical_bytes(request: Mapping[str, Any]) -> bytes:
    return json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
