"""Support checking for typed assertions.

An agent states each claim as typed assertions: a signal, the source that reported it, a
relation, a time window, an optional value and the record IDs the assertion rests on. check()
evaluates one assertion on records and says whether they support it, and why.

Sources. historian is the hourly SCADA record. wire_plc and wire_scada are the Modbus/TCP read
responses captured at the PLC side and at the SCADA side of a link. A record is a wire record
when it carries the capture and kind fields.

Hours. Every relation works hour by hour inside the window, both end hours included. A wire
value stands for hour H when it comes from the poll at the top of that hour (a read within the
first 150 seconds), the poll the historian hour corresponds to. Later reads of the hour lie
between the hourly points, so the check never compares them with the historian. Relations
between two sources pair the same hours.

Tolerances, by the kind of signal: tank levels 0.05 m, flows 1.0 L/s, pressures 0.5 m, pump and
valve states exact. Signals of an unknown kind get the level tolerance.

Relations:
  above, below         every reading in the window is above (below) value, within tolerance
  rises, falls         the last reading is above (below) the first by more than tolerance;
                       value, when given, is the least size of the change
  constant             the readings stay within tolerance of each other; value, when given, is
                       the level they hold
  repeats_24h          at least 3 hours of the window, and at least 90 percent of them, repeat
                       the reading of the same source 24 hours earlier within tolerance; the
                       records of both days must be given
  equals_other         in every paired hour the two signals agree within tolerance
  differs_from_other   in every paired hour the two signals differ by more than tolerance
  correlates_with      over at least 3 paired hours both signals move beyond tolerance and their
                       Pearson correlation is at least 0.6 in size
  uncorrelated_with    over at least 3 paired hours one signal stays within tolerance, or the
                       correlation is below 0.3 in size
                       (for both: value, when given, is the coefficient, matched within 0.15)
  event_present        a record of the capture in the window is an event about the signal: a
                       write, ARP or gap record whose tag, PLC, source or destination IP is the
                       signal, or any record whose source or destination MAC address is the
                       signal; other_signal, when given, names the record kind
  event_absent         no such record is among the records, and a record of the same capture
                       lies inside the window to show that the capture covered it

check() evaluates the records it is given. The validator gives it the records the assertion
cites, plus, for event_absent, the matching events of the case's wire datasets in the window.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

from .contract import EVENTS, NEEDS_VALUE, RECORD_KINDS, RELATIONS, SOURCES, TWO_SIGNAL

TOLERANCE = {"level": 0.05, "flow": 1.0, "pressure": 0.5, "state": 0.0}
TOP_OF_HOUR = timedelta(seconds=150)
DAY = timedelta(hours=24)
MIN_PAIRS = 3
REPEAT_SHARE = 0.9
CORRELATED, UNCORRELATED, COEFFICIENT_TOLERANCE = 0.6, 0.3, 0.15
CAPTURE = {"wire_plc": "plc", "wire_scada": "scada"}
SOURCE_NAME = {"historian": "the historian", "wire_plc": "the PLC-side capture",
               "wire_scada": "the SCADA-side capture"}
_MAC = re.compile(r"^[0-9a-f]{2}(:[0-9a-f]{2}){5}$", re.I)


def kind_of(signal: str) -> str | None:
    """level, flow, pressure or state, from a BATADAL column name (L_T3, F_PU4, P_J256, S_PU4)
    or a DHALSIM tag name (T3, PU4F, J256, PU4)."""
    s = str(signal)
    for prefix, kind in (("L_", "level"), ("F_", "flow"), ("P_", "pressure"), ("S_", "state")):
        if s.startswith(prefix):
            return kind
    for pattern, kind in ((r"T\d+", "level"), (r"(PU|V)\d+F", "flow"), (r"(PU|V)\d+", "state"),
                          (r"J\d+", "pressure")):
        if re.fullmatch(pattern, s):
            return kind
    return None


def tolerance(signal: str) -> float:
    return TOLERANCE.get(kind_of(signal), TOLERANCE["level"])


def parse_time(value) -> datetime | None:
    """A naive UTC datetime from an ISO timestamp, or None."""
    if isinstance(value, datetime):
        d = value
    else:
        try:
            d = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    return d.astimezone(timezone.utc).replace(tzinfo=None) if d.tzinfo else d


def hour_of(d: datetime) -> datetime:
    return d.replace(minute=0, second=0, microsecond=0)


def is_wire(record: dict) -> bool:
    return "capture" in record and "kind" in record


def _number(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def historian_hours(records: dict, signal: str) -> dict[datetime, tuple[float, str]]:
    """The historian readings of a signal, keyed by hour."""
    out: dict[datetime, tuple[float, str]] = {}
    for rid in sorted(records):
        r = records[rid]
        if is_wire(r) or signal not in r:
            continue
        d, v = parse_time(r.get("t")), _number(r[signal])
        if d is not None and v is not None:
            out.setdefault(hour_of(d), (v, rid))
    return out


def wire_reads(records: dict, signal: str, capture: str) -> list[tuple[datetime, float, str]]:
    """Every read of a tag at one capture point, in time order."""
    rows = []
    for rid, r in records.items():
        if not is_wire(r) or r.get("capture") != capture or r.get("kind") != "read" \
                or r.get("tag") != signal:
            continue
        d, v = parse_time(r.get("t")), _number(r.get("value"))
        if d is not None and v is not None:
            rows.append((d, v, rid))
    return sorted(rows)


def wire_hours(records: dict, signal: str, capture: str) -> dict[datetime, tuple[float, str]]:
    """The read of each hour's top-of-hour poll, keyed by hour."""
    out: dict[datetime, tuple[float, str]] = {}
    for d, v, rid in wire_reads(records, signal, capture):
        h = hour_of(d)
        if d - h <= TOP_OF_HOUR:
            out.setdefault(h, (v, rid))
    return out


def hourly(records: dict, signal: str, source: str) -> dict[datetime, tuple[float, str]]:
    if source == "historian":
        return historian_hours(records, signal)
    return wire_hours(records, signal, CAPTURE[source])


def matches(record: dict, subject: str, kind: str | None = None) -> bool:
    """Whether a wire record is an event about the subject (see the module docstring)."""
    if kind and record.get("kind") != kind:
        return False
    subject = str(subject).strip()
    if _MAC.match(subject):
        return subject.lower() in (str(record.get("src_mac") or "").lower(),
                                   str(record.get("dst_mac") or "").lower())
    if record.get("kind") == "read" and kind != "read":
        return False  # a routine poll is not an event
    return subject in {str(record.get(k)) for k in ("tag", "plc", "src", "dst")
                       if record.get(k) is not None}


def window_of(assertion: dict) -> tuple[datetime, datetime] | None:
    w = assertion.get("window")
    if not isinstance(w, (list, tuple)) or len(w) != 2:
        return None
    t0, t1 = parse_time(w[0]), parse_time(w[1])
    if t0 is None or t1 is None or t0 > t1:
        return None
    return hour_of(t0), hour_of(t1)


def malformed(assertion) -> str | None:
    """What makes the assertion unreadable, or None when it is well formed."""
    if not isinstance(assertion, dict):
        return "an assertion must be a JSON object"
    sig, rel = assertion.get("signal"), assertion.get("relation")
    if not isinstance(sig, str) or not sig.strip():
        return "signal must name a column or tag"
    if assertion.get("source") not in SOURCES:
        return f"source must be one of {', '.join(SOURCES)}"
    if rel not in RELATIONS:
        return f"relation {rel!r} is not one of {', '.join(RELATIONS)}"
    if window_of(assertion) is None:
        return "window must be [start, end] with two ISO timestamps, start not after end"
    value = assertion.get("value")
    if value is not None and (isinstance(value, bool) or _number(value) is None):
        return "value must be a number or null"
    if rel in NEEDS_VALUE and value is None:
        return f"relation {rel} needs a value"
    if rel in TWO_SIGNAL:
        other = assertion.get("other_signal")
        if not isinstance(other, str) or not other.strip():
            return f"relation {rel} needs other_signal"
        if assertion.get("other_source") not in SOURCES:
            return f"relation {rel} needs other_source, one of {', '.join(SOURCES)}"
    if rel in EVENTS:
        if assertion.get("source") == "historian":
            return "event relations read the wire: use source wire_plc or wire_scada"
        kind = assertion.get("other_signal")
        if kind is not None and kind not in RECORD_KINDS:
            return f"for {rel}, other_signal is null or a record kind: {', '.join(RECORD_KINDS)}"
    return None


def _at(d: datetime) -> str:
    return d.isoformat(timespec="minutes")


def check(assertion: dict, records: dict[str, dict]) -> tuple[bool, str]:
    """Whether the records support the assertion, and why."""
    problem = malformed(assertion)
    if problem:
        return False, problem
    rel = assertion["relation"]
    if rel in EVENTS:
        return _event(assertion, records)
    if rel in TWO_SIGNAL:
        return _pair(assertion, records)
    if rel == "repeats_24h":
        return _repeats(assertion, records)
    return _one(assertion, records)


def _readings(assertion: dict, records: dict) -> list[tuple[datetime, float, str]]:
    sig, src = assertion["signal"], assertion["source"]
    h0, h1 = window_of(assertion)
    if src == "historian":
        return sorted((h, v, rid) for h, (v, rid) in historian_hours(records, sig).items()
                      if h0 <= h <= h1)
    return [(d, v, rid) for d, v, rid in wire_reads(records, sig, CAPTURE[src])
            if h0 <= hour_of(d) <= h1]


def _one(a: dict, records: dict) -> tuple[bool, str]:
    rel, sig = a["relation"], a["signal"]
    where = f"{sig} at {SOURCE_NAME[a['source']]}"
    rows = _readings(a, records)
    if not rows:
        return False, f"no given record holds a reading of {where} inside the window"
    tol = tolerance(sig)
    value = None if a.get("value") is None else float(a["value"])
    vals = [v for _, v, _ in rows]
    if rel == "above":
        d, v, _ = min(rows, key=lambda r: r[1])
        ok = v > value - tol
        return ok, (f"{where} stays above {value:g}; lowest {v:g} at {_at(d)}" if ok
                    else f"{where} reads {v:g} at {_at(d)}, not above {value:g}")
    if rel == "below":
        d, v, _ = max(rows, key=lambda r: r[1])
        ok = v < value + tol
        return ok, (f"{where} stays below {value:g}; highest {v:g} at {_at(d)}" if ok
                    else f"{where} reads {v:g} at {_at(d)}, not below {value:g}")
    if len(rows) < 2:
        return False, f"{rel} needs at least two readings of {where} inside the window"
    if rel in ("rises", "falls"):
        change = vals[-1] - vals[0] if rel == "rises" else vals[0] - vals[-1]
        need = tol if value is None else max(tol, abs(value) - tol)
        ok = change > tol and change >= need
        verb = "rises" if rel == "rises" else "falls"
        return ok, (f"{where} {verb} by {change:g}, from {vals[0]:g} at {_at(rows[0][0])} to "
                    f"{vals[-1]:g} at {_at(rows[-1][0])}"
                    + ("" if ok else f", which is not a change of more than {need:g}"))
    # constant
    spread = max(vals) - min(vals)
    if value is None:
        ok = spread <= tol
        return ok, f"{where} ranges from {min(vals):g} to {max(vals):g} (tolerance {tol:g})"
    off = max(rows, key=lambda r: abs(r[1] - value))
    ok = abs(off[1] - value) <= tol
    return ok, (f"{where} holds {value:g} within {tol:g}" if ok
                else f"{where} reads {off[1]:g} at {_at(off[0])}, not {value:g}")


def _pairs(a: dict, records: dict) -> list[tuple[datetime, float, float]]:
    h0, h1 = window_of(a)
    x = hourly(records, a["signal"], a["source"])
    y = hourly(records, a["other_signal"], a["other_source"])
    return [(h, x[h][0], y[h][0]) for h in sorted(x) if h in y and h0 <= h <= h1]


def _moves(values: list[float], signal: str) -> bool:
    return max(values) - min(values) > tolerance(signal)


def _corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return 0.0 if sxx <= 0 or syy <= 0 else sxy / math.sqrt(sxx * syy)


def _pair(a: dict, records: dict) -> tuple[bool, str]:
    rel, sig, other = a["relation"], a["signal"], a["other_signal"]
    left = f"{sig} at {SOURCE_NAME[a['source']]}"
    right = f"{other} at {SOURCE_NAME[a['other_source']]}"
    pairs = _pairs(a, records)
    if not pairs:
        return False, f"no hour inside the window has given readings of both {left} and {right}"
    tol = max(tolerance(sig), tolerance(other))
    if rel in ("equals_other", "differs_from_other"):
        want_equal = rel == "equals_other"
        bad = [(h, x, y) for h, x, y in pairs if (abs(x - y) <= tol) != want_equal]
        if not bad:
            return True, (f"{left} {'matches' if want_equal else 'differs from'} {right} in all "
                          f"{len(pairs)} paired hours (tolerance {tol:g})")
        h, x, y = bad[0]
        return False, (f"{left} reads {x:g} and {right} reads {y:g} at {_at(h)}, so they "
                       f"{'differ' if want_equal else 'agree within ' + format(tol, 'g')} there")
    if len(pairs) < MIN_PAIRS:
        return False, f"{rel} needs at least {MIN_PAIRS} paired hours; the records give {len(pairs)}"
    xs, ys = [p[1] for p in pairs], [p[2] for p in pairs]
    still = [s for s, v in ((sig, xs), (other, ys)) if not _moves(v, s)]
    r = 0.0 if still else _corr(xs, ys)
    how = (f"{still[0]} does not move beyond its tolerance" if still
           else f"the correlation over {len(pairs)} hours is {r:.2f}")
    ok = (not still and abs(r) >= CORRELATED) if rel == "correlates_with" \
        else (bool(still) or abs(r) < UNCORRELATED)
    if ok and a.get("value") is not None and abs(r - float(a["value"])) > COEFFICIENT_TOLERANCE:
        return False, f"{how}, not {float(a['value']):g}"
    return ok, how


def _repeats(a: dict, records: dict) -> tuple[bool, str]:
    sig = a["signal"]
    where = f"{sig} at {SOURCE_NAME[a['source']]}"
    h0, h1 = window_of(a)
    series = hourly(records, sig, a["source"])
    pairs = [(h, series[h][0], series[h - DAY][0]) for h in sorted(series)
             if h0 <= h <= h1 and h - DAY in series]
    if len(pairs) < MIN_PAIRS:
        return False, (f"repeats_24h needs at least {MIN_PAIRS} hours of {where} inside the window "
                       f"whose reading 24 hours earlier is also given; the records give {len(pairs)}")
    tol = tolerance(sig)
    close = [p for p in pairs if abs(p[1] - p[2]) <= tol]
    ok = len(close) >= REPEAT_SHARE * len(pairs)
    return ok, (f"{len(close)} of {len(pairs)} hours of {where} repeat the reading 24 hours "
                f"earlier within {tol:g}")


def _event(a: dict, records: dict) -> tuple[bool, str]:
    sig, cap = a["signal"], CAPTURE[a["source"]]
    kind = a.get("other_signal")
    h0, h1 = window_of(a)
    inside = []
    for rid, r in records.items():
        d = parse_time(r.get("t")) if is_wire(r) and r.get("capture") == cap else None
        if d is not None and h0 <= hour_of(d) <= h1:
            inside.append((d, rid, r))
    hits = sorted((d, rid) for d, rid, r in inside if matches(r, sig, kind))
    what = f"{kind or 'event'} record about {sig} at {SOURCE_NAME[a['source']]}"
    if a["relation"] == "event_present":
        return (True, f"{hits[0][1]} is a {what} at {_at(hits[0][0])}") if hits \
            else (False, f"no given {what} lies inside the window")
    if not inside:
        return False, (f"no given record of {SOURCE_NAME[a['source']]} lies inside the window, "
                       f"so nothing shows that the capture covered it")
    return (False, f"{hits[0][1]} is a {what} at {_at(hits[0][0])}") if hits \
        else (True, f"no {what} inside the window among {len(inside)} records of that capture")
