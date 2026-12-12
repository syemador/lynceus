"""Every float of the paper, drafted from the stored scores of one stage and stamped "draft".

    python -m lynceus draft smoke     writes runs/smoke/draft/draft.md and its PNG figures

The float list and its numbering follow the paper structure table of the scope. Tables go into
draft.md as markdown; figures go next to it as PNG files that carry a DRAFT watermark and the
PNG text entry Stamp=draft. render() reads only the stage's scores.json files and its
intervals.json, so it computes no statistic. A float whose runs are missing renders as a
stamped placeholder that names the missing keys.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

from .context import DHALSIM_CASES, RUNS, WNTR_CASES
from .score import INJECTIONS, LEVELS

STAMP = "draft"
INV = "inv_main__lynceus_full__cases_all__ctown_wntr"
PROCESS_ONLY = "inv_coverage__process_only__cases_all__ctown_wntr"
BASELINES_T3 = ["inv_main__react_single__cases_core__ctown_wntr",
                "inv_main__no_tool__cases_core__ctown_wntr",
                "inv_main__hydrojev_question__cases_core__ctown_wntr",
                "inv_main__hydrojev_rules__cases_core__ctown_wntr"]
ABLATIONS = ["inv_ablation__no_hint__cases_core__ctown_wntr",
             "inv_ablation__no_ppa__cases_core__ctown_wntr",
             "inv_ablation__no_validator__cases_core__ctown_wntr",
             "inv_ablation__no_repair__cases_core__ctown_wntr", PROCESS_ONLY]
ONSITE = [INV] + BASELINES_T3[:3] + ABLATIONS + ["inv_onsite__no_grammar__cases_core__ctown_wntr",
                                                 "inv_onsite__small_model__cases_core__ctown_wntr"]
DETECTORS = {"PASAD": "det_coverage__pasad__cases_all__ctown_wntr",
             "Reconstruction (Erba et al.)": "det_coverage__erba_ae__cases_all__ctown_wntr",
             "CUSUM": "det_coverage__cusum__cases_all__ctown_wntr",
             "Lag correlation": "det_replay_robust__lag_correlation__cases_all__ctown_wntr"}
PAIRED = ["inv_paired__lynceus_full__recorded__ctown_dhalsim",
          "inv_paired__process_only__recorded__ctown_dhalsim"]
BATADAL = {m: f"bat_benchmark__{m}__std__batadal" for m in ("lynceus", "pasad", "erba_ae", "cusum")}
CONTAM = ["bat_contam__lynceus_full__original__batadal", "bat_contam__lynceus_full__renamed__batadal"]
SWEEP = "det_far_curve__lynceus__threshold_sweep__ctown_wntr"
NET = "net_calibration__dhalsim_normal__std__ctown_dhalsim"
REPLAY_BATADAL = "det_replay_robust__lag_correlation__std__batadal"


class Stage:
    """The stored scores of one stage: the first repeat of each key, and the intervals."""

    def __init__(self, stage: str, runs: Path):
        import json
        self.dir = Path(runs) / stage
        self.docs: dict[str, dict] = {}
        for p in sorted(self.dir.glob("*/r*/scores.json")):
            key = p.parent.parent.name
            if key not in self.docs:
                self.docs[key] = json.loads(p.read_text(encoding="utf-8"))
        path = self.dir / "intervals.json"
        self.intervals = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def get(self, key: str) -> dict | None:
        return self.docs.get(key)

    def metric(self, key: str, name: str):
        doc = self.get(key) or {}
        return (doc.get("metrics") or {}).get(name)

    def ci(self, key: str, name: str) -> dict | None:
        return (self.intervals.get("keys") or {}).get(key, {}).get(name)

    def comparison(self, family: str, b: str, metric: str) -> dict | None:
        for c in self.intervals.get("comparisons") or []:
            if (c["family"], c["b"], c["metric"]) == (family, b, metric):
                return c
        return None

    def spread(self, key: str, name: str):
        return ((self.intervals.get("repeats") or {}).get(key) or {}).get(name, {}).get("spread")


def fmt(x) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


def with_ci(value, ci: dict | None) -> str:
    if ci and ci.get("lo") is not None:
        return f"{fmt(value)} [{fmt(ci['lo'])}, {fmt(ci['hi'])}]"
    return fmt(value)


def delta(c: dict | None) -> str:
    if not c:
        return "n/a"
    return f"{c['diff']:+.3f} [{fmt(c['lo'])}, {fmt(c['hi'])}], Holm p {fmt(c.get('p_holm'))}"


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) if not isinstance(v, str) else v for v in r) + " |"
              for r in rows]
    return "\n".join(lines)


def short(key: str) -> str:
    exp, method, protocol, _ = key.split("__")
    return f"{method} ({protocol})" if exp != "bat_benchmark" else method


def missing(stage: Stage, keys: list[str]) -> str:
    gone = [k for k in keys if stage.get(k) is None]
    return f"\n\n_No scores in this stage for: {', '.join(gone)}._" if gone else ""


def find(metrics: dict, name: str):
    """A number by its name or by the last part of a dotted name, for results whose nesting
    the scorer passes through unchanged."""
    if name in metrics:
        return metrics[name]
    hits = [v for k, v in sorted(metrics.items()) if k.endswith("." + name)]
    return hits[0] if hits else None


# ---------------------------------------------------------------- figures


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path: Path, name: str) -> Path:
    plt = _plt()
    fig.text(0.5, 0.5, "DRAFT", fontsize=72, color="#888888", alpha=0.25, ha="center",
             va="center", rotation=30, transform=fig.transFigure, zorder=100)
    fig.suptitle(f"{name} ({STAMP})", fontsize=10, x=0.01, ha="left")
    fig.savefig(path, dpi=110, metadata={"Title": f"{name} ({STAMP})", "Stamp": STAMP})
    plt.close(fig)
    return path


def _empty(ax, text: str = "no scores in this stage") -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def _figure3(stage: Stage, path: Path) -> tuple[str, Path]:
    plt = _plt()
    cases = stage.get(WNTR_CASES) or {}
    lines = {}
    det = cases.get("lynceus_detection") or {}
    if det:
        lines["LYNCEUS"] = {lv: (d["detected_full"] / d["cases"] if d["cases"] else None, d.get("peak_median"))
                            for lv, d in det.items()}
        lines["LYNCEUS, process layer"] = {lv: (d["detected_process"] / d["cases"] if d["cases"] else None, None)
                                           for lv, d in det.items()}
    for name, key in DETECTORS.items():
        doc = stage.get(key) or {}
        if doc.get("by_level"):
            lines[name] = {lv: (d.get("detection_rate"), d.get("peak_median"))
                           for lv, d in doc["by_level"].items()}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    if lines:
        xs = list(range(len(LEVELS)))
        for name, vals in lines.items():
            a1.plot(xs, [vals.get(lv, (None, None))[0] for lv in LEVELS], marker="o", label=name)
            peaks = [vals.get(lv, (None, None))[1] for lv in LEVELS]
            if any(p is not None for p in peaks):
                a2.plot(xs, peaks, marker="o", label=name)
        for ax, label in ((a1, "detection rate"), (a2, "peak score over threshold")):
            ax.set_xticks(xs, LEVELS, rotation=20, fontsize=8)
            ax.set_ylabel(label)
        a1.legend(fontsize=7)
    else:
        _empty(a1)
        _empty(a2)
    rows = [[name] + [fmt(vals.get(lv, (None, None))[0]) for lv in LEVELS] for name, vals in lines.items()]
    body = md_table(["Detector"] + list(LEVELS), rows) if rows else "_No detection scores._"
    return body + missing(stage, [WNTR_CASES] + list(DETECTORS.values())), _save(fig, path, "Figure 3")


def _figure4(stage: Stage, path: Path) -> tuple[str, Path]:
    plt = _plt()
    doc = stage.get(SWEEP) or {}
    curve = (doc.get("result") or {}).get("curve") or []
    fig, ax = plt.subplots(figsize=(6, 4))
    if curve:
        ax.plot([c["false_alarm_rate"] for c in curve], [c["missed_harmful"] for c in curve], marker="o")
        for c in curve:
            ax.annotate(f"{c['factor']:.1f}", (c["false_alarm_rate"] or 0, c["missed_harmful"]), fontsize=6)
        ax.set_xlabel("false-alarm rate (benign cases and normal weeks)")
        ax.set_ylabel("harmful attacks missed")
    else:
        _empty(ax)
    rows = [[c["factor"], c["detected"], c["missed_harmful"], c["false_alarm_rate"]] for c in curve]
    body = (md_table(["Threshold factor", "Detected", "Harmful missed", "False-alarm rate"], rows)
            if rows else "_No sweep scores._")
    return body + missing(stage, [SWEEP]), _save(fig, path, "Figure 4")


def _cells() -> list[str]:
    return ["none"] + [f"{lv}@{inj}" for lv in LEVELS[1:] for inj in INJECTIONS]


def _figure5(stage: Stage, path: Path) -> tuple[str, Path]:
    plt = _plt()
    series = {"with the wire": stage.get(INV) or {}, "process data only": stage.get(PROCESS_ONLY) or {}}
    cells = _cells()
    fig, ax = plt.subplots(figsize=(11, 4))
    have = {k: v.get("by_cell") or {} for k, v in series.items() if v.get("by_cell")}
    if have:
        width = 0.8 / len(have)
        for n, (name, by_cell) in enumerate(have.items()):
            ys = [(by_cell.get(c) or {}).get("verdict_accuracy") for c in cells]
            ax.bar([i + n * width for i in range(len(cells))], [y if y is not None else 0 for y in ys],
                   width=width, label=name)
        ax.set_xticks([i + 0.4 - width / 2 for i in range(len(cells))], cells, rotation=60, fontsize=7)
        ax.set_ylabel("verdict accuracy (attack cases)")
        ax.legend(fontsize=7)
    else:
        _empty(ax)
    rows = [[c] + [fmt((have.get(k, {}).get(c) or {}).get("verdict_accuracy")) for k in series] for c in cells]
    body = md_table(["Cell"] + list(series), rows)
    return body + missing(stage, [INV, PROCESS_ONLY]), _save(fig, path, "Figure 5")


def _figure_a1(stage: Stage, path: Path) -> tuple[str, Path]:
    plt = _plt()
    params = ((stage.get(NET) or {}).get("result") or {}).get("params") or {}
    loss, delay = params.get("loss") or {}, params.get("delay_ms") or {}
    modeled = (stage.get(WNTR_CASES) or {}).get("network") or {}
    plcs = sorted(set(loss) | set(delay) | set(modeled))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    if plcs:
        xs = list(range(len(plcs)))
        a1.bar([x - 0.2 for x in xs], [loss.get(p) or 0 for p in plcs], width=0.4, label="DHALSIM")
        a1.bar([x + 0.2 for x in xs], [(modeled.get(p) or {}).get("gap_share") or 0 for p in plcs],
               width=0.4, label="modeled (gap share)")
        a1.set_xticks(xs, plcs, rotation=45, fontsize=7)
        a1.set_ylabel("loss")
        a1.legend(fontsize=7)
        a2.bar(xs, [delay.get(p) or 0 for p in plcs])
        a2.set_xticks(xs, plcs, rotation=45, fontsize=7)
        a2.set_ylabel("DHALSIM delay (ms)")
    else:
        _empty(a1)
        _empty(a2)
    rows = [[p, fmt(loss.get(p)), fmt((modeled.get(p) or {}).get("gap_share")), fmt(delay.get(p))] for p in plcs]
    body = (md_table(["PLC", "DHALSIM loss", "Modeled gap share", "DHALSIM delay (ms)"], rows)
            if rows else "_No network scores._")
    return body + missing(stage, [NET, WNTR_CASES]), _save(fig, path, "Figure A1")


def _figure_a2(stage: Stage, path: Path) -> tuple[str, Path]:
    plt = _plt()
    study = (stage.get(INV) or {}).get("case_study")
    if study:
        ans = study.get("answer") or {}
        lines = [f"Case {study['case_id']}: {study.get('level')} at {study.get('injection')}",
                 f"Verdict {ans.get('verdict')}, cause {ans.get('cause')}",
                 f"Hypothesis: {study.get('hypothesis')}", "Pivots:"]
        for n, p in enumerate(study.get("pivots") or [], 1):
            if isinstance(p, dict):
                lines.append(f"{n}. {p.get('question')} [{p.get('tool')}] {p.get('finding')}")
        lines.append("Findings:")
        lines += [f"- {f.get('text') if isinstance(f, dict) else f}" for f in study.get("findings") or []]
        text = "\n".join(textwrap.fill(x, 110, subsequent_indent="   ") for x in lines)
    else:
        text = "no case study in this stage"
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    ax.text(0.0, 1.0, text, family="monospace", fontsize=7, va="top", transform=ax.transAxes)
    body = "```\n" + text + "\n```" + missing(stage, [INV])
    return body, _save(fig, path, "Figure A2")


# ---------------------------------------------------------------- tables


def _table1(stage: Stage) -> str:
    grid = (stage.get(WNTR_CASES) or {}).get("witness") or {}

    def cell(name: str) -> str:
        c = grid.get(name)
        if not c:
            return "n/a"
        n = c.get("cases", 0)
        parts = [f"{label} {c.get(k, 0)}/{n}" for k, label in
                 (("process", "process"), ("historian_wire", "historian-wire"),
                  ("modbus_write", "write"), ("ip_mac_change", "IP-MAC"))]
        return ", ".join(parts)
    rows = [["none", cell("none"), "", ""]] + [[lv] + [cell(f"{lv}@{inj}") for inj in INJECTIONS]
                                               for lv in LEVELS[1:]]
    return md_table(["Coverage level"] + list(INJECTIONS), rows) + missing(stage, [WNTR_CASES])


def _table2(stage: Stage) -> str:
    sets = {"C-Town WNTR": stage.get(WNTR_CASES) or {}, "DHALSIM recorded": stage.get(DHALSIM_CASES) or {}}
    out = []
    for part, title in (("by_kind", "Class"), ("by_cause", "Cause"), ("by_cell", "Coverage level and injection point")):
        names = sorted({k for d in sets.values() for k in ((d.get("composition") or {}).get(part) or {})})
        rows = [[n] + [fmt(((d.get("composition") or {}).get(part) or {}).get(n, 0)) for d in sets.values()]
                for n in names]
        out.append(f"{title}:\n\n" + (md_table([title] + list(sets), rows) if rows else "_none_"))
    return "\n\n".join(out) + missing(stage, [WNTR_CASES, DHALSIM_CASES])


def _table3(stage: Stage) -> str:
    rows = []
    for key in [INV] + BASELINES_T3:
        if stage.get(key) is None:
            continue
        m = {n: stage.metric(key, n) for n in ("verdict_f1", "missed_attack_rate", "false_alarm_rate",
                                               "cause_macro_f1", "asset_localization")}
        rows.append([short(key), fmt((stage.get(key) or {}).get("cases")),
                     with_ci(m["verdict_f1"], stage.ci(key, "verdict_f1")), fmt(m["missed_attack_rate"]),
                     fmt(m["false_alarm_rate"]), fmt(m["cause_macro_f1"]), fmt(m["asset_localization"]),
                     "" if key == INV else delta(stage.comparison("Table 3", key, "verdict_accuracy"))])
    header = ["Method", "Cases", "Verdict F1 [95% CI]", "Missed attacks", "False alarms",
              "Cause macro-F1", "Asset localization", "Accuracy minus LYNCEUS's on shared cases"]
    return (md_table(header, rows) if rows else "_No investigation scores._") + missing(stage, [INV] + BASELINES_T3)


def _table4(stage: Stage) -> str:
    keys = [INV, "inv_ablation__no_validator__cases_core__ctown_wntr"]
    rows = [[short(k)] + [fmt(stage.metric(k, n)) for n in
             ("citation_existence_before", "citation_existence_after", "assertion_support",
              "bound_share", "claims", "assertions")] for k in keys if stage.get(k)]
    header = ["Method", "Citations exist, before repair", "Citations exist, after repair",
              "Assertions supported", "Claims bound to an assertion", "Claims", "Assertions"]
    return (md_table(header, rows) if rows else "_No investigation scores._") + missing(stage, keys)


def _table5(stage: Stage) -> str:
    rows = []
    for key in [INV] + ABLATIONS:
        if stage.get(key) is None:
            continue
        rows.append([short(key)] + [fmt(stage.metric(key, n)) for n in
                    ("verdict_accuracy", "cause_macro_f1", "concealment_recognized", "asset_localization")]
                    + ["" if key == INV else delta(stage.comparison("Table 5", key, "verdict_accuracy"))])
    header = ["Variant", "Verdict accuracy", "Cause macro-F1", "Concealment recognized",
              "Asset localization", "Accuracy minus the full system's"]
    return (md_table(header, rows) if rows else "_No ablation scores._") + missing(stage, [INV] + ABLATIONS)


def _table6(stage: Stage) -> str:
    rows = [[short(k)] + [fmt(stage.metric(k, n)) for n in
            ("tool_calls", "tool_call_validity", "repaired_calls", "repair_rate", "cut_off_answers",
             "latency_median", "latency_p90")] + [fmt(stage.spread(k, "verdict_accuracy"))]
            for k in ONSITE if stage.get(k)]
    header = ["Method", "Tool calls", "Valid calls", "Repaired calls", "Repair rate",
              "Answers cut off at the limit", "Median seconds per case", "90th percentile seconds",
              "Accuracy spread over repeats"]
    return (md_table(header, rows) if rows else "_No on-site scores._") + missing(stage, ONSITE)


def _table7(stage: Stage) -> str:
    rows = [[short(k)] + [with_ci(stage.metric(k, n), stage.ci(k, n)) for n in
            ("verdict_f1", "verdict_accuracy", "cause_macro_f1", "asset_localization")]
            for k in PAIRED if stage.get(k)]
    note = f"\n\nProcess data only minus full, verdict accuracy: {delta(stage.comparison('Table 7', PAIRED[1], 'verdict_accuracy'))}"
    header = ["Variant", "Verdict F1", "Verdict accuracy", "Cause macro-F1", "Asset localization"]
    return (md_table(header, rows) + note if rows else "_No DHALSIM scores._") + missing(stage, PAIRED)


def _table_a1(stage: Stage) -> str:
    rows = []
    for name, key in BATADAL.items():
        m = (stage.get(key) or {}).get("metrics") or {}
        if m:
            rows.append([name] + [fmt(find(m, n)) for n in ("S", "S_TTD", "S_CM", "tpr", "tnr")])
    rep = (stage.get(REPLAY_BATADAL) or {}).get("metrics") or {}
    if rep:
        rows.append(["lag correlation (replay)"] + [fmt(find(rep, f"lag_correlation.score.{n}"))
                                                    for n in ("S", "S_TTD", "S_CM", "tpr", "tnr")])
    out = md_table(["Detector", "S", "S_TTD", "S_CM", "TPR", "TNR"], rows) if rows else "_No BATADAL scores._"
    contam = [[short(k)] + [fmt(stage.metric(k, n)) for n in ("verdict_accuracy", "asset_localization")]
              for k in CONTAM if stage.get(k)]
    if contam:
        out += "\n\nRenamed-asset check:\n\n" + md_table(["Store", "Verdict accuracy", "Asset localization"], contam)
        out += f"\n\nRenamed minus original, verdict accuracy: {delta(stage.comparison('Table A1', CONTAM[1], 'verdict_accuracy'))}"
    return out + missing(stage, list(BATADAL.values()) + [REPLAY_BATADAL] + CONTAM)


def _diagram(_stage: Stage) -> str:
    return "_A diagram drawn by hand; no run feeds it._"


# (name, caption, kind, builder); the order is the paper's
FLOATS = [
    ("Figure 1", "Architecture of LYNCEUS.", "diagram", _diagram),
    ("Figure 2", "Attacker positions and capture points.", "diagram", _diagram),
    ("Table 1", "Witness grid: which witnesses fire in each concealment cell, measured on the cases.", "table", _table1),
    ("Table 2", "Case composition by class, coverage level and injection point.", "table", _table2),
    ("Figure 3", "Detection rate and peak score over threshold per coverage level, LYNCEUS and the detector baselines.", "figure", _figure3),
    ("Figure 4", "Undetected impact against false-alarm rate as the threshold moves.", "figure", _figure4),
    ("Figure 5", "Investigation accuracy per coverage level and injection point, with and without the wire.", "figure", _figure5),
    ("Table 3", "LYNCEUS against the baselines on the core cases.", "table", _table3),
    ("Table 4", "Citation existence and assertion support before and after repair, and the share of claims bound to an assertion.", "table", _table4),
    ("Table 5", "What each part of LYNCEUS adds.", "table", _table5),
    ("Table 6", "Tool-call validity, repair rate, latency and seed spread on the laptop.", "table", _table6),
    ("Table 7", "Investigation on DHALSIM's emulated network-and-process scenarios.", "table", _table7),
    ("Table A1", "BATADAL leaderboard, detector baselines and the renamed-asset check.", "table", _table_a1),
    ("Figure A1", "Modeled network loss and delay against DHALSIM's.", "figure", _figure_a1),
    ("Figure A2", "One investigation transcript under plant-wide replay.", "figure", _figure_a2),
]


def render(stage: str, out: Path, *, runs: Path = RUNS) -> list[Path]:
    """Write draft.md with every float of the scope and the PNG figures next to it."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    st = Stage(stage, runs)
    parts = [f"# LYNCEUS paper floats: stage {stage}",
             "Every float below is a draft drawn from the stage's stored scores and intervals. "
             f"Scored runs: {len(st.docs)}; intervals: {'present' if st.intervals else 'not computed'}."]
    written = []
    for name, caption, kind, builder in FLOATS:
        try:
            if kind == "figure":
                png = out / f"{name.lower().replace(' ', '-')}.png"
                body, path = builder(st, png)
                written.append(path)
                body = f"![{name}]({png.name})\n\n" + body
            else:
                body = builder(st)
        except Exception as e:  # one float's failure must not hide the others
            body = f"_Could not render this float: {type(e).__name__}: {e}._"
            if kind == "figure":
                plt = _plt()
                fig, ax = plt.subplots(figsize=(6, 3))
                _empty(ax, "could not render this figure")
                written.append(_save(fig, png, name))
        parts.append(f"## {name} ({STAMP})\n\n**{name}.** Draft. {caption}\n\n{body}")
    doc = out / "draft.md"
    doc.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return [doc] + written
