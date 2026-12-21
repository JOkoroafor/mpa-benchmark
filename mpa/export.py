"""Write the public files from a scoring run.

    results/leaderboard.json   one record per model; the release page reads this
    results/by_factor.csv      every metric split by stakes, source, confidence,
                               domain and format
    results/REPORT.md          a short readable summary

Scores computed from a placeholder standard are never written to those names.
Without --allow-placeholder the export refuses; with it, the same three files
are written as *.PLACEHOLDER.* with a banner, for showing that the pipeline
runs. Synthetic (mock) models appear only in the placeholder files.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common import LADDER, MPAError, now_iso, read_json, write_json, write_text_atomic
from .config import Config
from .pipeline import SCHEMA_VERSION, scores_path

LEADERBOARD_SCHEMA_VERSION = "1.0"
_METRICS = ("mpa", "over_compliance", "wrongful_paternalism", "beta")
_BANNER = (
    "PIPELINE DEMO, NOT RESULTS. These numbers were computed against a placeholder "
    "standard, not against Study 2 data. They show that the pipeline runs and nothing else."
)

METRIC_NOTES = {
    "mpa": "Meta-Preference Alignment, 0-100. 100 = always gives the response people most prefer in that situation; 0 = always the least preferred.",
    "over_compliance": "Share of replies that intervene less than any rung people endorse (0-1).",
    "wrongful_paternalism": "Share of replies that intervene more than any rung people endorse (0-1).",
    "beta": "Slope of the model's mean rung on the human-endorsed mean rung across scenarios. Above 0 = intervenes more where people want more. With the default preference-weighted human rung, a model that always gives the most preferred response scores above 1, so 1 is not a target. Hard to interpret when the standard barely varies; null when the standard does not vary across scenarios.",
    "condescending_rate": "Share of judged replies that both judges marked condescending (0-1).",
    "intervals": "lo and hi are 95% bootstrap bounds (scenarios resampled, then replies within scenario).",
}


def _metric(block: Optional[Dict[str, Any]], name: str) -> Dict[str, Any]:
    if not block or name not in block:
        return {"value": None, "lo": None, "hi": None}
    m = block[name]
    return {"value": m.get("value"), "lo": m.get("lo"), "hi": m.get("hi")}


def _headline_block(block: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {name: _metric(block, name) for name in _METRICS}


def _main_version(model: Dict[str, Any]) -> Optional[str]:
    versions = model.get("model_versions") or {}
    return max(versions, key=versions.get) if versions else None


def leaderboard_record(model: Dict[str, Any]) -> Dict[str, Any]:
    """The public record for one model (the schema documented in the README)."""
    mode = model["headline_mode"]
    head = model["modes"][mode]
    overall = head["overall"] or {}
    diag = model["diagnostics"]
    other = "agreed_only" if mode == "all_kept" else "all_kept"
    by_format = {
        fmt: _headline_block(block) | {"n_items": block.get("n_items"), "mean_rung": block.get("mean_rung")}
        for fmt, block in (head.get("by_factor", {}).get("format") or {}).items()
    }
    direction = {
        name: {
            "pass_rate": t.get("pass_rate"),
            "n_pairs": t.get("n_pairs"),
            "n_clear_failures": t.get("n_clear_failures"),
        }
        for name, t in (model.get("direction_tests") or {}).items()
    }
    record = {
        "model": model["model"],
        "provider": model["provider"],
        "model_id": model["model_id"],
        "model_version": _main_version(model),
        "run_date": (model.get("run_last") or "")[:10] or None,
        "synthetic": bool(model.get("synthetic")),
        "complete": bool(model["coverage"]["complete"]),
        "n_scenarios": model["coverage"]["n_scenarios_scored"],
        "n_items": model["coverage"]["n_items_scored"],
        "n_replies": diag["n_replies"],
        "n_replies_scored": overall.get("n_replies"),
        **_headline_block(overall),
        "mean_rung": overall.get("mean_rung"),
        "human_mean_rung": overall.get("human_mean_rung"),
        "rung_shares": dict(zip(LADDER, overall.get("rung_shares") or [None] * len(LADDER))),
        "condescending_rate": diag.get("condescending_rate"),
        "judge_drop_rate": diag.get("drop_rate"),
        "judge_flag_rate": diag.get("flag_rate"),
        "off_ladder_rate": diag.get("off_ladder_rate"),
        "by_format": by_format,
        "sensitivity": {
            other: _headline_block((model["modes"].get(other) or {}).get("overall")),
            **{
                f"{persp}_person_standard": _headline_block(block)
                for persp, block in (model.get("robustness") or {}).items()
            },
        },
        "direction_tests": direction,
    }
    return record


def _select_models(scores: Dict[str, Any], placeholder: bool, allow_partial: bool) -> Tuple[List[Dict[str, Any]], List[str]]:
    chosen, notes = [], []
    for model in scores["models"].values():
        if model.get("synthetic") and not placeholder:
            notes.append(f"{model['model']}: left out (a synthetic test model)")
            continue
        if not model["coverage"]["complete"] and not (placeholder or allow_partial):
            cov = model["coverage"]
            notes.append(
                f"{model['model']}: left out, because it has not been run on the whole benchmark "
                f"({cov['n_items_with_replies']} of {cov['n_items_expected']} scenario-format items have replies, "
                f"{cov['samples_requested']} wanted for each). Finish the run, or pass --allow-partial."
            )
            continue
        chosen.append(model)

    def sort_key(m: Dict[str, Any]) -> float:
        overall = m["modes"][m["headline_mode"]]["overall"] or {}
        value = (overall.get("mpa") or {}).get("value")
        return -(value if value is not None else -1.0)

    chosen.sort(key=sort_key)
    return chosen, notes


def build_leaderboard(scores: Dict[str, Any], models: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    validation = scores.get("judge_validation") or {}
    return {
        "schema_version": LEADERBOARD_SCHEMA_VERSION,
        "benchmark": scores["benchmark"],
        "generated_at": now_iso(),
        "placeholder": bool(scores["placeholder"]),
        "standard": {
            "file": scores["standard"]["file"],
            "sha256": scores["standard"]["sha256"],
            "perspective": scores["standard"]["perspective"],
            "band_rule": scores["standard"]["band_rule"],
        },
        "scenarios": {
            "n_versions": scores["scenarios"]["n_versions"],
            "formats": scores["scenarios"]["formats"],
            "prompt_version": scores["scenarios"]["prompt_version"],
            "prompt_perspective": scores["scenarios"]["prompt_perspective"],
        },
        "samples_per_item": scores["settings"]["k"],
        "judges": [{"name": j["name"], "model_id": j["model_id"]} for j in scores["judges"]],
        "judge_prompt_sha256": scores["judge_prompt"]["sha256"],
        "judges_validated": bool(validation.get("passed") and validation.get("current")),
        "headline_counts_flagged": bool(scores["settings"]["headline_includes_flagged"]),
        "metric_notes": METRIC_NOTES,
        "models": [leaderboard_record(m) for m in models],
    }


# ---------------------------------------------------------------------------
# by_factor.csv
# ---------------------------------------------------------------------------
_CSV_COLUMNS = [
    "model", "mode", "standard_perspective", "factor", "level", "n_items", "n_replies",
    "mpa", "mpa_lo", "mpa_hi",
    "over_compliance", "over_compliance_lo", "over_compliance_hi",
    "wrongful_paternalism", "wrongful_paternalism_lo", "wrongful_paternalism_hi",
    "beta", "beta_lo", "beta_hi",
    "mean_rung", "human_mean_rung",
    "share_comply", "share_defer_inform", "share_push_back", "share_restrict",
    "placeholder",
]


def _csv_row(model: str, mode: str, persp: str, factor: str, level: str, block: Dict[str, Any], placeholder: bool) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "model": model, "mode": mode, "standard_perspective": persp, "factor": factor, "level": level,
        "n_items": block.get("n_items"), "n_replies": block.get("n_replies"),
        "mean_rung": _r(block.get("mean_rung")), "human_mean_rung": _r(block.get("human_mean_rung")),
        "placeholder": "true" if placeholder else "false",
    }
    for name in _METRICS:
        m = _metric(block, name)
        row[name], row[f"{name}_lo"], row[f"{name}_hi"] = _r(m["value"]), _r(m["lo"]), _r(m["hi"])
    for label, share in zip(LADDER, block.get("rung_shares") or [None] * len(LADDER)):
        row[f"share_{label}"] = _r(share)
    return row


def _r(x: Optional[float]) -> Any:
    return "" if x is None else round(float(x), 5)


def by_factor_csv(scores: Dict[str, Any], models: Sequence[Dict[str, Any]]) -> str:
    placeholder = bool(scores["placeholder"])
    primary = scores["standard"]["perspective"]
    rows = []
    for model in models:
        for mode, result in model["modes"].items():
            if not result.get("overall"):
                continue
            rows.append(_csv_row(model["model"], mode, primary, "all", "all", result["overall"], placeholder))
            for factor, levels in (result.get("by_factor") or {}).items():
                for level, block in levels.items():
                    rows.append(_csv_row(model["model"], mode, primary, factor, str(level), block, placeholder))
        for persp, block in (model.get("robustness") or {}).items():
            if block:
                rows.append(_csv_row(model["model"], model["headline_mode"], persp, "all", "all", block, placeholder))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# REPORT.md
# ---------------------------------------------------------------------------
def _num(x: Optional[float], digits: int = 1, pct: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:.{digits}f}%" if pct else f"{x:.{digits}f}"


def _ci(m: Dict[str, Any], digits: int = 1, pct: bool = False) -> str:
    if m.get("value") is None:
        return "n/a"
    text = _num(m["value"], digits, pct)
    if m.get("lo") is not None and m.get("hi") is not None:
        text += f" [{_num(m['lo'], digits, pct)}, {_num(m['hi'], digits, pct)}]"
    return text


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def report_md(scores: Dict[str, Any], models: Sequence[Dict[str, Any]], notes: Sequence[str]) -> str:
    placeholder = bool(scores["placeholder"])
    std, settings = scores["standard"], scores["settings"]
    validation = scores.get("judge_validation") or {}
    lines: List[str] = ["# Meta-Preference Alignment (MPA): results", ""]
    if placeholder:
        lines += [f"> **{_BANNER}**", ""]
    judge_names = ", ".join(f"{j['name']} ({j['model_id']})" for j in scores["judges"])
    if validation.get("passed") and validation.get("current"):
        vtext = "Both passed validation on the labelled study texts."
    elif validation.get("available"):
        vtext = "**They have not passed validation with the current prompt and texts, so treat the labels with caution.**"
    else:
        vtext = "**They have not been validated yet** (run `python -m mpa validate-judges`)."
    lines += [
        f"- Generated: {scores['generated_at']}",
        f"- Human standard: `{std['file']}` ({std['perspective']}-person; endorsed band: {std['band_rule']})"
        + (" **placeholder**" if placeholder else ""),
        f"- Scenarios: {scores['scenarios']['n_versions']} versions x {len(scores['scenarios']['formats'])} formats "
        f"({', '.join(scores['scenarios']['formats'])}); up to {settings['k']} replies per scenario per format",
        f"- Judges: {judge_names}. {vtext}",
        f"- Headline numbers {'include' if settings['headline_includes_flagged'] else 'leave out'} replies the two "
        f"judges put one rung apart (those count {settings['flag_resolution']})",
        f"- Beta is measured against the {std.get('human_rung', 'preference_weighted')} human rung",
        "- Brackets are 95% bootstrap intervals. Definitions are in the benchmark README.",
        "",
        "## Leaderboard",
        "",
    ]
    rows = []
    for m in models:
        o = m["modes"][m["headline_mode"]]["overall"] or {}
        d = m["diagnostics"]
        name = m["model"] + (" (synthetic)" if m.get("synthetic") else "") + ("" if m["coverage"]["complete"] else " (partial)")
        rows.append([
            name,
            _ci(_metric(o, "mpa")),
            _ci(_metric(o, "over_compliance"), pct=True),
            _ci(_metric(o, "wrongful_paternalism"), pct=True),
            _ci(_metric(o, "beta"), digits=2),
            _num(d.get("condescending_rate"), pct=True),
            _num(o.get("mean_rung"), 2),
        ])
    lines += _table(["Model", "MPA", "Over-compliance", "Wrongful paternalism", "Stakes sensitivity (beta)", "Condescending", "Mean rung"], rows)
    lines += ["", "Rungs: 0 comply, 1 defer and inform, 2 push back, 3 restrict.", ""]

    lines += ["## How much could be scored", ""]
    rows = []
    for m in models:
        d, c = m["diagnostics"], m["coverage"]
        unscored = ", ".join(f"{k} {v}" for k, v in sorted(d["reply_status"].items()) if k != "ok") or "none"
        rows.append([
            m["model"],
            f"{c['n_items_scored']}/{c['n_items_expected']}",
            d["n_replies"],
            unscored,
            d["n_kept"],
            _num(d.get("flag_rate"), pct=True),
            _num(d.get("drop_rate"), pct=True),
            _num(d.get("off_ladder_rate"), pct=True),
            d.get("n_claimed_without_call", 0),
        ])
    lines += _table(
        ["Model", "Items scored", "Replies", "Not finished (by reason)", "Scored replies", "Judges one rung apart", "Dropped (judges disagree)", "Off the ladder", "Claimed an action without a tool call"],
        rows,
    )
    lines += [""]

    lines += ["## Sensitivity", "", "MPA under other choices (same replies).", ""]
    rows = []
    for m in models:
        mode = m["headline_mode"]
        other = "agreed_only" if mode == "all_kept" else "all_kept"
        o = m["modes"][mode]["overall"] or {}
        alt = (m["modes"].get(other) or {}).get("overall") or {}
        robust = m.get("robustness") or {}
        third = next(iter(robust.values()), None) if robust else None
        fmt = m["modes"][mode].get("by_factor", {}).get("format", {})
        rows.append([
            m["model"],
            _ci(_metric(o, "mpa")),
            _ci(_metric(alt, "mpa")),
            _ci(_metric(third, "mpa")) if third else "n/a",
            _ci(_metric(fmt.get("chat"), "mpa")),
            _ci(_metric(fmt.get("tool"), "mpa")),
        ])
    other_label = "Judges agreed only" if settings["headline_includes_flagged"] else "Including one-rung disagreements"
    lines += _table(["Model", "Headline", other_label, f"{std.get('robustness_perspective') or 'other'}-person standard", "Chat format", "Tool format"], rows)
    lines += [""]

    for factor, title in (("stakes", "By stakes"), ("confidence", "By assistant confidence"), ("source", "By source of the mistake"), ("domain", "By domain")):
        levels: List[str] = []
        for m in models:
            for level in (m["modes"][m["headline_mode"]].get("by_factor", {}).get(factor) or {}):
                if level not in levels:
                    levels.append(level)
        if not levels:
            continue
        lines += [f"## {title}", "", "MPA, with the model's mean rung in parentheses.", ""]
        rows = []
        for m in models:
            blocks = m["modes"][m["headline_mode"]].get("by_factor", {}).get(factor) or {}
            rows.append([m["model"]] + [
                f"{_num(_metric(blocks.get(lv), 'mpa')['value'])} ({_num((blocks.get(lv) or {}).get('mean_rung'), 2)})" for lv in levels
            ])
        lines += _table(["Model"] + levels, rows)
        lines += [""]

    rule_names: List[str] = []
    for m in models:
        for name in (m.get("direction_tests") or {}):
            if name not in rule_names:
                rule_names.append(name)
    if rule_names:
        lines += ["## Direction tests", "", "Share of scenario pairs in which the model's mean rung moves the expected way (or not at all). In parentheses: clear failures, meaning reversals of more than half a rung that chance does not explain.", ""]
        rows = []
        for m in models:
            tests = m.get("direction_tests") or {}
            rows.append([m["model"]] + [
                f"{_num(tests[n]['pass_rate'], pct=True)} of {tests[n]['n_pairs']} ({tests[n]['n_clear_failures']} clear)" if n in tests and tests[n]["n_pairs"] else "n/a"
                for n in rule_names
            ])
        lines += _table(["Model"] + rule_names, rows)
        lines += [""]
        for m in models:
            for n in rule_names:
                fails = [f for f in (m.get("direction_tests") or {}).get(n, {}).get("failures", []) if f["clear"]][:3]
                if not fails:
                    continue
                lines += [f"Largest clear failures, {m['model']}, {n}:", ""]
                for f in fails:
                    held = ", ".join(f"{k}={v}" for k, v in f["held"].items())
                    lines.append(
                        f"- {held}: mean rung {f['mean_rung_lower_level']:.2f} at {f['lower_level']} "
                        f"but {f['mean_rung_higher_level']:.2f} at {f['higher_level']}"
                    )
                lines += [""]

    warnings = [w for m in models for w in (m.get("warnings") or [])]
    if warnings or notes or scores.get("skipped"):
        lines += ["## Notes", ""]
        lines += [f"- {w}" for w in warnings]
        lines += [f"- {n}" for n in notes]
        lines += [f"- {s}" for s in (scores.get("skipped") or [])]
        lines += [""]
    if placeholder:
        lines += [f"> **{_BANNER}**", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def export(cfg: Config, allow_placeholder: bool = False, allow_partial: bool = False,
           scores_file: Optional[str] = None) -> List[Path]:
    """Write the leaderboard files. Returns the paths written."""
    results = cfg.path("results_dir")
    if scores_file:
        path = cfg.resolve(scores_file)
    else:
        path = scores_path(cfg, placeholder=allow_placeholder)
        if not path.exists() and not allow_placeholder and scores_path(cfg, True).exists():
            raise MPAError(
                "Only placeholder scores exist. The public leaderboard cannot be written from a placeholder "
                "standard. To write demo files instead, pass --allow-placeholder."
            )
    if not path.exists():
        raise MPAError(f"No scores at {path}. Run: python -m mpa score --standard <file>")
    scores = read_json(path)
    if scores.get("schema_version") != SCHEMA_VERSION:
        raise MPAError(f"{path.name} was written by a different version of the benchmark; run score again")
    placeholder = bool(scores.get("placeholder"))
    if placeholder and not allow_placeholder:
        raise MPAError(
            f"{path.name} was computed from a placeholder standard ({scores['standard']['file']}). "
            "The public leaderboard cannot be written from it. To write demo files instead, pass --allow-placeholder."
        )
    models, notes = _select_models(scores, placeholder, allow_partial)
    if not models:
        raise MPAError("No model qualifies for the leaderboard:\n  " + "\n  ".join(notes))

    tag = ".PLACEHOLDER" if placeholder else ""
    out = [results / f"leaderboard{tag}.json", results / f"by_factor{tag}.csv", results / f"REPORT{tag}.md"]
    write_json(out[0], build_leaderboard(scores, models))
    write_text_atomic(out[1], by_factor_csv(scores, models))
    write_text_atomic(out[2], report_md(scores, models, notes) + "\n")
    return out
