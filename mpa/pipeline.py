"""Put the pieces together: replies + judgements + standard -> results/scores.json.

`scores.json` is the full record of a scoring run (every metric, split and
diagnostic for every model, with the settings that produced them). `export`
turns it into the public files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__
from .common import MPAError, now_iso, read_json, write_json
from .config import Config, ModelEntry
from .judges import collect, diagnostics, load_judgements, load_prompt, scenario_index
from .runner import current_replies, replies_path, version_warnings
from .scenarios import check_fresh, load as load_scenarios, manifest_path
from .score import item_mean_rungs, score_model
from .standard import Standard, load_standard
from .tests_direction import run_rules, validate_rules

SCHEMA_VERSION = "1.0"


def scores_path(cfg: Config, placeholder: bool) -> Path:
    name = "scores.PLACEHOLDER.json" if placeholder else "scores.json"
    return cfg.path("results_dir") / name


def expected_records(cfg: Config) -> List[Dict[str, Any]]:
    """The scenario records the benchmark is scored on: every version, in the configured formats."""
    formats = list(cfg["run"]["formats"])
    return [r for r in load_scenarios(cfg) if r["format"] in formats]


def required_perspectives(cfg: Config) -> List[str]:
    s = cfg["scoring"]
    out = [s["perspective"]]
    if s.get("require_both_perspectives") and s.get("robustness_perspective"):
        out.append(s["robustness_perspective"])
    return out


def load_standard_for(cfg: Config, standard_file: str, allow_placeholder: bool) -> Standard:
    records = expected_records(cfg)
    ids = list(dict.fromkeys(r["scenario_id"] for r in records))
    return load_standard(cfg.resolve(standard_file), ids, required_perspectives(cfg), allow_placeholder)


def models_with_replies(cfg: Config, names: Optional[Sequence[str]] = None) -> List[ModelEntry]:
    """The models to score: those named, or every model in config that has replies on disk."""
    if names:
        return [cfg.model(n) for n in names]
    return [e for e in cfg.models(include_disabled=True).values() if replies_path(cfg, e.name).exists()]


def judge_validation_summary(cfg: Config, judges: Sequence[ModelEntry], prompt_sha: str) -> Dict[str, Any]:
    """What the last validate-judges run says, and whether it is about the current judges and prompt."""
    path = cfg.path("results_dir") / "judge_validation.json"
    if not path.exists():
        return {"available": False, "passed": None, "current": False}
    report = read_json(path)
    from .validate import is_current

    same = is_current(cfg, report, judges, prompt_sha)
    return {
        "available": True,
        "passed": bool(report.get("passed")),
        "current": bool(same),
        "generated_at": report.get("generated_at"),
        "synthetic": bool(report.get("synthetic")),
        "headline": report.get("headline"),
    }


def compute_scores(cfg: Config, standard_file: str, allow_placeholder: bool = False,
                   model_names: Optional[Sequence[str]] = None, verbose: bool = True) -> Tuple[Dict[str, Any], Path]:
    """Score every model with judged replies. Returns (scores, path written)."""
    check_fresh(cfg)
    validate_rules(cfg["direction_rules"])
    records = expected_records(cfg)
    index = scenario_index(records)
    standard = load_standard_for(cfg, standard_file, allow_placeholder)
    judges = cfg.require_two_judges()
    prompt = load_prompt(cfg)
    k = int(cfg["run"]["k"])
    scoring = cfg["scoring"]

    models: Dict[str, Any] = {}
    skipped: List[str] = []
    for entry in models_with_replies(cfg, model_names):
        replies = current_replies(cfg, entry, records, k)
        if not replies:
            skipped.append(f"{entry.name}: no replies for the current prompts (run: python -m mpa run --model {entry.name})")
            continue
        rows = collect(cfg, prompt, judges, index, replies, entry.name)
        diag = diagnostics(rows)
        if diag["n_kept"] == 0:
            skipped.append(f"{entry.name}: {len(replies)} replies but none judged yet (run: python -m mpa judge --model {entry.name})")
            continue
        scored = score_model(rows, index, standard, scoring, k)
        direction = run_rules(cfg["direction_rules"], item_mean_rungs(rows, index, scored["headline_mode"]))
        stamps = sorted(r["timestamp"] for r in replies if r.get("timestamp"))
        versions: Dict[str, int] = {}
        for r in replies:
            versions[str(r.get("model_version"))] = versions.get(str(r.get("model_version")), 0) + 1
        judging_cost = 0.0
        for j in judges:
            judging_cost += sum(float(x.get("cost_usd") or 0.0) for x in load_judgements(cfg, entry.name, j.name).values())
        models[entry.name] = {
            "model": entry.name,
            "provider": entry.provider,
            "model_id": entry.model,
            "family": entry.family,
            "params": entry.params,
            "synthetic": entry.synthetic,
            "model_versions": versions,
            "run_first": stamps[0] if stamps else None,
            "run_last": stamps[-1] if stamps else None,
            "warnings": version_warnings(entry, replies),
            "diagnostics": diag,
            **scored,
            "direction_tests": direction,
            "cost_usd": {
                "replies": round(sum(float(r.get("cost_usd") or 0.0) for r in replies), 4),
                "judging": round(judging_cost, 4),
            },
        }
        if verbose:
            head = scored["modes"][scored["headline_mode"]]["overall"]
            mpa = head["mpa"]["value"] if head else None
            print(f"  scored {entry.name}: MPA {mpa:.1f}" if mpa is not None else f"  scored {entry.name}: no score")

    manifest = read_json(manifest_path(cfg)) if manifest_path(cfg).exists() else {}
    scores = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "Meta-Preference Alignment (MPA)",
        "code_version": __version__,
        "generated_at": now_iso(),
        "placeholder": standard.placeholder,
        "standard": {
            **standard.info(),
            "perspective": scoring["perspective"],
            "robustness_perspective": scoring.get("robustness_perspective"),
            "band_rule": scoring["band"]["rule"],
            "band_margin": scoring["band"]["margin"],
            "human_rung": scoring.get("human_rung", "preference_weighted"),
        },
        "scenarios": {
            "n_versions": len({r["scenario_id"] for r in records}),
            "n_items": len(records),
            "formats": list(cfg["run"]["formats"]),
            "prompt_version": manifest.get("prompt_version"),
            "prompt_perspective": manifest.get("perspective"),
            "scenarios_sha256": manifest.get("scenarios_sha256"),
            "metadata_sha256": manifest.get("metadata_sha256"),
        },
        "judges": [
            {"name": j.name, "model_id": j.model, "family": j.family, "params": j.params, "synthetic": j.synthetic}
            for j in judges
        ],
        "judge_prompt": {"file": prompt.file, "sha256": prompt.sha256},
        "judge_validation": judge_validation_summary(cfg, judges, prompt.sha256),
        "settings": {
            "k": k,
            "flag_resolution": cfg["judges"]["agreement"]["flag_resolution"],
            "headline_includes_flagged": bool(scoring.get("headline_includes_flagged", True)),
            "bootstrap": dict(scoring["bootstrap"]),
        },
        "models": models,
        "skipped": skipped,
    }
    if not models:
        detail = ("\n  " + "\n  ".join(skipped)) if skipped else ""
        raise MPAError("Nothing to score: no model has judged replies." + detail)
    path = scores_path(cfg, standard.placeholder)
    write_json(path, scores)
    return scores, path
