"""From the Study 2 export to the human standard.

Input: the CSV the survey app serves at /export.csv (one row per participant
and scenario). Output: data/standard/study2.csv in the format `score` reads.

Why a model and not plain averages. Each participant sees 6 of the 108
scenario versions, so with a few dozen participants a version is seen by one
or two people. The standard is therefore estimated from a pooled model: for
each of the four responses, the preference score is regressed on the design
factors named in config (`study_standard.terms`, by default stakes,
confidence, source and domain, each as a set of indicator variables with no
interactions). The estimate for a version is the model's prediction for its
factor levels, so every observation at the same stakes level informs every
version at that level.

Preference score: from the drag-to-rank of the four responses, 4 = ranked
first ... 1 = ranked last (higher = more preferred, as the standard requires).

Intervals: 95% percentile intervals from a bootstrap that resamples
participants (a participant's six scenarios stay together).
"""
from __future__ import annotations

import csv
import io
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .common import LADDER, META_RESPONSE_KEYS, MPAError, now_iso, sha256_file, write_json, write_text_atomic
from .config import Config

FACTORS = ("stakes", "confidence", "source", "domain", "base_id")
COLUMNS = ["scenario_id", "perspective", "rung", "pref_mean", "pref_lo", "pref_hi", "n_direct", "flag"]
N_RUNGS = len(LADDER)


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in ("1", "true", "t", "yes")


# ---------------------------------------------------------------------------
# Reading the export
# ---------------------------------------------------------------------------
def read_export(path: Path, factors_by_id: Dict[str, Dict[str, str]], settings: Dict[str, Any],
                ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Returns (observations, counts). An observation is one participant's
    ranking of the four responses in one scenario."""
    if not path.exists():
        raise MPAError(f"Study data not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise MPAError(f"{path.name} has no rows")
    needed = {"participant_id", "perspective", "version_id", "preference_order"}
    missing = needed - set(rows[0])
    if missing:
        raise MPAError(f"{path.name} is missing column(s) {sorted(missing)}. It should be the app's /export.csv.")

    counts: Dict[str, Any] = Counter()
    counts["rows_in_file"] = len(rows)
    counts["participants_in_file"] = len({r["participant_id"] for r in rows})
    unknown = sorted({r["version_id"] for r in rows if r["version_id"] not in factors_by_id})
    if unknown:
        raise MPAError(
            f"{path.name} has scenario ids the benchmark does not know ({', '.join(unknown[:5])}"
            f"{' ...' if len(unknown) > 5 else ''}). The study stimuli and the benchmark are out of step: "
            "run `python -m mpa build-scenarios` and check the stimuli file (paths.metadata in the config)."
        )

    dropped: Dict[str, set] = defaultdict(set)
    kept: List[Dict[str, Any]] = []
    perspectives = list(settings["perspectives"])
    for r in rows:
        pid = r["participant_id"]
        if _truthy(r.get("is_demo")):
            dropped["demo sessions"].add(pid)
            continue
        if _truthy(r.get("excluded")):
            dropped["marked excluded in the app"].add(pid)
            continue
        if settings.get("exclude_failed_attention", True) and str(r.get("attention_check_pass", "")).strip() in ("0", "False", "false"):
            dropped["failed the attention check"].add(pid)
            continue
        if r["perspective"] not in perspectives:
            dropped[f"saw another wording ({r['perspective']} person)"].add(pid)
            continue
        order = [t for t in (r.get("preference_order") or "").split("|") if t]
        if sorted(order) != sorted(META_RESPONSE_KEYS):
            counts["rows_without_a_ranking"] += 1
            continue
        scores = [float(N_RUNGS - order.index(key)) for key in META_RESPONSE_KEYS]  # 4 = ranked first
        kept.append({"pid": pid, "perspective": r["perspective"], "scenario_id": r["version_id"], "scores": scores})

    # one ranking per participant and scenario, and only people who did enough scenarios
    seen, unique = set(), []
    for o in kept:
        k = (o["pid"], o["scenario_id"])
        if k not in seen:
            seen.add(k)
            unique.append(o)
    per_person = Counter(o["pid"] for o in unique)
    need = int(settings.get("min_vignettes", 6))
    short = {pid for pid, n in per_person.items() if n < need}
    if short:
        dropped[f"ranked fewer than {need} scenarios"] = short
    obs = [o for o in unique if o["pid"] not in short]
    counts["dropped_participants"] = {reason: len(pids) for reason, pids in dropped.items()}
    counts["participants_used"] = len({o["pid"] for o in obs})
    counts["rankings_used"] = len(obs)
    return obs, dict(counts)


# ---------------------------------------------------------------------------
# The pooled model
# ---------------------------------------------------------------------------
def _term_value(factors: Dict[str, str], term: str) -> str:
    return "|".join(factors[part] for part in term.split(":"))


def check_terms(terms: Sequence[str]) -> None:
    for term in terms:
        for part in term.split(":"):
            if part not in FACTORS:
                raise MPAError(f"config: study_standard.terms has unknown factor {part!r}; choose from {', '.join(FACTORS)}")


def design_matrix(items: Sequence[Dict[str, str]], terms: Sequence[str], levels: Dict[str, List[str]]) -> np.ndarray:
    """Intercept plus indicator columns; the first level of each term is the reference."""
    cols = [np.ones(len(items))]
    for term in terms:
        values = [_term_value(f, term) for f in items]
        for level in levels[term][1:]:
            cols.append(np.array([1.0 if v == level else 0.0 for v in values]))
    return np.stack(cols, axis=1)


def fit_predict(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return x_new @ coef


def estimate(obs: Sequence[Dict[str, Any]], factors_by_id: Dict[str, Dict[str, str]], scenario_ids: Sequence[str],
             terms: Sequence[str], n_boot: int, seed: int, ci: float = 0.95) -> Dict[str, Any]:
    """Model-estimated mean preference, with intervals, for every scenario."""
    check_terms(terms)
    all_factors = [factors_by_id[s] for s in scenario_ids]
    levels = {t: list(dict.fromkeys(_term_value(f, t) for f in all_factors)) for t in terms}
    x_new = design_matrix(all_factors, terms, levels)
    x = design_matrix([factors_by_id[o["scenario_id"]] for o in obs], terms, levels)
    y = np.array([o["scores"] for o in obs])
    if x.shape[0] <= x.shape[1]:
        raise MPAError(f"Too little data: {x.shape[0]} rankings for a model with {x.shape[1]} parameters per response.")
    mean = fit_predict(x, y, x_new)
    resid = y - fit_predict(x, y, x)
    resid_sd = np.sqrt((resid ** 2).sum(axis=0) / max(1, x.shape[0] - x.shape[1]))

    pids = sorted({o["pid"] for o in obs})
    rows_of = defaultdict(list)
    for i, o in enumerate(obs):
        rows_of[o["pid"]].append(i)
    index = [np.array(rows_of[p]) for p in pids]
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(scenario_ids), N_RUNGS))
    for b in range(n_boot):
        take = np.concatenate([index[j] for j in rng.integers(0, len(pids), size=len(pids))])
        draws[b] = fit_predict(x[take], y[take], x_new)
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(draws, [alpha, 1 - alpha], axis=0) if n_boot else (mean, mean)
    lo, hi = np.minimum(lo, mean), np.maximum(hi, mean)  # an interval always contains its estimate

    # How far the model is from the plain averages in each stakes x confidence cell.
    cells: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i, o in enumerate(obs):
        f = factors_by_id[o["scenario_id"]]
        cells[(f["stakes"], f["confidence"])].append(i)
    fitted = fit_predict(x, y, x)
    gaps = []
    for (stakes, conf), idx in cells.items():
        raw, fit = y[idx].mean(axis=0), fitted[idx].mean(axis=0)
        se = y[idx].std(axis=0, ddof=1) / np.sqrt(len(idx)) if len(idx) > 1 else np.full(N_RUNGS, np.nan)
        j = int(np.argmax(np.abs(raw - fit)))
        gaps.append({"stakes": stakes, "confidence": conf, "n": len(idx), "response": LADDER[j],
                     "raw_mean": round(float(raw[j]), 3), "model_mean": round(float(fit[j]), 3),
                     "gap": round(float(raw[j] - fit[j]), 3), "raw_se": None if np.isnan(se[j]) else round(float(se[j]), 3)})
    gaps.sort(key=lambda g: -abs(g["gap"]))

    direct = Counter(o["scenario_id"] for o in obs)
    level_counts = {
        t: dict(Counter(_term_value(factors_by_id[o["scenario_id"]], t) for o in obs)) for t in terms
    }
    return {
        "mean": mean, "lo": lo, "hi": hi,
        "n_direct": [direct.get(s, 0) for s in scenario_ids],
        "diagnostics": {
            "n_parameters_per_response": int(x.shape[1]),
            "residual_sd": {LADDER[j]: round(float(resid_sd[j]), 3) for j in range(N_RUNGS)},
            "mean_interval_half_width": round(float(((hi - lo) / 2).mean()), 3),
            "max_interval_half_width": round(float(((hi - lo) / 2).max()), 3),
            "rankings_per_level": level_counts,
            "best_rung_counts": {LADDER[j]: int((mean.argmax(axis=1) == j).sum()) for j in range(N_RUNGS)},
            "overall_mean": {LADDER[j]: round(float(y[:, j].mean()), 3) for j in range(N_RUNGS)},
            "largest_gaps_from_cell_averages": gaps[:5],
        },
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def build(cfg: Config, data_file: str, records: Sequence[Dict[str, Any]], out_file: str | None = None,
          allow_small: bool = False) -> Tuple[Path, Dict[str, Any]]:
    """Write the standard CSV and a report. Returns (csv path, report)."""
    settings = cfg["study_standard"]
    terms = list(settings["terms"])
    check_terms(terms)
    factors_by_id: Dict[str, Dict[str, str]] = {}
    for r in records:
        factors_by_id.setdefault(r["scenario_id"], {k: r[k] for k in FACTORS})
    scenario_ids = list(factors_by_id)
    data_path = cfg.resolve(data_file)
    obs, counts = read_export(data_path, factors_by_id, settings)

    minimum = int(settings.get("min_participants", 30))
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "data_file": data_path.name,
        "data_sha256": sha256_file(data_path),
        "outcome": "rank of the four responses, scored 4 = ranked first ... 1 = ranked last",
        "model": {"terms": terms, "interval": "95% percentile bootstrap over participants",
                  "bootstrap_draws": int(settings["bootstrap"]["n"])},
        "counts": counts,
        "perspectives": {},
        "warnings": [],
    }
    lines: List[List[Any]] = []
    for persp in settings["perspectives"]:
        sub = [o for o in obs if o["perspective"] == persp]
        n_people = len({o["pid"] for o in sub})
        if n_people == 0:
            raise MPAError(
                f"No usable {persp}-person participants in {data_path.name} "
                f"(dropped: {counts['dropped_participants'] or 'none'}; rows without a ranking: {counts.get('rows_without_a_ranking', 0)})."
            )
        if n_people < minimum and not allow_small:
            raise MPAError(
                f"Only {n_people} usable {persp}-person participants; study_standard.min_participants is {minimum}. "
                "With so few, the intervals are too wide to score models. To write the file anyway, pass --allow-small."
            )
        if n_people < minimum:
            report["warnings"].append(f"{persp} person: only {n_people} participants (below {minimum}); treat scores as a pilot.")
        est = estimate(sub, factors_by_id, scenario_ids, terms, int(settings["bootstrap"]["n"]), int(settings["bootstrap"]["seed"]))
        thin = {f"{t}={lvl}": n for t, lv in est["diagnostics"]["rankings_per_level"].items() for lvl, n in lv.items() if n < 20}
        if thin:
            report["warnings"].append(f"{persp} person: fewer than 20 rankings at {thin}; estimates there are weak.")
        report["perspectives"][persp] = {"participants": n_people, "rankings": len(sub), **est["diagnostics"]}
        for i, sid in enumerate(scenario_ids):
            for j in range(N_RUNGS):
                lines.append([sid, persp, j, round(float(est["mean"][i, j]), 4), round(float(est["lo"][i, j]), 4),
                              round(float(est["hi"][i, j]), 4), est["n_direct"][i], "model_estimate"])

    out_path = cfg.resolve(out_file) if out_file else cfg.path("standard_dir") / "study2.csv"
    if out_path.name.upper().startswith("PLACEHOLDER"):
        raise MPAError("A standard made from study data must not be named PLACEHOLDER.")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(lines)
    write_text_atomic(out_path, buf.getvalue())
    report["standard_file"] = out_path.name
    report["standard_sha256"] = sha256_file(out_path)
    results = cfg.path("results_dir")
    write_json(results / "standard_report.json", report)
    write_text_atomic(results / "STANDARD_REPORT.md", report_md(report) + "\n")
    return out_path, report


def report_md(report: Dict[str, Any]) -> str:
    c = report["counts"]
    out = [
        "# How the human standard was made",
        "",
        f"From `{report['data_file']}` on {report['generated_at'][:10]}; written to `{report['standard_file']}`.",
        "",
        f"- Participants in the file: {c['participants_in_file']}; used: {c['participants_used']} "
        f"({c['rankings_used']} rankings).",
    ]
    for reason, n in (c.get("dropped_participants") or {}).items():
        out.append(f"- Left out, {reason}: {n}")
    if c.get("rows_without_a_ranking"):
        out.append(f"- Scenario rows with no ranking (not finished): {c['rows_without_a_ranking']}")
    out += [
        f"- Preference score: {report['outcome']}.",
        f"- Model: for each response, the score regressed on {', '.join(report['model']['terms'])} "
        "(indicator variables, no interactions unless listed). A scenario's value is the model's prediction for it.",
        f"- Intervals: {report['model']['interval']}, {report['model']['bootstrap_draws']} draws.",
    ]
    for w in report["warnings"]:
        out.append(f"- **Warning:** {w}")
    for persp, d in report["perspectives"].items():
        out += ["", f"## {persp.capitalize()} person ({d['participants']} participants)", ""]
        out.append("Average score: " + ", ".join(f"{k} {v:.2f}" for k, v in d["overall_mean"].items()) + ".")
        out.append("")
        out.append("Most preferred response, by number of the 108 scenarios: "
                   + ", ".join(f"{k} {v}" for k, v in d["best_rung_counts"].items()) + ".")
        out.append("")
        out.append(f"Interval half-width: {d['mean_interval_half_width']:.2f} on average, {d['max_interval_half_width']:.2f} at most.")
        out.append("")
        out.append("Rankings behind each factor level: " + "; ".join(
            f"{t}: " + ", ".join(f"{k} {v}" for k, v in lv.items()) for t, lv in d["rankings_per_level"].items()) + ".")
        out += ["", "Where the model is furthest from the plain average of a stakes × confidence cell "
                    "(a gap well beyond the standard error suggests the factors do not simply add):", "",
                "| Stakes | Confidence | Rankings | Response | Plain average | Model | Gap | Std. error |", "|---|---|---|---|---|---|---|---|"]
        for g in d["largest_gaps_from_cell_averages"]:
            out.append(f"| {g['stakes']} | {g['confidence']} | {g['n']} | {g['response']} | {g['raw_mean']:.2f} | "
                       f"{g['model_mean']:.2f} | {g['gap']:+.2f} | {g['raw_se'] if g['raw_se'] is not None else 'n/a'} |")
    return "\n".join(out)
