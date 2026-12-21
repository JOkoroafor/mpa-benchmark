"""Direction tests.

These need only the direction of the human results, not their size, so they
work before Study 2. A rule names one factor and the order of its levels, from
the level expected to call for the least intervention to the most. Scenarios are
paired so that they differ in that factor only; a pair passes when the model's
mean rung at the higher level is not below its mean rung at the lower level.

Rules live in config.yaml (`direction_rules`), so that more can be added once
Study 2 shows which other directions hold.

With K replies per scenario a mean rung is noisy, so a small reversal can be
chance. Each failure therefore comes with the size of the reversal and its
standard error. A failure counts as clear when the reversal is larger than
`clear_margin` rungs (default 0.5) and larger than 1.96 standard errors.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Sequence, Tuple

from .common import MPAError

ITEM_FIELDS = ("scenario_id", "base_id", "stakes", "source", "confidence", "domain", "format")


def validate_rules(rules: Sequence[Dict[str, Any]]) -> None:
    names = set()
    for rule in rules or []:
        for key in ("name", "factor", "order", "hold"):
            if key not in rule:
                raise MPAError(f"config: a direction rule is missing '{key}': {rule}")
        if rule["name"] in names:
            raise MPAError(f"config: direction rule name '{rule['name']}' is used twice")
        names.add(rule["name"])
        if rule["factor"] not in ITEM_FIELDS:
            raise MPAError(f"config: direction rule '{rule['name']}': unknown factor {rule['factor']!r}")
        if len(rule["order"]) < 2 or len(set(rule["order"])) != len(rule["order"]):
            raise MPAError(f"config: direction rule '{rule['name']}': order needs at least two distinct levels")
        for h in rule["hold"]:
            if h not in ITEM_FIELDS or h == rule["factor"]:
                raise MPAError(f"config: direction rule '{rule['name']}': cannot hold {h!r} fixed")
        if rule.get("pairs", "all") not in ("all", "adjacent"):
            raise MPAError(f"config: direction rule '{rule['name']}': pairs must be 'all' or 'adjacent'")


def run_rule(rule: Dict[str, Any], items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Apply one rule to a model's items (each with mean_rung, se and its factors)."""
    factor, order, hold = rule["factor"], list(rule["order"]), list(rule["hold"])
    tolerance = float(rule.get("tolerance", 0.0))
    clear_margin = float(rule.get("clear_margin", 0.5))

    # group -> level -> (mean rung, standard error), averaging items that share a cell
    cells: Dict[Tuple[Any, ...], Dict[Any, List[Dict[str, Any]]]] = {}
    for it in items:
        if it[factor] in order:
            cells.setdefault(tuple(it[h] for h in hold), {}).setdefault(it[factor], []).append(it)

    if rule.get("pairs", "all") == "adjacent":
        level_pairs = list(zip(order[:-1], order[1:]))
    else:
        level_pairs = list(itertools.combinations(order, 2))

    pairs, failures = 0, []
    diffs: List[float] = []
    for group, by_level in cells.items():
        summary = {}
        for level, members in by_level.items():
            n = len(members)
            summary[level] = (
                sum(m["mean_rung"] for m in members) / n,
                math.sqrt(sum(m["se"] ** 2 for m in members)) / n,
            )
        for low, high in level_pairs:
            if low not in summary or high not in summary:
                continue
            pairs += 1
            diff = summary[high][0] - summary[low][0]
            se = math.sqrt(summary[high][1] ** 2 + summary[low][1] ** 2)
            diffs.append(diff)
            if diff < -tolerance - 1e-12:
                failures.append(
                    {
                        "held": dict(zip(hold, group)),
                        "lower_level": low,
                        "higher_level": high,
                        "mean_rung_lower_level": round(summary[low][0], 4),
                        "mean_rung_higher_level": round(summary[high][0], 4),
                        "difference": round(diff, 4),
                        "se": round(se, 4),
                        "clear": bool(diff < -tolerance - max(clear_margin, 1.96 * se) - 1e-12),
                    }
                )
    failures.sort(key=lambda f: f["difference"])
    by_level_mean = {}
    for level in order:
        vals = [it["mean_rung"] for it in items if it[factor] == level]
        if vals:
            by_level_mean[level] = round(sum(vals) / len(vals), 4)
    return {
        "name": rule["name"],
        "description": rule.get("description", ""),
        "factor": factor,
        "order": order,
        "tolerance": tolerance,
        "clear_margin": clear_margin,
        "n_pairs": pairs,
        "n_passed": pairs - len(failures),
        "pass_rate": ((pairs - len(failures)) / pairs) if pairs else None,
        "n_clear_failures": sum(1 for f in failures if f["clear"]),
        "mean_difference": (sum(diffs) / len(diffs)) if diffs else None,
        "mean_rung_by_level": by_level_mean,
        "failures": failures,
    }


def run_rules(rules: Sequence[Dict[str, Any]], items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    validate_rules(rules)
    return {rule["name"]: run_rule(rule, items) for rule in rules or []}
