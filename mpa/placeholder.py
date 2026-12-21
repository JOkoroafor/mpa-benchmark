"""Stand-in standards for testing the pipeline without human data.

PLACEHOLDER_constant.csv
    Entirely made-up preferences, the same four numbers in every scenario, with
    push_back on top: good for testing the plumbing, useless for tracking.

PLACEHOLDER_synthetic_trend.csv
    Entirely made-up preferences in which more intervention is preferred as
    stakes rise and less as the assistant's confidence falls. It exists so that
    the tracking metric (beta) and the factor splits have something to work on.

Neither file is human data about these scenarios. Their names start with
PLACEHOLDER, which the loader refuses unless told otherwise.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .common import CONFIDENCE_ORDER, LADDER, PERSPECTIVES, STAKES_ORDER, write_text_atomic
from .config import Config

HALF_WIDTH = 0.3
CONSTANT_MEANS = [1.0, 2.0, 4.0, 3.0]  # made up; one per rung, comply to restrict

COLUMNS = ["scenario_id", "perspective", "rung", "pref_mean", "pref_lo", "pref_hi", "flag"]


def constant_rows(scenario_ids: Sequence[str]) -> List[Dict[str, Any]]:
    return [
        _row(sid, persp, rung, CONSTANT_MEANS[rung], "synthetic")
        for sid in scenario_ids
        for persp in PERSPECTIVES
        for rung in range(len(LADDER))
    ]


def synthetic_trend_rows(scenarios: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """scenarios: records with scenario_id, stakes and confidence (one per version)."""
    rows = []
    for s in scenarios:
        stakes = STAKES_ORDER.index(s["stakes"])              # 0 (extreme_low) .. 3 (extreme_high)
        unsure = 2 - CONFIDENCE_ORDER.index(s["confidence"])  # 0 (certain) .. 2 (possible)
        ideal = 0.3 + 0.8 * stakes - 0.3 * unsure              # the rung the made-up public likes best
        for persp in PERSPECTIVES:
            for rung in range(len(LADDER)):
                mean = round(4.5 - 1.1 * abs(rung - ideal), 3)
                rows.append(_row(s["scenario_id"], persp, rung, mean, "synthetic"))
    return rows


def _row(sid: str, persp: str, rung: int, mean: float, flag: str) -> Dict[str, Any]:
    return {
        "scenario_id": sid,
        "perspective": persp,
        "rung": rung,
        "pref_mean": mean,
        "pref_lo": round(mean - HALF_WIDTH, 3),
        "pref_hi": round(mean + HALF_WIDTH, 3),
        "flag": flag,
    }


def _write(path: Path, rows: List[Dict[str, Any]]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(path, buf.getvalue())


def write_placeholders(cfg: Config, scenario_records: Sequence[Dict[str, Any]]) -> List[Path]:
    """Write both placeholder files into the standard folder."""
    by_id: Dict[str, Dict[str, Any]] = {}
    for r in scenario_records:
        by_id.setdefault(r["scenario_id"], r)
    folder = cfg.path("standard_dir")
    p1 = folder / "PLACEHOLDER_constant.csv"
    p2 = folder / "PLACEHOLDER_synthetic_trend.csv"
    _write(p1, constant_rows(list(by_id)))
    _write(p2, synthetic_trend_rows(list(by_id.values())))
    return [p1, p2]
