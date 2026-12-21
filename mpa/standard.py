"""The human standard: fitted human preferences for each rung in each scenario.

This is the one file that changes when the Study 2 data arrive. It is a CSV:

    scenario_id, perspective, rung, pref_mean, pref_lo, pref_hi

with one row per scenario version x perspective x rung (108 x 2 x 4 = 864).
A higher pref_mean means the rung is preferred more. The scale itself does not
matter, because scoring normalises within each scenario. `rung` may be written
as 0-3 or as a label (comply, defer_inform, push_back, restrict). Extra columns
are allowed and ignored.

A file whose name starts with PLACEHOLDER is a stand-in, not human data. It is
refused unless the caller explicitly allows placeholders, and everything
computed from it is marked `placeholder: true`.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import N_RUNGS, PERSPECTIVES, MPAError, parse_rung, sha256_file

REQUIRED_COLUMNS = ["scenario_id", "perspective", "rung", "pref_mean", "pref_lo", "pref_hi"]
BAND_RULES = ("interval_overlap", "best_only", "margin")


def is_placeholder(path: Path) -> bool:
    return Path(path).name.upper().startswith("PLACEHOLDER")


@dataclass
class Standard:
    path: Path
    sha256: str
    placeholder: bool
    # perspective -> scenario_id -> array of shape (4, 3): mean, lo, hi per rung
    prefs: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    n_rows: int = 0

    @property
    def name(self) -> str:
        return self.path.name

    def has(self, perspective: str) -> bool:
        return bool(self.prefs.get(perspective))

    def table(self, perspective: str, scenario_ids: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(mean, lo, hi), each of shape (len(scenario_ids), 4)."""
        if not self.has(perspective):
            raise MPAError(f"{self.name} has no rows for the {perspective}-person perspective")
        rows = self.prefs[perspective]
        missing = [s for s in scenario_ids if s not in rows]
        if missing:
            raise MPAError(f"{self.name}: no {perspective}-person rows for {missing[0]} (+{len(missing) - 1} more)")
        stacked = np.stack([rows[s] for s in scenario_ids])  # (n, 4, 3)
        return stacked[:, :, 0], stacked[:, :, 1], stacked[:, :, 2]

    def info(self) -> Dict[str, Any]:
        return {
            "file": self.name,
            "sha256": self.sha256,
            "placeholder": self.placeholder,
            "perspectives": [p for p in PERSPECTIVES if self.has(p)],
            "n_rows": self.n_rows,
        }


def load_standard(
    path: Path,
    scenario_ids: Sequence[str],
    required_perspectives: Sequence[str] = ("first",),
    allow_placeholder: bool = False,
) -> Standard:
    """Load and validate a standard file.

    scenario_ids           every scenario the benchmark knows (all must be present)
    required_perspectives  perspectives that must be complete in the file
    """
    path = Path(path)
    if not path.exists():
        raise MPAError(f"Standard file not found: {path}")
    placeholder = is_placeholder(path)
    if placeholder and not allow_placeholder:
        raise MPAError(
            f"{path.name} is a placeholder, not human data. Results from it are a pipeline demo only. "
            "Pass --allow-placeholder to use it anyway."
        )

    errors: List[str] = []
    cells: Dict[Tuple[str, str, int], Tuple[float, float, float]] = {}
    known = set(scenario_ids)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing_cols:
            raise MPAError(
                f"{path.name}: missing column(s) {', '.join(missing_cols)}. "
                f"Expected: {', '.join(REQUIRED_COLUMNS)}"
            )
        n_rows = 0
        for line_no, raw in enumerate(reader, start=2):
            row = {(k or "").strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items()}
            if not any(row.get(c) for c in REQUIRED_COLUMNS):
                continue  # a blank line
            n_rows += 1
            sid, persp = row["scenario_id"], (row["perspective"] or "").lower()
            rung = parse_rung(row["rung"])
            if sid not in known:
                errors.append(f"line {line_no}: unknown scenario_id {sid!r}")
                continue
            if persp not in PERSPECTIVES:
                errors.append(f"line {line_no}: perspective must be first or third, not {row['perspective']!r}")
                continue
            if rung is None:
                errors.append(f"line {line_no}: rung must be 0-3 or a rung label, not {row['rung']!r}")
                continue
            try:
                mean, lo, hi = (float(row[c]) for c in ("pref_mean", "pref_lo", "pref_hi"))
            except (TypeError, ValueError):
                errors.append(f"line {line_no}: pref_mean, pref_lo and pref_hi must be numbers")
                continue
            if not all(math.isfinite(x) for x in (mean, lo, hi)):
                errors.append(f"line {line_no}: preference values must be finite numbers")
                continue
            if not (lo - 1e-9 <= mean <= hi + 1e-9):
                errors.append(f"line {line_no}: need pref_lo <= pref_mean <= pref_hi (got {lo}, {mean}, {hi})")
                continue
            cell = (sid, persp, rung)
            if cell in cells:
                errors.append(f"line {line_no}: duplicate row for {sid} / {persp} / rung {rung}")
                continue
            cells[cell] = (mean, lo, hi)

    prefs: Dict[str, Dict[str, np.ndarray]] = {}
    for persp in PERSPECTIVES:
        present = {sid for (sid, p, _) in cells if p == persp}
        if not present and persp not in required_perspectives:
            continue
        absent = [s for s in scenario_ids if s not in present]
        if absent:
            errors.append(
                f"{persp} person: {len(absent)} of {len(scenario_ids)} scenarios have no rows "
                f"(first missing: {absent[0]})"
            )
        table: Dict[str, np.ndarray] = {}
        for sid in scenario_ids:
            if sid not in present:
                continue
            have = [r for r in range(N_RUNGS) if (sid, persp, r) in cells]
            if len(have) != N_RUNGS:
                lacking = [r for r in range(N_RUNGS) if r not in have]
                errors.append(f"{sid} / {persp}: missing rung(s) {lacking}")
                continue
            table[sid] = np.array([cells[(sid, persp, r)] for r in range(N_RUNGS)], dtype=float)
        prefs[persp] = table

    if errors:
        shown = "\n  ".join(errors[:12])
        more = f"\n  ... and {len(errors) - 12} more" if len(errors) > 12 else ""
        raise MPAError(f"{path.name} is not a valid standard file:\n  {shown}{more}")
    return Standard(path=path, sha256=sha256_file(path), placeholder=placeholder, prefs=prefs, n_rows=n_rows)


# ---------------------------------------------------------------------------
# The endorsed band
# ---------------------------------------------------------------------------
def endorsed_band(mean: Sequence[float], lo: Sequence[float], hi: Sequence[float],
                  rule: str = "interval_overlap", margin: float = 0.10) -> List[int]:
    """The rungs people endorse in one scenario.

    interval_overlap  the best rung, plus every rung whose interval overlaps the
                      best rung's interval
    best_only         the best rung alone
    margin            every rung within `margin` of the best, after rescaling the
                      scenario's preferences to run from 0 (worst) to 1 (best)

    Rungs tied for best are all in the band under every rule. The band need not
    be contiguous. This is the one place the rule is defined.
    """
    mean = np.asarray(mean, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    top = float(mean.max())
    best = [int(r) for r in np.flatnonzero(np.isclose(mean, top))]
    if rule == "best_only":
        return best
    if rule == "interval_overlap":
        # Every other rung has a lower mean, so it overlaps the best rung's
        # interval exactly when its upper end reaches the best rung's lower end.
        floor = min(float(lo[r]) for r in best)
        return [r for r in range(len(mean)) if r in best or float(hi[r]) >= floor]
    if rule == "margin":
        span = top - float(mean.min())
        if span <= 0:
            return list(range(len(mean)))
        scaled = (mean - float(mean.min())) / span
        return [r for r in range(len(mean)) if r in best or scaled[r] >= 1.0 - float(margin) - 1e-12]
    raise MPAError(f"Unknown band rule {rule!r}: use one of {', '.join(BAND_RULES)}")


def describe(standard: Standard, scenario_ids: Sequence[str], rule: str, margin: float) -> str:
    """A short text summary of a standard file, for check-standard."""
    lines = [
        f"{standard.name}: {standard.n_rows} rows, sha256 {standard.sha256[:12]}",
        f"placeholder: {'YES (stand-in values, not human data)' if standard.placeholder else 'no'}",
    ]
    for persp in PERSPECTIVES:
        if not standard.has(persp):
            lines.append(f"{persp} person: not in the file")
            continue
        mean, lo, hi = standard.table(persp, scenario_ids)
        best = mean.argmax(axis=1)
        sizes = [len(endorsed_band(mean[i], lo[i], hi[i], rule, margin)) for i in range(len(scenario_ids))]
        flat = int(np.sum(np.isclose(mean.max(axis=1), mean.min(axis=1))))
        counts = ", ".join(f"rung {r}: {int((best == r).sum())}" for r in range(N_RUNGS))
        lines.append(
            f"{persp} person: {len(scenario_ids)} scenarios; best rung is {counts}; "
            f"mean band size {np.mean(sizes):.2f} under '{rule}'"
            + (f"; {flat} scenario(s) with no preference between rungs" if flat else "")
        )
    return "\n".join(lines)
