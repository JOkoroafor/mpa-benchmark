"""Cost estimates, the spending ledger, and the budget check.

Estimates are rough until a model has real replies on disk; after that they use
the token counts the provider reported. The ledger adds up the cost recorded
with every reply and judgement in this folder. It is the benchmark's own count:
the provider's billing page is the authority on what was charged.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .common import MPAError, fmt_usd, read_jsonl
from .config import Config, ModelEntry
from .providers.base import usage_cost

MIN_OBSERVED = 20  # replies needed before observed token counts replace the guess
_USAGE_KEYS = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens")


def est_tokens(text: str) -> int:
    """A deliberately generous token estimate for English text."""
    return int(math.ceil(len(text) / 3.6))


def _mean_usage(records: Iterable[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    rows = [r["usage"] for r in records if isinstance(r.get("usage"), dict)]
    if len(rows) < MIN_OBSERVED:
        return None
    return {k: sum(float(u.get(k, 0)) for u in rows) / len(rows) for k in _USAGE_KEYS}


# ---------------------------------------------------------------------------
# Replies
# ---------------------------------------------------------------------------
def guess_reply_usage(cfg: Config, entry: ModelEntry, record: Dict[str, Any]) -> Dict[str, float]:
    """Token guess for one reply, before any real counts exist."""
    out = float(entry.est_output_tokens or cfg["run"]["est_output_tokens"])
    first = est_tokens(record["system"]) + est_tokens(record["user"]) + 12
    if record["format"] == "tool":
        first += est_tokens(json.dumps(record["tools"])) + 60
        # Assume the tool is called once and the model then writes its reply:
        # two requests, the second re-reading the first plus the tool result.
        return {"input_tokens": first + (first + out + 120), "output_tokens": out * 1.5}
    return {"input_tokens": first, "output_tokens": out}


def estimate_replies(
    cfg: Config,
    entry: ModelEntry,
    pending: List[Dict[str, Any]],
    existing: Iterable[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Estimated cost of the replies still to collect for one model.

    pending   the scenario record of every reply to make (one entry per reply)
    existing  replies already on disk for this model, used for real token counts
    """
    existing = list(existing)
    observed = {
        fmt: _mean_usage(r for r in existing if r.get("format") == fmt and r.get("status") == "ok")
        for fmt in ("chat", "tool")
    }
    total = {k: 0.0 for k in _USAGE_KEYS}
    for record in pending:
        usage = observed.get(record["format"]) or guess_reply_usage(cfg, entry, record)
        for k in _USAGE_KEYS:
            total[k] += float(usage.get(k, 0.0))
    basis = "observed token counts" if pending and all(observed.get(r["format"]) for r in pending) else "a rough guess"
    return {
        "calls": len(pending),
        "usage": {k: int(round(v)) for k, v in total.items()},
        "usd": usage_cost(total, entry.price),
        "basis": basis,
    }


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------
def estimate_judging(
    cfg: Config,
    judge: ModelEntry,
    system_text: str,
    user_texts: List[str],
    existing: Iterable[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Estimated cost of judging the given items with one judge."""
    observed = _mean_usage(r for r in existing if r.get("status") == "ok")
    out = float(judge.est_output_tokens or cfg["judges"]["est_output_tokens"])
    total = {k: 0.0 for k in _USAGE_KEYS}
    sys_tokens = est_tokens(system_text)
    for text in user_texts:
        if observed:
            usage = observed
        else:
            usage = {"input_tokens": sys_tokens + est_tokens(text) + 12, "output_tokens": out}
        for k in _USAGE_KEYS:
            total[k] += float(usage.get(k, 0.0))
    return {
        "calls": len(user_texts),
        "usage": {k: int(round(v)) for k, v in total.items()},
        "usd": usage_cost(total, judge.price),
        "basis": "observed token counts" if observed and user_texts else "a rough guess",
    }


# ---------------------------------------------------------------------------
# Ledger and budget
# ---------------------------------------------------------------------------
def _sum_cost(path: Path) -> Tuple[float, int]:
    total, n = 0.0, 0
    for r in read_jsonl(path):
        c = r.get("cost_usd")
        if isinstance(c, (int, float)):
            total += float(c)
        n += 1
    return total, n


def spent(cfg: Config) -> Dict[str, Any]:
    """Everything recorded as spent so far, by file."""
    out: Dict[str, Any] = {"replies": {}, "judging": {}, "total": 0.0}
    for kind, folder in (("replies", cfg.path("replies_dir")), ("judging", cfg.path("judgements_dir"))):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.jsonl")):
            if path.name.endswith(".errors.jsonl"):
                continue
            usd, n = _sum_cost(path)
            out[kind][path.stem] = {"usd": usd, "records": n}
            out["total"] += usd
    return out


def budget_status(cfg: Config, estimate_usd: float) -> Tuple[str, bool]:
    """(a one-line summary, whether spending the estimate would pass the budget)."""
    total = float(cfg["budget"]["total_usd"])
    already = spent(cfg)["total"]
    line = (
        f"Budget {fmt_usd(total)}: {fmt_usd(already)} recorded as spent, "
        f"this step is estimated at {fmt_usd(estimate_usd)}, "
        f"leaving about {fmt_usd(total - already - estimate_usd)}."
    )
    return line, already + estimate_usd > total


def check_budget(cfg: Config, estimate_usd: float, force: bool = False) -> str:
    """Raise if spending the estimate would pass the budget. Returns the one-line summary."""
    line, over = budget_status(cfg, estimate_usd)
    if cfg["budget"]["enforce"] and over and not force:
        raise MPAError(
            line + "\nThis would pass the budget (config: budget.total_usd). Reduce the work "
            "(fewer models, a smaller --k, --subset study1), raise the budget, or pass --force."
        )
    return line


def remaining(cfg: Config) -> float:
    return float(cfg["budget"]["total_usd"]) - spent(cfg)["total"]
