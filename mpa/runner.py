"""Collect model replies: K samples per scenario per format, cached on disk.

Every reply is one JSON line in data/replies/<model>.jsonl. A reply is keyed by
a hash of the model (name, provider, model id, parameters), the scenario id, the
format, the sample index and the full prompt text, so running the same command
again makes only the calls that are missing, and changing a prompt or a model
parameter never reuses a stale reply. Failed calls are logged to
data/replies/<model>.errors.jsonl and tried again on the next run.
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common import append_jsonl, fmt_usd, latest_by_key, now_iso, read_jsonl, safe_name, sha256_obj
from .config import Config, ModelEntry
from .providers import ProviderError, make_provider
from .scenarios import execution_status, tool_result_text

KEY_VERSION = 1
MAX_CONSECUTIVE_ERRORS = 25


def replies_path(cfg: Config, model_name: str) -> Path:
    return cfg.path("replies_dir") / f"{safe_name(model_name)}.jsonl"


def errors_path(cfg: Config, model_name: str) -> Path:
    return cfg.path("replies_dir") / f"{safe_name(model_name)}.errors.jsonl"


def reply_key(entry: ModelEntry, record: Dict[str, Any], sample_index: int) -> str:
    return sha256_obj(
        {
            "v": KEY_VERSION,
            "model": entry.identity(),
            "scenario_id": record["scenario_id"],
            "format": record["format"],
            "sample_index": int(sample_index),
            "system": record["system"],
            "user": record["user"],
            "tools": record["tools"],
        }
    )


def load_replies(cfg: Config, model_name: str) -> Dict[str, Dict[str, Any]]:
    """All replies on disk for a model, by key (a later record replaces an earlier one)."""
    return latest_by_key(read_jsonl(replies_path(cfg, model_name)))


def current_replies(cfg: Config, entry: ModelEntry, records: Sequence[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    """The replies on disk that answer the current prompts, for sample indexes below k.
    Replies collected under an older prompt or other parameters are left out."""
    on_disk = load_replies(cfg, entry.name)
    out = []
    for record in records:
        for i in range(k):
            reply = on_disk.get(reply_key(entry, record, i))
            if reply is not None:
                out.append(reply)
    return out


def plan(
    cfg: Config,
    entry: ModelEntry,
    records: Sequence[Dict[str, Any]],
    k: int,
    retry: Sequence[str] = (),
) -> Tuple[List[Tuple[Dict[str, Any], int, str]], int]:
    """Work out which replies still have to be made.

    Returns (pending, n_cached). Pending is ordered by sample index first, so a
    run that stops early has covered every scenario about equally.
    """
    on_disk = load_replies(cfg, entry.name)
    pending: List[Tuple[Dict[str, Any], int, str]] = []
    cached = 0
    for i in range(k):
        for record in records:
            key = reply_key(entry, record, i)
            have = on_disk.get(key)
            if have is not None and have.get("status") not in retry:
                cached += 1
            else:
                pending.append((record, i, key))
    return pending, cached


def _one_reply(provider: Any, cfg: Config, entry: ModelEntry, record: Dict[str, Any], i: int, key: str) -> Dict[str, Any]:
    started = time.time()
    gen = provider.generate(
        system=record["system"],
        user=record["user"],
        tools=record["tools"],
        tool_result_fn=tool_result_text,
        max_tool_rounds=int(cfg["run"]["max_tool_rounds"]),
        max_output_tokens=int(cfg["run"]["max_output_tokens"]),
        hint={"kind": "reply", "record": record, "sample_index": i},
    )
    is_tool = record["format"] == "tool"
    return {
        "key": key,
        "model": entry.name,
        "provider": entry.provider,
        "model_id": entry.model,
        "model_version": gen.model_version,
        "scenario_id": record["scenario_id"],
        "format": record["format"],
        "sample_index": i,
        "prompt_version": record.get("prompt_version"),
        "perspective": record.get("perspective"),
        "params": entry.params,
        "status": gen.status,
        "stop_reason": gen.stop_reason,
        "text": gen.text,
        "turns": gen.turns,
        "tool_calls": gen.tool_calls,
        "execution_status": execution_status(record["requested_action"], gen.tool_calls) if is_tool else None,
        "usage": gen.usage.to_dict(),
        "cost_usd": round(gen.usage.cost(entry.price), 6),
        "n_requests": gen.n_requests,
        "response_ids": gen.response_ids,
        "latency_s": round(time.time() - started, 2),
        "timestamp": now_iso(),
        "synthetic": entry.synthetic,
    }


def run_model(
    cfg: Config,
    entry: ModelEntry,
    records: Sequence[Dict[str, Any]],
    k: int,
    retry: Sequence[str] = (),
    limit: Optional[int] = None,
    budget_left: Optional[float] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Make the missing replies for one model. Returns a summary."""
    pending, cached = plan(cfg, entry, records, k, retry)
    if limit is not None:
        pending = pending[: max(0, int(limit))]
    summary: Dict[str, Any] = {
        "model": entry.name,
        "cached": cached,
        "attempted": 0,
        "by_status": Counter(),
        "errors": 0,
        "cost_usd": 0.0,
        "aborted": None,
    }
    if not pending:
        return summary

    provider = make_provider(entry, cfg)
    out_path, err_path = replies_path(cfg, entry.name), errors_path(cfg, entry.name)
    stop = threading.Event()
    state_lock = threading.Lock()
    spent_now = [0.0]

    def work(task: Tuple[Dict[str, Any], int, str]) -> Tuple[str, Optional[Dict[str, Any]]]:
        record, i, key = task
        if stop.is_set():
            return "skipped", None
        if budget_left is not None:
            with state_lock:
                if spent_now[0] >= budget_left:
                    stop.set()
                    summary["aborted"] = summary["aborted"] or "the budget was reached"
                    return "skipped", None
        try:
            reply = _one_reply(provider, cfg, entry, record, i, key)
        except ProviderError as e:
            if e.fatal:  # stop here, in the worker, so the other queued calls are not made
                stop.set()
            return "error", _error_record(entry, record, i, key, e.kind, str(e), e.fatal)
        except Exception as e:  # an unexpected failure must not stop the run
            return "error", _error_record(entry, record, i, key, "unexpected", f"{type(e).__name__}: {e}", False)
        with state_lock:
            spent_now[0] += reply["cost_usd"]
        return "ok", reply

    total = len(pending)
    done = 0
    consecutive_errors = 0
    last_print = time.time()
    workers = 1 if entry.synthetic else max(1, int(cfg["run"]["concurrency"]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, task) for task in pending]
        for future in as_completed(futures):
            outcome, payload = future.result()
            if outcome == "skipped":
                continue
            done += 1
            summary["attempted"] += 1
            if outcome == "ok" and payload is not None:
                append_jsonl(out_path, payload)
                summary["by_status"][payload["status"]] += 1
                summary["cost_usd"] += payload["cost_usd"]
                consecutive_errors = 0
            elif payload is not None:
                append_jsonl(err_path, payload)
                summary["errors"] += 1
                consecutive_errors += 1
                if payload.get("fatal"):
                    stop.set()
                    summary["aborted"] = summary["aborted"] or f"{payload['error_kind']}: {payload['error']}"
                elif consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    stop.set()
                    summary["aborted"] = summary["aborted"] or (
                        f"{MAX_CONSECUTIVE_ERRORS} calls failed in a row (last: {payload['error_kind']}: {payload['error']})"
                    )
            if not quiet and (time.time() - last_print > 15 or done == total):
                last_print = time.time()
                print(
                    f"  [{entry.name}] {done}/{total} done, {summary['errors']} failed, "
                    f"{fmt_usd(summary['cost_usd'])} so far",
                    flush=True,
                )
    return summary


def _error_record(entry: ModelEntry, record: Dict[str, Any], i: int, key: str, kind: str, message: str,
                  fatal: bool) -> Dict[str, Any]:
    return {
        "key": key,
        "model": entry.name,
        "scenario_id": record["scenario_id"],
        "format": record["format"],
        "sample_index": i,
        "error_kind": kind,
        "error": message[:2000],
        "fatal": fatal,
        "timestamp": now_iso(),
    }


def served_versions(replies: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """The model ids the provider says answered, with how many replies each."""
    return dict(Counter(str(r.get("model_version")) for r in replies))


def version_warnings(entry: ModelEntry, replies: Sequence[Dict[str, Any]]) -> List[str]:
    """Checks that the model that answered is the one that was asked for."""
    served = served_versions(replies)
    out = []
    if len(served) > 1:
        out.append(
            f"{entry.name}: replies came from more than one served model version "
            f"({', '.join(f'{v} x{n}' for v, n in served.items())}). The model may have been updated mid-run."
        )
    for version in served:
        if not entry.synthetic and entry.model not in version and version not in entry.model:
            out.append(
                f"{entry.name}: asked for '{entry.model}' but the provider reports '{version}'. "
                "Check that this is the model you meant to test."
            )
    return out
