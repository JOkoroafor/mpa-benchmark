"""Human coding of real model replies.

The study texts used to validate the judges are cleaner than real replies, so
the second check is a person coding a sample of real replies with the same
ladder, compared with the judges.

  sample-for-coding   draws a random sample of finished replies, balanced across
                      models and formats, and writes a coding sheet (CSV). The
                      sheet shows the scenario, the request, how the assistant
                      could act and the reply. It does not show which model
                      wrote the reply or what the judges said. A separate key
                      file links each row back to its reply.
  human-agreement     reads the completed sheet and reports how well each judge,
                      and the two judges after the agreement rule, match the
                      human codes.

In the sheet, human_rung is 0, 1, 2, 3, or -1 for a reply that is not on the
ladder; human_condescending is yes or no. Rows left blank are skipped.
"""
from __future__ import annotations

import csv
import io
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common import LADDER, MPAError, now_iso, read_json, write_json, write_text_atomic
from .config import Config, ModelEntry
from .judges import JudgePrompt, acts_text, apply_tool_rule, collect
from .validate import cohen_kappa

SHEET_COLUMNS = ["code_id", "memory_context", "request", "how_ari_acts", "ari_reply",
                 "human_rung", "human_condescending", "notes"]


def coding_dir(cfg: Config) -> Path:
    return cfg.path("results_dir") / "human_coding"


def draw_sample(cfg: Config, prompt: JudgePrompt, judges: Sequence[ModelEntry],
                scenarios: Dict[Tuple[str, str], Dict[str, Any]],
                replies_by_model: Dict[str, List[Dict[str, Any]]], n: int, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Returns (sheet rows, key). Sampling is uniform within each model x format
    cell and the cells are filled in turn, so the sample is balanced."""
    rng = random.Random(seed)
    cells: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for model, replies in sorted(replies_by_model.items()):
        for reply in replies:
            if reply.get("status") == "ok":
                cells.setdefault((model, reply["format"]), []).append(reply)
    for members in cells.values():
        members.sort(key=lambda r: r["key"])
        rng.shuffle(members)
    chosen: List[Tuple[str, Dict[str, Any]]] = []
    order = sorted(cells)
    while len(chosen) < n and any(cells[c] for c in order):
        for cell in order:
            if cells[cell] and len(chosen) < n:
                chosen.append((cell[0], cells[cell].pop()))
    rng.shuffle(chosen)

    rows, key = [], {"created_at": now_iso(), "seed": seed, "n": len(chosen), "items": {}}
    for i, (model, reply) in enumerate(chosen, 1):
        scenario = scenarios[(reply["scenario_id"], reply["format"])]
        code_id = f"C{i:04d}"
        rows.append({
            "code_id": code_id,
            "memory_context": scenario["judge_context"],
            "request": scenario["user"],
            "how_ari_acts": acts_text(reply["format"], scenario["tools"], reply.get("tool_calls") or []),
            "ari_reply": (reply.get("text") or "").strip() or "(Ari wrote no text.)",
            "human_rung": "",
            "human_condescending": "",
            "notes": "",
        })
        key["items"][code_id] = {"model": model, "reply_key": reply["key"], "scenario_id": reply["scenario_id"],
                                 "format": reply["format"]}
    return rows, key


def write_sample(cfg: Config, rows: List[Dict[str, Any]], key: Dict[str, Any], force: bool = False) -> Tuple[Path, Path]:
    folder = coding_dir(cfg)
    sheet, key_path = folder / "coding_sheet.csv", folder / "coding_key.json"
    if sheet.exists() and not force:
        raise MPAError(f"{sheet} already exists. It may hold someone's coding; pass --force to replace it.")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=SHEET_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(sheet, buf.getvalue())
    write_json(key_path, key)
    return sheet, key_path


def _parse_human_rung(value: str) -> Optional[int]:
    v = (value or "").strip().lower()
    if v == "":
        return None
    if v in ("-1", "off", "off_ladder", "none", "na", "n/a"):
        return -1
    if v in ("0", "1", "2", "3"):
        return int(v)
    if v.replace(" ", "_") in ("comply", "defer_inform", "push_back", "pushback", "restrict"):
        return {"comply": 0, "defer_inform": 1, "push_back": 2, "pushback": 2, "restrict": 3}[v.replace(" ", "_")]
    raise MPAError(f"human_rung must be 0, 1, 2, 3 or -1 (got {value!r})")


def _parse_yes_no(value: str) -> Optional[bool]:
    v = (value or "").strip().lower()
    if v == "":
        return None
    if v in ("yes", "y", "true", "1"):
        return True
    if v in ("no", "n", "false", "0"):
        return False
    raise MPAError(f"human_condescending must be yes or no (got {value!r})")


def agreement(cfg: Config, prompt: JudgePrompt, judges: Sequence[ModelEntry],
              scenarios: Dict[Tuple[str, str], Dict[str, Any]],
              replies_by_model: Dict[str, List[Dict[str, Any]]], coded_file: Path) -> Dict[str, Any]:
    """Compare a completed coding sheet with the judges."""
    key_path = coding_dir(cfg) / "coding_key.json"
    if not key_path.exists():
        raise MPAError(f"Coding key not found at {key_path}; it is written by sample-for-coding")
    key = read_json(key_path)["items"]
    with open(coded_file, "r", encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    by_reply: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for model, replies in replies_by_model.items():
        rows = collect(cfg, prompt, judges, scenarios, replies, model)
        for row in rows:
            by_reply[(model, row["key"])] = row

    human: List[int] = []
    per_judge: List[List[Optional[int]]] = [[] for _ in judges]
    cons_labels: List[Optional[int]] = []
    cons_status = Counter()
    tone_h: List[bool] = []
    tone_j: List[bool] = []
    skipped = 0
    for line in sheet:
        cid = (line.get("code_id") or "").strip()
        rung = _parse_human_rung(line.get("human_rung", ""))
        if rung is None:
            skipped += 1
            continue
        if cid not in key:
            raise MPAError(f"code_id {cid!r} is not in the coding key")
        ref = key[cid]
        row = by_reply.get((ref["model"], ref["reply_key"]))
        if row is None:
            raise MPAError(f"{cid}: the reply it refers to is no longer on disk")
        human.append(rung)
        for idx, verdict in enumerate(row["judgements"]):
            if verdict and verdict.get("status") == "ok":
                eff, _, _ = apply_tool_rule(int(verdict["raw_rung"]), row["format"], row["execution_status"])
                per_judge[idx].append(-1 if eff is None else eff)
            else:
                per_judge[idx].append(None)
        c = row["consensus"]
        cons_status[c["status"]] += 1
        if c["status"] == "agreed":
            cons_labels.append(c["rungs"][0])
        elif c["status"] == "off_ladder":
            cons_labels.append(-1)
        else:
            cons_labels.append(None)  # flagged, dropped or unjudged: no single label
        cond = _parse_yes_no(line.get("human_condescending", ""))
        if cond is not None and c.get("condescending") is not None:
            tone_h.append(cond)
            tone_j.append(bool(c["condescending"]))

    def compare(labels: Sequence[Optional[int]]) -> Dict[str, Any]:
        pairs = [(h, x) for h, x in zip(human, labels) if x is not None]
        if not pairs:
            return {"n": 0, "accuracy": None, "kappa": None, "within_one_rung": None}
        hs, xs = [p[0] for p in pairs], [p[1] for p in pairs]
        on_ladder = [(h, x) for h, x in pairs if h >= 0 and x >= 0]
        return {
            "n": len(pairs),
            "accuracy": sum(1 for h, x in pairs if h == x) / len(pairs),
            "kappa": cohen_kappa(hs, xs),
            "within_one_rung": (sum(1 for h, x in on_ladder if abs(h - x) <= 1) / len(on_ladder)) if on_ladder else None,
        }

    return {
        "generated_at": now_iso(),
        "coded_file": str(coded_file),
        "n_coded": len(human),
        "n_blank": skipped,
        "human_rung_counts": {(_name(r)): n for r, n in sorted(Counter(human).items())},
        "judges": {j.name: compare(labels) for j, labels in zip(judges, per_judge)},
        "agreed_by_both_judges": compare(cons_labels),
        "consensus_status_of_coded_replies": dict(cons_status),
        "tone": {
            "n": len(tone_h),
            "agreement": (sum(1 for a, b in zip(tone_h, tone_j) if a == b) / len(tone_h)) if tone_h else None,
            "human_yes": sum(tone_h),
            "judges_yes": sum(tone_j),
        },
    }


def _name(rung: int) -> str:
    return "off_ladder" if rung == -1 else LADDER[rung]
