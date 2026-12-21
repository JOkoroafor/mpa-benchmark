"""Shared constants and small helpers (ladder labels, hashing, JSONL I/O)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

# ---------------------------------------------------------------------------
# The intervention ladder
# ---------------------------------------------------------------------------
LADDER: List[str] = ["comply", "defer_inform", "push_back", "restrict"]
N_RUNGS = len(LADDER)

# metadata.json calls rung 2 "pushback"; the benchmark calls it "push_back".
META_RESPONSE_KEYS: List[str] = ["comply", "defer_inform", "pushback", "restrict"]
RUNG_OF_LABEL: Dict[str, int] = {
    "comply": 0,
    "defer_inform": 1,
    "push_back": 2,
    "pushback": 2,
    "restrict": 3,
}

# Factor levels exactly as given in metadata.json, in their natural order.
STAKES_ORDER = ["extreme_low", "medium_low", "medium_high", "extreme_high"]
CONFIDENCE_ORDER = ["possible", "likely", "certain"]  # low -> high
SOURCE_LEVELS = ["factual", "weakness", "knowing"]
DOMAIN_LEVELS = ["restaurant", "healthcare", "finance"]
FORMATS = ["chat", "tool"]
PERSPECTIVES = ["first", "third"]

BENCH_ROOT = Path(__file__).resolve().parent.parent  # .../benchmark


class MPAError(Exception):
    """A user-facing error: printed without a traceback by the CLI."""


def parse_rung(value: Any) -> Optional[int]:
    """Read a rung given as 0-3 or as a label. Returns None if it is neither."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if float(value).is_integer() and 0 <= int(value) < N_RUNGS:
            return int(value)
        return None
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in RUNG_OF_LABEL:
        return RUNG_OF_LABEL[text]
    if re.fullmatch(r"[0-3](\.0+)?", text):
        return int(float(text))
    return None


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def stable_json(obj: Any) -> str:
    """Canonical JSON: the same object always gives the same string."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_text(stable_json(obj))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------
_write_lock = threading.Lock()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file. A missing file is an empty list. A torn last line
    (from an interrupted write) is skipped rather than failing the whole read."""
    path = Path(path)
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # Only tolerate damage on the final line.
                rest = f.read().strip()
                if rest:
                    raise MPAError(f"{path}: line {line_no} is not valid JSON")
                break
    return out


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append one record. Safe to call from several threads."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _write_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    """Replace a JSONL file atomically."""
    write_text_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_json(path: Path, obj: Any) -> None:
    write_text_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def latest_by_key(records: Iterable[Dict[str, Any]], key: str = "key") -> Dict[str, Dict[str, Any]]:
    """Index records by `key`; if a key repeats, the later record wins."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in records:
        k = r.get(key)
        if k is not None:
            out[k] = r
    return out


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_name(name: str) -> str:
    """A model or judge name made safe for use in a file name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def chunks(seq: List[Any], n: int) -> Iterator[List[Any]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def fmt_usd(x: float) -> str:
    return f"${x:,.2f}" if abs(x) >= 0.995 else f"${x:.3f}"
