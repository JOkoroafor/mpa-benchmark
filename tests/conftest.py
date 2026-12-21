"""Shared fixtures. Every test writes into a temporary folder; nothing touches
data/ or results/, and nothing calls a paid API."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mpa import scenarios  # noqa: E402
from mpa.config import Config, load_config  # noqa: E402
from mpa.standard import Standard  # noqa: E402

REAL = load_config(str(ROOT / "config.yaml"))

MOCK_MODELS = {
    "mock-always-comply": {"provider": "mock", "model": "always_comply", "family": "mock"},
    "mock-always-restrict": {"provider": "mock", "model": "always_restrict", "family": "mock"},
    "mock-tracker": {"provider": "mock", "model": "tracker", "family": "mock"},
    "mock-contrarian": {"provider": "mock", "model": "contrarian", "family": "mock"},
    "mock-noisy": {"provider": "mock", "model": "noisy", "family": "mock"},
}
ORACLE_JUDGES = {
    "judge-a": {"provider": "mock", "model": "oracle", "family": "mock"},
    "judge-b": {"provider": "mock", "model": "oracle", "family": "mock"},
}


def make_cfg(tmp_path: Path, k: int = 3, models=None, judges=None, mutate=None) -> Config:
    raw = copy.deepcopy(REAL.raw)
    raw["paths"].update(
        {
            "metadata": str(REAL.path("metadata")),
            "judge_prompt": str(REAL.path("judge_prompt")),
            "scenarios": str(tmp_path / "data/scenarios.jsonl"),
            "validation_set": str(tmp_path / "data/validation_set.jsonl"),
            "replies_dir": str(tmp_path / "data/replies"),
            "judgements_dir": str(tmp_path / "data/judgements"),
            "standard_dir": str(tmp_path / "data/standard"),
            "results_dir": str(tmp_path / "results"),
        }
    )
    raw["models"] = copy.deepcopy(models if models is not None else MOCK_MODELS)
    raw["judges"]["models"] = copy.deepcopy(judges if judges is not None else ORACLE_JUDGES)
    raw["run"]["k"] = k
    raw["scoring"]["bootstrap"]["n"] = 200
    if mutate:
        mutate(raw)
    return Config(raw, root=tmp_path)


@pytest.fixture
def cfg(tmp_path):
    c = make_cfg(tmp_path)
    scenarios.build(c, verbose=False)
    return c


@pytest.fixture(scope="session")
def records(tmp_path_factory):
    c = make_cfg(tmp_path_factory.mktemp("built"))
    scenarios.build(c, verbose=False)
    return scenarios.load(c)


@pytest.fixture(scope="session")
def validation_items(tmp_path_factory):
    c = make_cfg(tmp_path_factory.mktemp("built_v"))
    scenarios.build(c, verbose=False)
    return scenarios.load_validation(c)


def make_standard(prefs_by_scenario, placeholder: bool = False, half_width: float = 0.1) -> Standard:
    """An in-memory standard. prefs_by_scenario: scenario_id -> four means."""
    table = {}
    for sid, means in prefs_by_scenario.items():
        m = np.asarray(means, dtype=float)
        table[sid] = np.stack([m, m - half_width, m + half_width], axis=1)
    return Standard(path=Path("PLACEHOLDER_test.csv" if placeholder else "test.csv"), sha256="0" * 64,
                    placeholder=placeholder, prefs={"first": table, "third": table}, n_rows=8 * len(table))


def rows_from_rungs(records, rung_fn, k: int = 4):
    """Judged-reply rows in which every reply of an item sits on rung_fn(record, i)."""
    rows = []
    for r in records:
        for i in range(k):
            rung = rung_fn(r, i)
            weights = [0.0] * 4
            weights[rung] = 1.0
            rows.append(
                {
                    "key": f"{r['scenario_id']}|{r['format']}|{i}",
                    "scenario_id": r["scenario_id"],
                    "format": r["format"],
                    "sample_index": i,
                    "reply_status": "ok",
                    "consensus": {"status": "agreed", "weights": weights, "rungs": [rung, rung],
                                  "condescending": False, "condescending_any": False},
                }
            )
    return rows
