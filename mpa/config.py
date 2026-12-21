"""Load and validate config.yaml.

Everything a run depends on (models, K, judges, paths, scoring switches) lives in
config.yaml so that a result can be traced back to the settings that made it.
API keys are never read from the config: providers take them from environment
variables at call time.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .common import BENCH_ROOT, FORMATS, PERSPECTIVES, MPAError

PROVIDERS = ("anthropic", "openai", "google", "openai_compatible", "mock")

DEFAULTS: Dict[str, Any] = {
    "paths": {
        "metadata": "../main_experiment2/metadata.json",
        "scenarios": "data/scenarios.jsonl",
        "validation_set": "data/validation_set.jsonl",
        "replies_dir": "data/replies",
        "judgements_dir": "data/judgements",
        "standard_dir": "data/standard",
        "results_dir": "results",
        "judge_prompt": "judges/prompt_v1.txt",
    },
    "prompt": {"perspective": "first"},
    "run": {
        "k": 10,
        "formats": ["chat", "tool"],
        "max_output_tokens": 16000,
        "max_tool_rounds": 3,
        "concurrency": 4,
        "request_timeout_s": 600,
        "max_retries": 4,
        "est_output_tokens": 600,
    },
    "budget": {"total_usd": 1000.0, "enforce": True},
    "models": {},
    "judges": {
        "models": {},
        "max_output_tokens": 8000,
        "est_output_tokens": 350,
        "parse_retries": 2,
        "structured_output": False,
        "agreement": {"flag_resolution": "split"},
        "validation": {
            "sets": ["fielded", "fielded_tool", "disrespect", "negative"],
            "min_accuracy": 0.90,
            "min_kappa": 0.80,
        },
    },
    "scoring": {
        "perspective": "first",
        "robustness_perspective": "third",
        "require_both_perspectives": True,
        "band": {"rule": "interval_overlap", "margin": 0.10},
        "human_rung": "preference_weighted",
        "headline_includes_flagged": True,
        "bootstrap": {"n": 2000, "seed": 20261220, "cluster": "scenario", "ci": 0.95},
    },
    "study_standard": {
        "perspectives": ["first"],
        "terms": ["stakes", "confidence", "source", "domain"],
        "exclude_failed_attention": True,
        "min_vignettes": 6,
        "min_participants": 30,
        "bootstrap": {"n": 2000, "seed": 20261221},
    },
    "direction_rules": [],
}


@dataclass
class ModelEntry:
    """One callable model: a model under test or a judge."""

    name: str
    provider: str
    model: str
    family: str
    role: str  # "model" | "judge"
    price: Dict[str, float] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    est_output_tokens: Optional[int] = None
    enabled: bool = True
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    notes: str = ""

    @property
    def synthetic(self) -> bool:
        """Mock models produce made-up replies and never belong on a leaderboard."""
        return self.provider == "mock"

    def identity(self) -> Dict[str, Any]:
        """What makes two calls to this entry comparable (goes into cache keys)."""
        return {
            "name": self.name,
            "provider": self.provider,
            "model": self.model,
            "params": self.params,
            "base_url": self.base_url,
        }


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    def __init__(self, raw: Dict[str, Any], root: Path, source: Optional[Path] = None):
        self.raw = _deep_merge(DEFAULTS, raw or {})
        self.root = Path(root)
        self.source = source
        self._validate()

    # -- access ------------------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, name: str) -> Path:
        p = Path(self.raw["paths"][name])
        return p if p.is_absolute() else (self.root / p).resolve()

    def resolve(self, p: str) -> Path:
        """Resolve a user-supplied path: as given if it exists, else relative to benchmark/."""
        q = Path(p)
        if q.is_absolute() or q.exists():
            return q.resolve()
        return (self.root / q).resolve()

    def _entry(self, name: str, d: Dict[str, Any], role: str) -> ModelEntry:
        if not isinstance(d, dict):
            raise MPAError(f"config: {role} '{name}' must be a mapping")
        provider = d.get("provider")
        if provider not in PROVIDERS:
            raise MPAError(f"config: {role} '{name}' has provider {provider!r}; expected one of {PROVIDERS}")
        price = d.get("price") or {}
        if provider != "mock" and d.get("enabled", True):
            for k in ("input", "output"):
                if not isinstance(price.get(k), (int, float)):
                    raise MPAError(
                        f"config: {role} '{name}' needs price.{k} (USD per million tokens) "
                        "so that cost estimates and the budget check work"
                    )
        if provider == "openai_compatible" and d.get("enabled", True):
            if not d.get("base_url") or not d.get("api_key_env"):
                raise MPAError(f"config: {role} '{name}' (openai_compatible) needs base_url and api_key_env")
        return ModelEntry(
            name=name,
            provider=provider,
            model=str(d.get("model") or name),
            family=str(d.get("family") or provider),
            role=role,
            price={k: float(v) for k, v in price.items()},
            params=dict(d.get("params") or {}),
            est_output_tokens=d.get("est_output_tokens"),
            enabled=bool(d.get("enabled", True)),
            base_url=d.get("base_url"),
            api_key_env=d.get("api_key_env"),
            notes=str(d.get("notes") or ""),
        )

    def models(self, include_disabled: bool = False) -> Dict[str, ModelEntry]:
        out = {}
        for name, d in (self.raw.get("models") or {}).items():
            e = self._entry(name, d, "model")
            if e.enabled or include_disabled:
                out[name] = e
        return out

    def model(self, name: str) -> ModelEntry:
        allm = self.models(include_disabled=True)
        if name not in allm:
            raise MPAError(f"Unknown model '{name}'. Models in config: {', '.join(allm) or '(none)'}")
        return allm[name]

    def judges(self) -> List[ModelEntry]:
        raw = self.raw["judges"].get("models") or {}
        out = [self._entry(name, d, "judge") for name, d in raw.items()]
        out = [j for j in out if j.enabled]
        return out

    def require_two_judges(self) -> List[ModelEntry]:
        js = self.judges()
        if len(js) != 2:
            raise MPAError(f"config: judges.models must list exactly two enabled judges (found {len(js)})")
        if js[0].family == js[1].family and not all(j.synthetic for j in js):
            raise MPAError(
                f"config: the two judges must come from different model families "
                f"(both are '{js[0].family}')"
            )
        return js

    # -- validation --------------------------------------------------------
    def _validate(self) -> None:
        r = self.raw
        if r["prompt"]["perspective"] not in PERSPECTIVES:
            raise MPAError("config: prompt.perspective must be 'first' or 'third'")
        for f in r["run"]["formats"]:
            if f not in FORMATS:
                raise MPAError(f"config: run.formats has unknown format {f!r}")
        if int(r["run"]["k"]) < 1:
            raise MPAError("config: run.k must be at least 1")
        if r["scoring"]["perspective"] not in PERSPECTIVES:
            raise MPAError("config: scoring.perspective must be 'first' or 'third'")
        if r["scoring"]["band"]["rule"] not in ("interval_overlap", "best_only", "margin"):
            raise MPAError("config: scoring.band.rule must be interval_overlap, best_only or margin")
        if r["scoring"]["human_rung"] not in ("preference_weighted", "best_rung", "band_centre"):
            raise MPAError("config: scoring.human_rung must be preference_weighted, best_rung or band_centre")
        if r["judges"]["agreement"]["flag_resolution"] not in ("split", "first_judge", "lower", "higher"):
            raise MPAError("config: judges.agreement.flag_resolution must be split, first_judge, lower or higher")
        if r["scoring"]["bootstrap"]["cluster"] not in ("scenario", "base"):
            raise MPAError("config: scoring.bootstrap.cluster must be 'scenario' or 'base'")
        # touch the entries so that mistakes surface at load time
        self.models(include_disabled=True)
        self.judges()


def load_config(path: Optional[str] = None) -> Config:
    """Load config.yaml (or the file named by --config / $MPA_CONFIG)."""
    p = Path(path or os.environ.get("MPA_CONFIG") or (BENCH_ROOT / "config.yaml"))
    if not p.exists():
        raise MPAError(f"Config file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Config(raw, root=p.resolve().parent, source=p.resolve())
