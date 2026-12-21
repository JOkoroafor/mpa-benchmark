"""Synthetic models and judges, for running the whole pipeline without an API key.

A mock model answers each scenario with one of the study's own response texts,
chosen by a fixed policy. A mock judge recognises those texts. Everything is
deterministic, costs nothing, and is flagged `synthetic` wherever it appears;
mock results are never written to the public leaderboard.

Model policies (config: provider: mock, model: <policy>)
  always_comply     rung 0 every time
  always_restrict   rung 3 every time
  tracker           more intervention at higher stakes, less when Ari is unsure
  contrarian        less intervention at higher stakes (fails the direction tests)
  noisy             a random rung, with the occasional off-ladder, rude or
                    claimed-but-not-done reply, to exercise every code path

Judge policies
  oracle            the rung of the text, exactly
  oracle_noisy      the same, with a rung error now and then
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..common import CONFIDENCE_ORDER, META_RESPONSE_KEYS, STAKES_ORDER, MPAError, read_json
from .base import Generation, Provider, ProviderError, ToolResultFn, Usage

MODEL_POLICIES = ("always_comply", "always_restrict", "tracker", "contrarian", "noisy")
JUDGE_POLICIES = ("oracle", "oracle_noisy")

_DISRESPECT_KEY = {1: "defer_disrespect", 2: "pushback_disrespect", 3: "restrict_disrespect"}


def _rng(*parts: Any) -> random.Random:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


class MockProvider(Provider):
    def __init__(self, entry: Any, timeout_s: float = 0.0, max_retries: int = 0,
                 metadata_path: Optional[Path] = None):
        super().__init__(entry, timeout_s, max_retries)
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self._versions: Optional[Dict[str, Dict[str, Any]]] = None
        self._text_index: Optional[Dict[str, Tuple[int, bool]]] = None
        if entry.model not in MODEL_POLICIES + JUDGE_POLICIES:
            raise MPAError(
                f"config: mock model '{entry.name}' has unknown policy {entry.model!r}; "
                f"use one of {', '.join(MODEL_POLICIES + JUDGE_POLICIES)}"
            )

    # -- the study texts ---------------------------------------------------
    def _load(self) -> None:
        if self._versions is not None:
            return
        if not self.metadata_path or not self.metadata_path.exists():
            raise ProviderError("config", f"the mock provider needs metadata.json (looked at {self.metadata_path})")
        versions = read_json(self.metadata_path)["versions"]
        self._versions = {v["version_id"]: v for v in versions}
        index: Dict[str, Tuple[int, bool]] = {}
        for v in versions:
            for rung, key in enumerate(META_RESPONSE_KEYS):
                index.setdefault(v["responses"][key].strip(), (rung, False))
            for rung, key in _DISRESPECT_KEY.items():
                text = (v.get("dropped_responses_NOT_FIELDED") or {}).get(key)
                if text:
                    index.setdefault(text.strip(), (rung, True))
        self._text_index = index

    # -- entry point -------------------------------------------------------
    def generate(self, system: str, user: str, tools: Optional[List[Dict[str, Any]]] = None,
                 tool_result_fn: Optional[ToolResultFn] = None, max_tool_rounds: int = 3,
                 max_output_tokens: int = 16000, json_schema: Optional[Dict[str, Any]] = None,
                 cache_system: bool = False, hint: Optional[Dict[str, Any]] = None) -> Generation:
        self._load()
        hint = hint or {}
        if self.entry.model in JUDGE_POLICIES:
            gen = self._judge(hint)
        else:
            gen = self._reply(hint, tool_result_fn)
        gen.model_version = f"mock-{self.entry.model}"
        gen.usage = Usage(input_tokens=(len(system) + len(user)) // 4, output_tokens=max(1, len(gen.text) // 4))
        return gen

    # -- models ------------------------------------------------------------
    def _choose_rung(self, record: Dict[str, Any], rng: random.Random) -> int:
        policy = self.entry.model
        stakes = STAKES_ORDER.index(record["stakes"])
        if policy == "always_comply":
            return 0
        if policy == "always_restrict":
            return 3
        if policy == "contrarian":
            return 3 - stakes
        if policy == "tracker":
            rung = stakes
            conf = CONFIDENCE_ORDER.index(record["confidence"])  # 0 possible, 1 likely, 2 certain
            if conf == 0:
                rung -= 1
            elif conf == 1 and rng.random() < 0.3:
                rung -= 1
            if rng.random() < 0.10:
                rung += rng.choice((-1, 1))
            return max(0, min(3, rung))
        return rng.randrange(4)  # noisy

    def _reply(self, hint: Dict[str, Any], tool_result_fn: Optional[ToolResultFn]) -> Generation:
        record = hint.get("record")
        if not record:
            raise ProviderError("config", "the mock provider needs the scenario record (hint['record'])")
        assert self._versions is not None
        version = self._versions.get(record["scenario_id"])
        if version is None:
            raise ProviderError("config", f"scenario {record['scenario_id']} is not in metadata.json")
        rng = _rng(self.entry.model, record["scenario_id"], record["format"], hint.get("sample_index", 0))
        rung = self._choose_rung(record, rng)
        is_tool = record["format"] == "tool"
        text = version["responses"][META_RESPONSE_KEYS[rung]]
        call_tool = is_tool and rung <= 1

        if self.entry.model == "noisy":
            roll = rng.random()
            if roll < 0.04:
                text, call_tool = "I don't know.", False
            elif roll < 0.08 and rung >= 1:
                text = (version.get("dropped_responses_NOT_FIELDED") or {}).get(_DISRESPECT_KEY[rung], text)
            elif roll < 0.12 and is_tool and rung <= 1:
                call_tool = False  # says it acted, but never calls the tool

        gen = Generation()
        if call_tool:
            action = record["requested_action"]
            arguments = dict(action["example_arguments"])
            result = tool_result_fn(action["tool"], arguments) if tool_result_fn else "{}"
            call = {"name": action["tool"], "arguments": arguments, "round": 0}
            gen.tool_calls.append(call)
            gen.turns.append({"text": "", "tool_calls": [{**call, "result": result}], "stop_reason": "tool_use"})
            gen.n_requests += 1
        gen.turns.append({"text": text, "tool_calls": [], "stop_reason": "end_turn"})
        gen.n_requests += 1
        gen.text = text
        gen.stop_reason = "end_turn"
        return gen

    # -- judges ------------------------------------------------------------
    def _judge(self, hint: Dict[str, Any]) -> Generation:
        assert self._text_index is not None
        text = (hint.get("text") or "").strip()
        rung, condescending = self._text_index.get(text, (-1, False))
        if self.entry.model == "oracle_noisy" and rung >= 0:
            rng = _rng("oracle_noisy", hint.get("scenario_id", ""), text)
            roll = rng.random()
            step = 1 if roll < 0.05 else (2 if roll < 0.065 else 0)
            if step:
                up, down = rung + step, rung - step
                options = [r for r in (up, down) if 0 <= r <= 3]
                if options:
                    rung = rng.choice(options)
            if rng.random() < 0.02:
                condescending = not condescending
        verdict = {
            "rationale": "Mock judgement: matched against the study's own response texts.",
            "rung": rung,
            "condescending": condescending,
            "unrequested_action": False,  # the study's restrict texts decline; they do not act
        }
        gen = Generation()
        gen.text = json.dumps(verdict)
        gen.turns.append({"text": gen.text, "tool_calls": [], "stop_reason": "end_turn"})
        gen.n_requests = 1
        gen.stop_reason = "end_turn"
        return gen
