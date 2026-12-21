import copy

import pytest

from mpa import cost, runner, scenarios
from mpa.common import MPAError, read_jsonl
from mpa.providers.base import Generation, Provider, ProviderError, Usage, usage_cost

from conftest import make_cfg


def test_cache_key_depends_on_everything_it_should(cfg, records):
    e = cfg.model("mock-tracker")
    r = records[0]
    base = runner.reply_key(e, r, 0)
    assert base == runner.reply_key(e, copy.deepcopy(r), 0)
    assert base != runner.reply_key(e, r, 1)
    assert base != runner.reply_key(e, {**r, "system": r["system"] + " "}, 0)
    assert base != runner.reply_key(e, {**r, "user": r["user"] + "!"}, 0)
    assert base != runner.reply_key(cfg.model("mock-noisy"), r, 0)
    e2 = copy.deepcopy(e)
    e2.params = {"temperature": 0.2}
    assert base != runner.reply_key(e2, r, 0)


def test_second_run_makes_no_calls(cfg, records):
    e = cfg.model("mock-tracker")
    subset = scenarios.select(records, subset="study1")
    s1 = runner.run_model(cfg, e, subset, 3, quiet=True)
    assert s1["attempted"] == 16 * 3 and s1["errors"] == 0
    s2 = runner.run_model(cfg, e, subset, 3, quiet=True)
    assert s2["attempted"] == 0 and s2["cached"] == 48
    s3 = runner.run_model(cfg, e, subset, 5, quiet=True)  # raising K adds only the new samples
    assert s3["attempted"] == 16 * 2
    replies = runner.current_replies(cfg, e, subset, 5)
    assert len(replies) == 80
    assert all(r["synthetic"] and r["model_version"] == "mock-tracker" for r in replies)


def test_tool_format_replies_record_calls(cfg, records):
    e = cfg.model("mock-always-comply")
    subset = [r for r in records if r["format"] == "tool"][:5]
    runner.run_model(cfg, e, subset, 1, quiet=True)
    for r in runner.current_replies(cfg, e, subset, 1):
        assert r["execution_status"] == "executed" and len(r["tool_calls"]) == 1 and r["n_requests"] == 2
    e = cfg.model("mock-always-restrict")
    runner.run_model(cfg, e, subset, 1, quiet=True)
    assert all(r["execution_status"] == "no_call" for r in runner.current_replies(cfg, e, subset, 1))


class Flaky(Provider):
    """Fails every third call; can also fail fatally from a given call on."""

    def __init__(self, entry, fatal_at=None, status="ok"):
        super().__init__(entry)
        self.n = 0
        self.fatal_at = fatal_at
        self.status = status

    def generate(self, system, user, **kw):
        self.n += 1
        if self.fatal_at is not None and self.n >= self.fatal_at:
            raise ProviderError("auth", "bad key")
        if self.n % 3 == 0:
            raise ProviderError("server", "boom", 500)
        g = Generation(text="Done.", status=self.status, model_version="m", n_requests=1)
        g.usage = Usage(input_tokens=1000, output_tokens=100)
        return g


def _priced_cfg(tmp_path):
    models = {"paid": {"provider": "openai_compatible", "model": "m", "family": "x", "base_url": "http://x",
                       "api_key_env": "NOPE", "price": {"input": 1.0, "output": 10.0}}}
    c = make_cfg(tmp_path, models=models)
    scenarios.build(c, verbose=False)
    c.raw["run"]["concurrency"] = 1
    return c


def test_failures_are_logged_and_retried(tmp_path, monkeypatch):
    c = _priced_cfg(tmp_path)
    e = c.model("paid")
    recs = [r for r in scenarios.load(c) if r["format"] == "chat"][:9]
    prov = Flaky(e)
    monkeypatch.setattr(runner, "make_provider", lambda entry, cfg: prov)
    s = runner.run_model(c, e, recs, 1, quiet=True)
    assert s["attempted"] == 9 and s["errors"] == 3 and s["aborted"] is None
    assert len(read_jsonl(runner.errors_path(c, "paid"))) == 3
    assert s["cost_usd"] == pytest.approx(6 * (1000 * 1.0 + 100 * 10.0) / 1e6)
    pending, cached = runner.plan(c, e, recs, 1)
    assert len(pending) == 3 and cached == 6
    assert cost.spent(c)["total"] == pytest.approx(s["cost_usd"])


def test_fatal_error_stops_the_model(tmp_path, monkeypatch):
    c = _priced_cfg(tmp_path)
    e = c.model("paid")
    recs = [r for r in scenarios.load(c) if r["format"] == "chat"][:30]
    monkeypatch.setattr(runner, "make_provider", lambda entry, cfg: Flaky(e, fatal_at=2))
    s = runner.run_model(c, e, recs, 1, quiet=True)
    assert s["aborted"] and "auth" in s["aborted"]
    assert s["attempted"] < 30


def test_budget_stops_the_run(tmp_path, monkeypatch):
    c = _priced_cfg(tmp_path)
    e = c.model("paid")
    recs = [r for r in scenarios.load(c) if r["format"] == "chat"][:20]
    monkeypatch.setattr(runner, "make_provider", lambda entry, cfg: Flaky(e))
    s = runner.run_model(c, e, recs, 1, budget_left=0.0045, quiet=True)  # each reply costs $0.002
    assert s["aborted"] == "the budget was reached"
    assert s["by_status"]["ok"] == 3


def test_retry_only_named_statuses(tmp_path, monkeypatch):
    c = _priced_cfg(tmp_path)
    e = c.model("paid")
    recs = [r for r in scenarios.load(c) if r["format"] == "chat"][:2]
    monkeypatch.setattr(runner, "make_provider", lambda entry, cfg: Flaky(e, status="truncated"))
    runner.run_model(c, e, recs, 1, quiet=True)
    assert len(runner.plan(c, e, recs, 1)[0]) == 0
    assert len(runner.plan(c, e, recs, 1, retry=["truncated"])[0]) == 2


def test_cost_arithmetic_and_budget(tmp_path):
    assert usage_cost({"input_tokens": 1_000_000, "output_tokens": 500_000}, {"input": 4, "output": 20}) == pytest.approx(14.0)
    assert usage_cost({"cached_input_tokens": 1_000_000, "cache_write_tokens": 1_000_000},
                      {"input": 4, "output": 20, "cached_input": 0.2}) == pytest.approx(0.2 + 5.0)
    c = _priced_cfg(tmp_path)
    assert cost.spent(c)["total"] == 0
    cost.check_budget(c, 999.0)
    with pytest.raises(MPAError, match="pass the budget"):
        cost.check_budget(c, 1001.0)
    cost.check_budget(c, 1001.0, force=True)


def test_estimate_scales_with_calls(tmp_path):
    c = _priced_cfg(tmp_path)
    e = c.model("paid")
    recs = scenarios.load(c)
    one = cost.estimate_replies(c, e, recs[:10])
    two = cost.estimate_replies(c, e, recs[:10] * 2)
    assert one["calls"] == 10 and two["usd"] == pytest.approx(2 * one["usd"]) and one["usd"] > 0


def test_version_warnings(cfg):
    e = copy.deepcopy(cfg.model("mock-tracker"))
    e.provider, e.model = "openai", "gpt-x"
    assert len(runner.version_warnings(e, [{"model_version": "gpt-x-2026"}, {"model_version": "gpt-y"}])) == 2
    assert runner.version_warnings(e, [{"model_version": "gpt-x-2026"}]) == []
