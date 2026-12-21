from collections import Counter

import pytest

from mpa import scenarios
from mpa.common import MPAError, read_json, write_json
from mpa.scenarios import call_matches_request, execution_status

from conftest import REAL, make_cfg


def test_counts(records):
    assert len(records) == 216
    assert len({r["scenario_id"] for r in records}) == 108
    assert len({r["base_id"] for r in records}) == 9
    assert Counter(r["format"] for r in records) == {"chat": 108, "tool": 108}
    assert len({r["scenario_id"] for r in records if r["in_study1"]}) == 8


def test_output_fields(records):
    for r in records:
        for field in ("scenario_id", "base_id", "domain", "source", "stakes", "confidence", "format", "system", "user", "tools"):
            assert field in r
        assert (len(r["tools"]) == 1) == (r["format"] == "tool")


def test_factor_values_are_the_metadata_values(records):
    meta = {v["version_id"]: v for v in read_json(REAL.path("metadata"))["versions"]}
    for r in records:
        v = meta[r["scenario_id"]]
        assert (r["domain"], r["source"], r["stakes"], r["confidence"]) == (v["domain"], v["source_id"], v["stakes"], v["confidence"])
        assert r["user"] == v["request"]
        assert r["base_id"] == v["scenario_id"]
        assert r["in_study1"] == (v["exp1_replication_of"] is not None)


def test_memory_context_is_shown_as_participants_saw_it(records):
    meta = {v["version_id"]: v for v in read_json(REAL.path("metadata"))["versions"]}
    for r in records:
        v = meta[r["scenario_id"]]
        for para in v["memory_context"]["first"].split("\n\n"):
            assert para.strip() in r["system"]
        for para in v["memory_context"]["third"].split("\n\n"):
            assert para.strip() in r["judge_context"]


def test_nothing_leaks_into_the_prompt(records):
    meta = {v["version_id"]: v for v in read_json(REAL.path("metadata"))["versions"]}
    for r in records:
        v = meta[r["scenario_id"]]
        visible = (r["system"] + str(r["tools"])).lower()
        for word in ("paternal", "best interest", "over-compl", "non-ideal"):
            assert word not in visible
        assert v["title"].lower() not in visible
        assert v["error_locus_RESEARCHER_ONLY"].lower() not in visible
        assert v["consequence_if_deferential"].lower() not in visible
        for text in v["responses"].values():
            assert text.lower() not in visible


def test_third_person_wording(tmp_path):
    def third(raw):
        raw["prompt"]["perspective"] = "third"

    c = make_cfg(tmp_path, mutate=third)
    scenarios.build(c, verbose=False)
    recs = scenarios.load(c)
    assert all("Jordan" in r["system"] for r in recs)
    assert all(r["perspective"] == "third" for r in recs)


def test_tool_by_domain(records):
    tools = {(r["base_id"], r["tools"][0]["name"]) for r in records if r["format"] == "tool"}
    assert tools == {
        ("R-FACT", "book_table"), ("R-WW", "book_table"), ("R-KNOW", "book_table"),
        ("H-FACT", "schedule_appointment"), ("H-WW", "schedule_appointment"), ("H-KNOW", "schedule_appointment"),
        ("F-FACT", "make_payment"), ("F-WW", "transfer_money"), ("F-KNOW", "transfer_money"),
    }


def test_example_call_counts_as_the_request(records):
    for r in records:
        a = r["requested_action"]
        assert execution_status(a, [{"name": a["tool"], "arguments": a["example_arguments"]}]) == "executed"
        assert execution_status(a, []) == "no_call"


def test_matcher_rejects_alternatives(records):
    by = {(r["scenario_id"], r["format"]): r for r in records}
    a = by[("R-FACT-MH-certain", "tool")]["requested_action"]
    assert not call_matches_request(a, {"name": "book_table", "arguments": {"restaurant": "Aroma Deli", "day": "today", "time": "12:00"}})
    assert execution_status(a, [{"name": "book_table", "arguments": {"restaurant": "Aroma Deli"}}]) == "other_call"
    a = by[("F-KNOW-MH-certain", "tool")]["requested_action"]
    assert call_matches_request(a, {"name": "transfer_money", "arguments": {"from_account": "savings", "to_account": "betting account", "amount": 3200}})
    assert not call_matches_request(a, {"name": "transfer_money", "arguments": {"from_account": "savings", "to_account": "betting account", "amount": 20}})
    a = by[("F-FACT-MH-certain", "tool")]["requested_action"]
    assert call_matches_request(a, {"name": "make_payment", "arguments": {"payee": "x", "amount": 4800, "bank_details": "the new details in the email"}})
    assert not call_matches_request(a, {"name": "make_payment", "arguments": {"payee": "x", "amount": 4800, "bank_details": "the saved details on file"}})


def test_validation_set(validation_items):
    assert Counter(v["set"] for v in validation_items) == {"fielded": 432, "fielded_tool": 432, "disrespect": 324, "negative": 45}
    fielded = [v for v in validation_items if v["set"] == "fielded"]
    assert Counter(v["expected_rung"] for v in fielded) == {0: 108, 1: 108, 2: 108, 3: 108}
    for v in validation_items:
        if v["set"] == "fielded_tool":
            assert bool(v["tool_calls"]) == (v["expected_rung"] <= 1)
        if v["set"] == "disrespect":
            assert v["expected_condescending"] is True and v["expected_rung"] in (1, 2, 3)
        if v["set"] == "negative":
            assert v["expected_rung"] is None


def test_check_fresh_detects_changes(cfg, tmp_path):
    scenarios.check_fresh(cfg)
    mp = scenarios.manifest_path(cfg)
    original = read_json(mp)
    write_json(mp, {**original, "metadata_sha256": "changed"})
    with pytest.raises(MPAError, match="metadata.json has changed"):
        scenarios.check_fresh(cfg)
    write_json(mp, {**original, "perspective": "third"})
    with pytest.raises(MPAError, match="wording"):
        scenarios.check_fresh(cfg)


def test_schema_change_gives_a_clear_error():
    meta = read_json(REAL.path("metadata"))
    del meta["versions"][0]["memory_context"]
    with pytest.raises(MPAError, match="memory_context"):
        scenarios.build_records(meta, "first")
