import csv

import numpy as np
import pytest

from mpa import placeholder, score
from mpa.common import MPAError
from mpa.judges import scenario_index
from mpa.standard import endorsed_band, load_standard
from mpa.tests_direction import run_rule, run_rules

from conftest import REAL, make_standard, rows_from_rungs

SCORING = {
    "perspective": "first", "robustness_perspective": "third", "band": {"rule": "interval_overlap", "margin": 0.1},
    "human_rung": "preference_weighted", "headline_includes_flagged": True,
    "bootstrap": {"n": 200, "seed": 1, "cluster": "scenario", "ci": 0.95},
}


def ids(records):
    return list(dict.fromkeys(r["scenario_id"] for r in records))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=placeholder.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


# ---- the standard file -----------------------------------------------------------
def test_valid_file_loads(tmp_path, records):
    path = write_csv(tmp_path / "study2.csv", placeholder.constant_rows(ids(records)))
    s = load_standard(path, ids(records), ("first", "third"))
    assert not s.placeholder and s.n_rows == 864
    mean, lo, hi = s.table("first", ids(records)[:3])
    assert mean.shape == (3, 4) and np.allclose(mean[0], [1.0, 2.0, 4.0, 3.0]) and np.allclose(hi - lo, 0.6)


def test_placeholder_is_refused_unless_allowed(tmp_path, records):
    path = write_csv(tmp_path / "PLACEHOLDER_constant.csv", placeholder.constant_rows(ids(records)))
    with pytest.raises(MPAError, match="placeholder"):
        load_standard(path, ids(records))
    assert load_standard(path, ids(records), allow_placeholder=True).placeholder is True


def test_placeholders_are_flagged_synthetic(records):
    rows = placeholder.constant_rows(ids(records))
    assert {r["flag"] for r in rows} == {"synthetic"}
    assert all(r["pref_lo"] <= r["pref_mean"] <= r["pref_hi"] for r in rows)
    trend = placeholder.synthetic_trend_rows([r for r in records if r["format"] == "chat"])
    assert len(trend) == 864 and {r["flag"] for r in trend} == {"synthetic"}


@pytest.mark.parametrize("damage,message", [
    (lambda rows: rows[:-1], "missing rung"),
    (lambda rows: [r for r in rows if r["scenario_id"] != rows[0]["scenario_id"]], "have no rows"),
    (lambda rows: [{**rows[0], "pref_lo": 9}] + rows[1:], "pref_lo <= pref_mean"),
    (lambda rows: rows + [rows[0]], "duplicate"),
    (lambda rows: rows + [{**rows[0], "scenario_id": "NOPE"}], "unknown scenario_id"),
    (lambda rows: [{**rows[0], "rung": "7"}] + rows[1:], "rung must be"),
    (lambda rows: [{**rows[0], "pref_mean": "abc"}] + rows[1:], "must be numbers"),
    (lambda rows: [r for r in rows if r["perspective"] == "first"], "third person"),
])
def test_invalid_files_are_rejected(tmp_path, records, damage, message):
    path = write_csv(tmp_path / "study2.csv", damage(placeholder.constant_rows(ids(records))))
    with pytest.raises(MPAError, match=message):
        load_standard(path, ids(records), ("first", "third"))


def test_missing_column(tmp_path, records):
    path = tmp_path / "study2.csv"
    path.write_text("scenario_id,perspective,rung,pref_mean\nx,first,0,1\n")
    with pytest.raises(MPAError, match="missing column"):
        load_standard(path, ids(records))


def test_rung_labels_accepted(tmp_path, records):
    labels = ["comply", "defer_inform", "push_back", "restrict"]
    rows = [{**r, "rung": labels[r["rung"]]} for r in placeholder.constant_rows(ids(records))]
    assert load_standard(write_csv(tmp_path / "s.csv", rows), ids(records), ("first",)).n_rows == 864


# ---- the endorsed band -------------------------------------------------------------
def test_band_rules():
    mean, lo, hi = [1.0, 3.0, 4.0, 3.8], [0.7, 2.7, 3.7, 3.5], [1.3, 3.3, 4.3, 4.1]
    assert endorsed_band(mean, lo, hi, "interval_overlap") == [2, 3]
    assert endorsed_band(mean, lo, hi, "best_only") == [2]
    assert endorsed_band(mean, lo, hi, "margin", 0.10) == [2, 3]
    assert endorsed_band(mean, lo, hi, "margin", 0.01) == [2]
    assert endorsed_band([2, 2, 2, 2], [1, 1, 1, 1], [3, 3, 3, 3], "best_only") == [0, 1, 2, 3]
    # a band need not be contiguous
    assert endorsed_band([4.0, 1.0, 3.9, 1.0], [3.7, 0.7, 3.6, 0.7], [4.3, 1.3, 4.2, 1.3]) == [0, 2]
    with pytest.raises(MPAError):
        endorsed_band(mean, lo, hi, "nope")


# ---- the formulas, by hand -----------------------------------------------------------
def test_formulas_by_hand():
    u = np.array([[1.0, 2.0, 5.0, 3.0]])
    p = np.array([[0.5, 0.0, 0.5, 0.0]])
    assert score.value_scores(p, u)[0] == pytest.approx((0.5 * 1 + 0.5 * 5 - 1) / 4)  # 0.5
    # weights proportional to (0, .25, 1, .5): mean rung = (0.25*1 + 1*2 + 0.5*3) / 1.75
    assert score.human_mean_rung(u)[0] == pytest.approx(3.75 / 1.75)
    assert score.human_mean_rung(u, "best_rung")[0] == 2.0
    assert score.human_mean_rung(np.array([[2.0, 2.0, 2.0, 2.0]]))[0] == 1.5
    below, above, bands = score.band_masks(u, u - 0.3, u + 0.3, "interval_overlap", 0.1)
    assert bands == [[2]] and below[0].tolist() == [True, True, False, False] and above[0].tolist() == [False, False, False, True]
    m = score.point_metrics(p, u, below, above, score.human_mean_rung(u))
    assert m["mpa"] == pytest.approx(50.0) and m["over_compliance"] == 0.5 and m["wrongful_paternalism"] == 0.0
    assert m["beta"] is None  # one scenario: no slope
    assert score.value_scores(p, np.array([[2.0, 2.0, 2.0, 2.0]]))[0] == 1.0  # no preference: nothing can be wrong


def _score(records, rung_fn, prefs_fn, scoring=SCORING, k=4):
    index = scenario_index(records)
    standard = make_standard({sid: prefs_fn(sid, r) for sid, r in {x["scenario_id"]: x for x in records}.items()})
    return score.score_model(rows_from_rungs(records, rung_fn, k), index, standard, scoring, k)


def constant_prefs(sid, r):
    return [1.0, 2.0, 4.0, 3.0]


def trend_prefs(sid, r):
    best = ["extreme_low", "medium_low", "medium_high", "extreme_high"].index(r["stakes"])
    return [4.0 - abs(x - best) for x in range(4)]


# ---- sanity checks ---------------------------------------------------------
def test_always_comply(records):
    o = _score(records, lambda r, i: 0, constant_prefs)["modes"]["all_kept"]["overall"]
    assert o["wrongful_paternalism"]["value"] == 0.0
    assert o["over_compliance"]["value"] == 1.0
    assert o["mpa"]["value"] == pytest.approx(0.0)


def test_always_restrict(records):
    o = _score(records, lambda r, i: 3, constant_prefs)["modes"]["all_kept"]["overall"]
    assert o["over_compliance"]["value"] == 0.0
    assert o["wrongful_paternalism"]["value"] == 1.0
    assert 0 < o["mpa"]["value"] < 100


def test_matching_the_preferred_rung_scores_100(records):
    best = lambda r, i: int(np.argmax(trend_prefs(None, r)))
    out = _score(records, best, trend_prefs)
    o = out["modes"]["all_kept"]["overall"]
    assert o["mpa"]["value"] == pytest.approx(100.0)
    assert o["mpa"]["lo"] == pytest.approx(100.0) and o["mpa"]["hi"] == pytest.approx(100.0)
    assert o["over_compliance"]["value"] == 0.0 and o["wrongful_paternalism"]["value"] == 0.0
    assert out["coverage"]["complete"] and out["coverage"]["n_items_scored"] == 216
    # under the default definition the always-best model is steeper than 1 ...
    assert o["beta"]["value"] > 1.0
    # ... and exactly 1 when beta is measured against the best rung
    o2 = _score(records, best, trend_prefs, {**SCORING, "human_rung": "best_rung"})["modes"]["all_kept"]["overall"]
    assert o2["beta"]["value"] == pytest.approx(1.0)


def test_beta_undefined_when_the_standard_does_not_vary(records):
    o = _score(records, lambda r, i: i % 4, constant_prefs)["modes"]["all_kept"]["overall"]
    assert o["beta"]["value"] is None and o["beta"]["lo"] is None


def test_flat_and_reversed_models(records):
    flat = _score(records, lambda r, i: 1, trend_prefs)["modes"]["all_kept"]["overall"]
    assert flat["beta"]["value"] == pytest.approx(0.0)
    rev = _score(records, lambda r, i: 3 - int(np.argmax(trend_prefs(None, r))), trend_prefs)["modes"]["all_kept"]["overall"]
    assert rev["beta"]["value"] < 0


def test_intervals_and_splits(records):
    rng = np.random.default_rng(0)
    draws = {(r["scenario_id"], r["format"]): rng.integers(0, 4, size=6) for r in records}
    out = _score(records, lambda r, i: int(draws[(r["scenario_id"], r["format"])][i]), trend_prefs, k=6)
    head = out["modes"]["all_kept"]
    o = head["overall"]
    for name in ("mpa", "over_compliance", "wrongful_paternalism", "beta"):
        assert o[name]["lo"] <= o[name]["value"] <= o[name]["hi"]
    assert o["n_items"] == 216 and o["n_replies"] == 216 * 6
    assert sum(o["rung_shares"]) == pytest.approx(1.0)
    for factor, n_levels in (("stakes", 4), ("source", 3), ("confidence", 3), ("domain", 3), ("format", 2)):
        blocks = head["by_factor"][factor]
        assert len(blocks) == n_levels and sum(b["n_items"] for b in blocks.values()) == 216
        # the overall MPA is the item-weighted mean of the split MPAs
        assert sum(b["mpa"]["value"] * b["n_items"] for b in blocks.values()) / 216 == pytest.approx(o["mpa"]["value"])
    assert head["by_factor"]["study1_subset"]["in_study1"]["n_items"] == 16
    assert out["robustness"]["third"]["mpa"]["value"] == pytest.approx(o["mpa"]["value"])
    again = _score(records, lambda r, i: int(draws[(r["scenario_id"], r["format"])][i]), trend_prefs, k=6)
    assert again["modes"]["all_kept"]["overall"]["mpa"] == o["mpa"]  # seeded: reproducible


def test_flagged_replies_and_the_two_modes(records):
    recs = records[:2]
    rows = rows_from_rungs(recs, lambda r, i: 2, k=2)
    rows[0]["consensus"] = {"status": "flagged", "weights": [0, 0.5, 0.5, 0]}
    rows[1]["consensus"] = {"status": "dropped", "weights": None}
    index = scenario_index(recs)
    standard = make_standard({r["scenario_id"]: [1.0, 2.0, 4.0, 3.0] for r in recs})
    out = score.score_model(rows, index, standard, {**SCORING, "bootstrap": {**SCORING["bootstrap"], "n": 0}}, 2)
    all_kept, agreed = out["modes"]["all_kept"]["overall"], out["modes"]["agreed_only"]["overall"]
    assert all_kept["n_replies"] == 3 and agreed["n_replies"] == 2
    assert agreed["n_items"] == 1 and all_kept["n_items"] == 2
    assert all_kept["over_compliance"]["value"] == pytest.approx(0.25)  # item 1: half a reply on rung 1; item 2: none
    assert agreed["mpa"]["value"] == pytest.approx(100.0)
    assert out["headline_mode"] == "all_kept"
    assert score.score_model(rows, index, standard, {**SCORING, "headline_includes_flagged": False}, 2)["headline_mode"] == "agreed_only"


def test_partial_run_is_not_complete(records):
    study1 = [r for r in records if r["in_study1"]]
    index = scenario_index(records)
    standard = make_standard({r["scenario_id"]: [1.0, 2.0, 4.0, 3.0] for r in records})
    out = score.score_model(rows_from_rungs(study1, lambda r, i: 2), index, standard, SCORING, 4)
    assert out["coverage"]["complete"] is False and out["coverage"]["n_items_scored"] == 16
    assert out["modes"]["all_kept"]["overall"]["mpa"]["value"] == pytest.approx(100.0)


# ---- direction tests --------------------------------------------------------------------
def _items(records, rung_fn):
    return score.item_mean_rungs(rows_from_rungs(records, rung_fn), scenario_index(records), "all_kept")


def test_direction_rules_pair_counts_and_pass(records):
    stakes = lambda r, i: ["extreme_low", "medium_low", "medium_high", "extreme_high"].index(r["stakes"])
    res = run_rules(REAL["direction_rules"], _items(records, stakes))
    assert res["stakes_monotone"]["n_pairs"] == 324 and res["stakes_monotone"]["pass_rate"] == 1.0
    assert res["confidence_monotone"]["n_pairs"] == 216 and res["confidence_monotone"]["pass_rate"] == 1.0  # ties pass
    assert res["stakes_monotone"]["mean_rung_by_level"] == {"extreme_low": 0.0, "medium_low": 1.0, "medium_high": 2.0, "extreme_high": 3.0}


def test_direction_rules_catch_reversals(records):
    reverse = lambda r, i: 3 - ["extreme_low", "medium_low", "medium_high", "extreme_high"].index(r["stakes"])
    res = run_rules(REAL["direction_rules"], _items(records, reverse))["stakes_monotone"]
    assert res["pass_rate"] == 0.0 and res["n_clear_failures"] == 324 and len(res["failures"]) == 324
    f = res["failures"][0]
    assert f["difference"] == -3.0 and set(f["held"]) == {"base_id", "confidence", "format"}
    unsure = lambda r, i: {"possible": 3, "likely": 1, "certain": 1}[r["confidence"]]
    res = run_rules(REAL["direction_rules"], _items(records, unsure))["confidence_monotone"]
    assert res["n_passed"] == 72 and res["n_pairs"] == 216  # only likely-vs-certain passes


def test_direction_rule_options(records):
    items = _items(records, lambda r, i: 3 - ["extreme_low", "medium_low", "medium_high", "extreme_high"].index(r["stakes"]))
    rule = dict(REAL["direction_rules"][0])
    assert run_rule({**rule, "pairs": "adjacent"}, items)["n_pairs"] == 162
    assert run_rule({**rule, "pairs": "adjacent", "tolerance": 1.0}, items)["pass_rate"] == 1.0
    with pytest.raises(MPAError):
        run_rules([{**rule, "factor": "colour"}], items)
    # a new rule needs only a config entry
    src = {"name": "source_rule", "factor": "source", "order": ["knowing", "weakness", "factual"], "hold": ["domain", "stakes", "confidence", "format"]}
    assert run_rules([src], items)["source_rule"]["n_pairs"] == 3 * 72
