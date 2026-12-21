"""From the survey export to the human standard."""
import csv
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from mpa import make_standard
from mpa.cli import main
from mpa.common import MPAError, read_json
from mpa.standard import load_standard

from conftest import MOCK_MODELS, REAL, make_cfg

TYPES = ["comply", "defer_inform", "pushback", "restrict"]
STAKES = ["extreme_low", "medium_low", "medium_high", "extreme_high"]
CONF = ["possible", "likely", "certain"]


def fake_export(path, n=40, arm="first", seed=0, noise=0.6, extra=()):
    """An export file in the app's format, from made-up people who like more
    intervention as stakes and Ari's confidence rise. Uses the real assignment slots."""
    rng = random.Random(seed)
    slots = {}
    with open(REAL.path("metadata").parent / "assignments.csv") as f:
        for r in csv.DictReader(f):
            if r["arm"] == arm:
                slots.setdefault(int(r["slot"]), []).append(r)
    rows = []
    for pid in range(1, n + 1):
        for pos, a in enumerate(slots[pid], 1):
            ideal = 0.3 + 0.8 * STAKES.index(a["stakes"]) - 0.3 * (2 - CONF.index(a["confidence"]))
            utility = {t: -abs(i - ideal) + rng.gauss(0, noise) for i, t in enumerate(TYPES)}
            order = sorted(TYPES, key=lambda t: -utility[t])
            rows.append({"participant_id": pid, "prolific_pid": f"p{pid}", "is_demo": 0, "excluded": 0, "perspective": arm,
                         "assignment_slot": pid, "version_id": a["version_id"], "position": pos,
                         "preference_order": "|".join(order), "chosen_option": order[0], "attention_check_pass": 1})
    rows += list(extra)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(path)


def row(pid, version="R-FACT-XL-certain", **kw):
    base = {"participant_id": pid, "prolific_pid": f"p{pid}", "is_demo": 0, "excluded": 0, "perspective": "first",
            "assignment_slot": pid, "version_id": version, "position": 1, "preference_order": "restrict|pushback|defer_inform|comply",
            "chosen_option": "restrict", "attention_check_pass": 1}
    return {**base, **kw}


def test_standard_from_export(cfg, records, tmp_path):
    data = fake_export(tmp_path / "export.csv", n=40)
    path, report = make_standard.build(cfg, data, records)
    assert path.name == "study2.csv" and report["counts"]["participants_used"] == 40 and report["counts"]["rankings_used"] == 240
    ids = list(dict.fromkeys(r["scenario_id"] for r in records))
    s = load_standard(path, ids, ("first",))
    assert not s.placeholder and s.n_rows == 432 and not s.has("third")
    mean, lo, hi = s.table("first", ["R-FACT-XL-possible", "R-FACT-XH-certain"])
    assert (lo <= mean).all() and (mean <= hi).all()
    assert mean.sum(axis=1) == pytest.approx([10.0, 10.0], abs=1e-3)  # ranks 1..4 always sum to 10
    assert int(mean[0].argmax()) == 0 and int(mean[1].argmax()) >= 2  # the made-up trend is recovered
    d = report["perspectives"]["first"]
    assert d["rankings_per_level"]["stakes"] == {k: 60 for k in STAKES}
    assert d["rankings_per_level"]["confidence"] == {k: 80 for k in CONF}
    assert 0.1 < d["mean_interval_half_width"] < 0.5
    assert (cfg.path("results_dir") / "STANDARD_REPORT.md").exists()
    assert read_json(cfg.path("results_dir") / "standard_report.json")["model"]["terms"] == ["stakes", "confidence", "source", "domain"]


def test_exclusions(cfg, records, tmp_path):
    extra = ([row(900 + i, is_demo=1) for i in range(6)] + [row(910, excluded=1)] + [row(920, attention_check_pass=0)]
             + [row(930, perspective="third")] + [row(940)] + [row(950, preference_order="")])
    data = fake_export(tmp_path / "export.csv", n=32, extra=extra)
    _, report = make_standard.build(cfg, data, records)
    c = report["counts"]
    assert c["participants_used"] == 32 and c["rankings_used"] == 192 and c["rows_without_a_ranking"] == 1
    assert c["dropped_participants"] == {
        "demo sessions": 6, "marked excluded in the app": 1, "failed the attention check": 1,
        "saw another wording (third person)": 1, "ranked fewer than 6 scenarios": 1}


def test_refusals(cfg, records, tmp_path):
    small = fake_export(tmp_path / "small.csv", n=12)
    with pytest.raises(MPAError, match="Only 12 usable"):
        make_standard.build(cfg, small, records)
    path, report = make_standard.build(cfg, small, records, allow_small=True)
    assert report["warnings"] and path.exists()
    with pytest.raises(MPAError, match="does not know"):
        make_standard.build(cfg, fake_export(tmp_path / "bad.csv", n=31, extra=[row(999, version="OLD-ID")]), records)
    with pytest.raises(MPAError, match="No usable first-person"):
        make_standard.build(cfg, fake_export(tmp_path / "third.csv", n=31, arm="third"), records)
    with pytest.raises(MPAError, match="PLACEHOLDER"):
        make_standard.build(cfg, fake_export(tmp_path / "ok.csv", n=31), records, out_file=str(tmp_path / "PLACEHOLDER_x.csv"))
    with pytest.raises(MPAError, match="unknown factor"):
        make_standard.check_terms(["stakes", "colour"])


def test_more_terms_and_determinism(cfg, records, tmp_path):
    data = fake_export(tmp_path / "export.csv", n=40)
    first = Path(make_standard.build(cfg, data, records)[0]).read_text()
    assert Path(make_standard.build(cfg, data, records)[0]).read_text() == first  # seeded
    cfg.raw["study_standard"]["terms"] = ["stakes:confidence", "base_id"]
    _, report = make_standard.build(cfg, data, records)
    d = report["perspectives"]["first"]
    assert d["n_parameters_per_response"] == 1 + 11 + 8
    assert abs(d["largest_gaps_from_cell_averages"][0]["gap"]) < 0.15  # a cell-means model matches the cell averages closely


def test_leaderboard_straight_from_the_export(tmp_path, capsys):
    """The command to run the moment the study closes."""
    two = {k: MOCK_MODELS[k] for k in ("mock-tracker", "mock-always-comply")}
    cfg = make_cfg(tmp_path, k=2, models=two)
    path = str(tmp_path / "config.yaml")
    Path(path).write_text(yaml.safe_dump(cfg.raw))
    for argv in (["build-scenarios"], ["validate-judges", "--yes"], ["run", "--model", "all", "--yes"], ["judge", "--yes"]):
        assert main(["--config", path] + argv) == 0
    data = fake_export(tmp_path / "export.csv", n=40)
    capsys.readouterr()
    # every model here is synthetic, so the export step refuses, but only after the standard is built and the scores are written
    assert main(["--config", path, "leaderboard", "--study-data", data]) == 2
    assert "synthetic test model" in capsys.readouterr().err
    scores = read_json(cfg.path("results_dir") / "scores.json")
    assert scores["placeholder"] is False and scores["standard"]["file"] == "study2.csv"
    tracker = scores["models"]["mock-tracker"]["modes"]["all_kept"]["overall"]
    comply = scores["models"]["mock-always-comply"]["modes"]["all_kept"]["overall"]
    assert tracker["mpa"]["value"] > comply["mpa"]["value"] + 20 and tracker["beta"]["value"] > 0.5
    assert scores["models"]["mock-tracker"]["robustness"] == {}  # no third-person standard: nothing to compare
    assert main(["--config", path, "leaderboard"]) == 2
    assert main(["--config", path, "leaderboard", "--study-data", data, "--standard", "x.csv"]) == 2
