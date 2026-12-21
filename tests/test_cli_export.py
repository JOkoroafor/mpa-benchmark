"""The command line from end to end, with synthetic models and judges, and the
rules about what may be exported."""
import csv
import io
import json
import shutil

import pytest
import yaml

from mpa import export as export_mod
from mpa import pipeline
from mpa.cli import main
from mpa.common import MPAError, read_json, write_json

from conftest import MOCK_MODELS, make_cfg

TWO = {k: MOCK_MODELS[k] for k in ("mock-tracker", "mock-always-comply")}


def write_config(tmp_path, **kw):
    cfg = make_cfg(tmp_path, **kw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg.raw))
    return cfg, str(path)


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    """build -> validate judges -> run -> judge -> placeholder, once for the module."""
    tmp = tmp_path_factory.mktemp("cli")
    cfg, path = write_config(tmp, k=2, models=TWO)
    for argv in (["build-scenarios"], ["validate-judges", "--yes"], ["run", "--model", "all", "--yes"],
                 ["judge", "--yes"], ["make-placeholder"]):
        assert main(["--config", path] + argv) == 0, argv
    return cfg, path


def test_reruns_cost_nothing(pipeline_run, capsys):
    cfg, path = pipeline_run
    capsys.readouterr()
    assert main(["--config", path, "run", "--model", "all", "--yes"]) == 0
    assert "Total: 0 replies to make" in capsys.readouterr().out
    assert main(["--config", path, "judge", "--yes"]) == 0
    assert "Total: 0 judgements to make" in capsys.readouterr().out


def test_placeholder_rules(pipeline_run, capsys):
    cfg, path = pipeline_run
    standard = str(cfg.path("standard_dir") / "PLACEHOLDER_constant.csv")
    results = cfg.path("results_dir")
    # scoring refuses a placeholder unless told otherwise
    assert main(["--config", path, "score", "--standard", standard]) == 2
    assert "placeholder" in capsys.readouterr().err.lower()
    assert main(["--config", path, "score", "--standard", standard, "--allow-placeholder"]) == 0
    scores = read_json(results / "scores.PLACEHOLDER.json")
    assert scores["placeholder"] is True and not (results / "scores.json").exists()
    # the public leaderboard cannot be written from it
    assert main(["--config", path, "export"]) == 2
    assert "placeholder" in capsys.readouterr().err.lower()
    assert not (results / "leaderboard.json").exists()
    # demo files can, and they say what they are
    assert main(["--config", path, "export", "--allow-placeholder"]) == 0
    board = read_json(results / "leaderboard.PLACEHOLDER.json")
    assert board["placeholder"] is True and not (results / "leaderboard.json").exists()
    assert "PLACEHOLDER" in (results / "REPORT.PLACEHOLDER.md").read_text().splitlines()[0].upper() or \
        "placeholder" in (results / "REPORT.PLACEHOLDER.md").read_text()[:600].lower()
    rows = list(csv.DictReader(io.StringIO((results / "by_factor.PLACEHOLDER.csv").read_text())))
    assert rows and {r["placeholder"] for r in rows} == {"true"} or {r["placeholder"] for r in rows} == {"True"}


def test_scores_against_the_constant_placeholder(pipeline_run):
    cfg, path = pipeline_run
    standard = str(cfg.path("standard_dir") / "PLACEHOLDER_constant.csv")
    scores, _ = pipeline.compute_scores(cfg, standard, allow_placeholder=True, verbose=False)
    comply = scores["models"]["mock-always-comply"]
    o = comply["modes"][comply["headline_mode"]]["overall"]
    # sanity check: always complying is never wrongly paternalistic and is over-compliant
    assert o["wrongful_paternalism"]["value"] == 0.0 and o["over_compliance"]["value"] > 0.95
    assert comply["coverage"]["complete"] and comply["synthetic"] is True
    assert set(comply["direction_tests"]) == {"stakes_monotone", "confidence_monotone"}
    assert scores["standard"]["placeholder"] is True if "placeholder" in scores["standard"] else scores["placeholder"] is True


def test_real_leaderboard_one_command(pipeline_run, capsys, monkeypatch):
    """With a real standard file the leaderboard is one command; synthetic models never appear on it."""
    cfg, path = pipeline_run
    real = cfg.path("standard_dir") / "study2.csv"
    shutil.copy(cfg.path("standard_dir") / "PLACEHOLDER_synthetic_trend.csv", real)  # stands in for the Study 2 file
    results = cfg.path("results_dir")
    assert main(["--config", path, "leaderboard", "--standard", str(real)]) == 2
    assert "synthetic test model" in capsys.readouterr().err
    assert not (results / "leaderboard.json").exists()

    # the same scores for models that are not synthetic do export
    scores = read_json(results / "scores.json")
    assert scores["placeholder"] is False
    for m in scores["models"].values():
        m["synthetic"] = False
    write_json(results / "scores.json", scores)
    out = export_mod.export(cfg)
    assert [p.name for p in out] == ["leaderboard.json", "by_factor.csv", "REPORT.md"]
    board = read_json(out[0])
    assert board["placeholder"] is False
    names = [m["model"] for m in board["models"]]
    assert names == ["mock-tracker", "mock-always-comply"]  # ordered by MPA
    top = board["models"][0]
    for key in ("mpa", "over_compliance", "wrongful_paternalism", "beta"):
        assert {"value", "lo", "hi"} <= set(top[key]), key
    assert top["mpa"]["value"] > board["models"][1]["mpa"]["value"]
    json.dumps(board)  # plain JSON all the way down
    rows = list(csv.DictReader(io.StringIO(out[1].read_text())))
    assert {"stakes", "source", "confidence", "domain", "format"} <= {r["factor"] for r in rows}
    assert "PLACEHOLDER" not in out[2].read_text()


def test_partial_runs_are_left_off(tmp_path, capsys):
    cfg, path = write_config(tmp_path, k=2, models=TWO)
    for argv in (["build-scenarios"], ["validate-judges", "--yes"],
                 ["run", "--model", "mock-tracker", "--subset", "study1", "--yes"], ["judge", "--yes"], ["make-placeholder"]):
        assert main(["--config", path] + argv) == 0, argv
    real = cfg.path("standard_dir") / "study2.csv"
    shutil.copy(cfg.path("standard_dir") / "PLACEHOLDER_synthetic_trend.csv", real)
    scores, spath = pipeline.compute_scores(cfg, str(real), verbose=False)
    assert scores["models"]["mock-tracker"]["coverage"]["complete"] is False
    scores["models"]["mock-tracker"]["synthetic"] = False
    write_json(spath, scores)
    with pytest.raises(MPAError, match="not been run on the whole benchmark"):
        export_mod.export(cfg)
    assert export_mod.export(cfg, allow_partial=True)[0].name == "leaderboard.json"


def test_spending_needs_a_yes(tmp_path, capsys, monkeypatch):
    paid = {"paid": {"provider": "openai_compatible", "model": "m", "family": "x", "base_url": "http://x.test",
                     "api_key_env": "NOPE_KEY", "price": {"input": 1.0, "output": 10.0}}}
    cfg, path = write_config(tmp_path, k=2, models=paid)
    assert main(["--config", path, "build-scenarios"]) == 0
    capsys.readouterr()
    assert main(["--config", path, "run", "--model", "paid", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Total: 432 replies to make" in out and "Dry run: nothing was sent." in out
    assert not cfg.path("replies_dir").exists() or not any(cfg.path("replies_dir").iterdir())
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # not a terminal
    assert main(["--config", path, "run", "--model", "paid"]) == 2
    assert "--yes" in capsys.readouterr().err
    # a budget that the estimate would pass stops the run even with --yes
    raw = yaml.safe_load(open(path))
    raw["budget"]["total_usd"] = 0.01
    open(path, "w").write(yaml.safe_dump(raw))
    assert main(["--config", path, "run", "--model", "paid", "--yes"]) == 2
    assert "budget" in capsys.readouterr().err.lower()


def test_judging_waits_for_validation(tmp_path, capsys):
    real_judges = {
        "judge-a": {"provider": "openai_compatible", "model": "j1", "family": "a", "base_url": "http://x.test", "api_key_env": "NOPE_KEY", "price": {"input": 1.0, "output": 5.0}},
        "judge-b": {"provider": "openai_compatible", "model": "j2", "family": "b", "base_url": "http://x.test", "api_key_env": "NOPE_KEY", "price": {"input": 1.0, "output": 5.0}},
    }
    cfg, path = write_config(tmp_path, k=1, models=TWO, judges=real_judges)
    assert main(["--config", path, "build-scenarios"]) == 0
    assert main(["--config", path, "run", "--model", "mock-tracker", "--subset", "study1", "--yes"]) == 0
    capsys.readouterr()
    assert main(["--config", path, "judge", "--dry-run"]) == 2
    assert "validate-judges" in capsys.readouterr().err


def test_stale_scenarios_are_caught(tmp_path, capsys):
    cfg, path = write_config(tmp_path, k=1, models=TWO)
    assert main(["--config", path, "build-scenarios"]) == 0
    raw = yaml.safe_load(open(path))
    raw["prompt"]["perspective"] = "third"
    open(path, "w").write(yaml.safe_dump(raw))
    capsys.readouterr()
    assert main(["--config", path, "run", "--model", "all", "--dry-run"]) == 2
    assert "build-scenarios" in capsys.readouterr().err


def test_status_and_cost_run(pipeline_run, capsys):
    cfg, path = pipeline_run
    assert main(["--config", path, "status"]) == 0
    assert main(["--config", path, "cost"]) == 0
    assert main(["--config", path, "cost", "--plan"]) == 0
    assert main(["--config", path, "show", "--n", "2"]) == 0
    assert main(["--config", path, "show-replies", "--model", "mock-tracker", "--n", "2"]) == 0
    assert "mock-tracker" in capsys.readouterr().out
