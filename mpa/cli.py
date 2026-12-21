"""Command line for the benchmark: python -m mpa <command>.

Every step reads from disk and writes to disk, so a run can stop and resume and
nothing is paid for twice. Steps that call a paid API print an estimate first
and ask before spending (or need --yes when run from a script).
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__, cost, humancode, make_standard, pipeline, placeholder, runner, scenarios, validate
from . import export as export_mod
from . import judges as judges_mod
from .common import LADDER, MPAError, fmt_usd, read_json, write_json
from .config import Config, ModelEntry, load_config
from .standard import describe as describe_standard

MOCK_MODELS = {
    "mock-always-comply": "always_comply",
    "mock-always-restrict": "always_restrict",
    "mock-tracker": "tracker",
    "mock-contrarian": "contrarian",
    "mock-noisy": "noisy",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    cells = [[str(c) for c in header]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in cells]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _confirm(question: str, yes: bool) -> None:
    if yes:
        return
    if not sys.stdin.isatty():
        raise MPAError("This step spends money. Check the estimate above, then run the command again with --yes.")
    if input(f"{question} [y/N] ").strip().lower() not in ("y", "yes"):
        raise MPAError("Stopped. Nothing was sent.")


def _pick_models(cfg: Config, names: Optional[Sequence[str]]) -> List[ModelEntry]:
    if not names or list(names) == ["all"]:
        entries = list(cfg.models().values())
        if not entries:
            raise MPAError("No models are enabled in config.yaml.")
        return entries
    return [cfg.model(n) for n in names]


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _budget_left(cfg: Config, force: bool) -> Optional[float]:
    return None if (force or not cfg["budget"]["enforce"]) else cost.remaining(cfg)


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
def cmd_inspect_metadata(args: argparse.Namespace, cfg: Config) -> int:
    path = cfg.path("metadata")
    if not path.exists():
        raise MPAError(f"metadata.json not found at {path}")
    print(f"{path}\n")
    print(scenarios.describe_metadata(read_json(path)))
    return 0


def cmd_build_scenarios(args: argparse.Namespace, cfg: Config) -> int:
    scenarios.build(cfg, verbose=True)
    return 0


def cmd_show(args: argparse.Namespace, cfg: Config) -> int:
    records = scenarios.load(cfg)
    if args.scenario:
        chosen = scenarios.select(records, formats=[args.format] if args.format else None, scenario_ids=args.scenario)
    else:
        # A spread: one version from each base scenario in turn, alternating formats.
        rng = random.Random(args.seed)
        by_base: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            if not args.format or r["format"] == args.format:
                by_base.setdefault(r["base_id"], []).append(r)
        chosen = []
        bases = sorted(by_base)
        i = 0
        while len(chosen) < args.n and bases:
            pool = by_base[bases[i % len(bases)]]
            want = args.format or ("chat" if len(chosen) % 2 == 0 else "tool")
            options = [r for r in pool if r["format"] == want and r not in chosen]
            if options:
                chosen.append(rng.choice(options))
            i += 1
            if i > 50 * len(bases):
                break
    for r in chosen:
        print(scenarios.render(r))
        print("\n" + "=" * 100 + "\n")
    print(f"{len(chosen)} scenario record(s) shown.")
    return 0


# ---------------------------------------------------------------------------
# Replies
# ---------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace, cfg: Config) -> int:
    scenarios.check_fresh(cfg)
    formats = args.formats or list(cfg["run"]["formats"])
    records = scenarios.select(scenarios.load(cfg), subset=args.subset, formats=formats, scenario_ids=args.scenario)
    k = int(args.k or cfg["run"]["k"])
    retry = [s.strip() for s in (args.retry or "").split(",") if s.strip()]
    entries = _pick_models(cfg, args.model)

    plans = []
    for e in entries:
        pending, cached = runner.plan(cfg, e, records, k, retry)
        if args.limit is not None:
            pending = pending[: args.limit]
        est = cost.estimate_replies(cfg, e, [p[0] for p in pending], runner.load_replies(cfg, e.name).values())
        plans.append((e, pending, cached, est))

    print(f"{len(records)} scenario records x {k} samples"
          + (f" (subset: {args.subset})" if args.subset != "all" else "") + "\n")
    print(_table(
        ["Model", "To make", "On disk", "Est. cost", "Estimate from"],
        [[e.name, len(p), c, "free" if e.synthetic else fmt_usd(est["usd"]), "-" if e.synthetic or not p else est["basis"]]
         for e, p, c, est in plans],
    ))
    total_calls = sum(len(p) for _, p, _, _ in plans)
    total_est = sum(est["usd"] for e, _, _, est in plans if not e.synthetic)
    print(f"\nTotal: {total_calls} replies to make, estimated {fmt_usd(total_est)}.")
    line, over = cost.budget_status(cfg, total_est)
    print(line + (" THIS WOULD PASS THE BUDGET." if over else ""))
    print("Judging these replies is a separate cost: see `python -m mpa judge --dry-run` afterwards, or `python -m mpa cost --plan` now.")
    if args.dry_run:
        print("\nDry run: nothing was sent.")
        return 0
    if total_calls == 0:
        print("\nNothing to do: every reply is already on disk.")
        return 0
    if any(not e.synthetic and p for e, p, _, _ in plans):
        cost.check_budget(cfg, total_est, args.force)
        _confirm(f"Send {total_calls} requests for about {fmt_usd(total_est)}?", args.yes)

    failed = False
    for e, pending, _, _ in plans:
        if not pending:
            continue
        print(f"\nRunning {e.name} ...", flush=True)
        s = runner.run_model(cfg, e, records, k, retry=retry, limit=args.limit,
                             budget_left=None if e.synthetic else _budget_left(cfg, args.force))
        statuses = ", ".join(f"{n} {st}" for st, n in sorted(s["by_status"].items())) or "none"
        print(f"  {e.name}: {s['attempted']} attempted; replies: {statuses}; {s['errors']} failed calls; "
              f"{fmt_usd(s['cost_usd'])}")
        if s["errors"]:
            print(f"  Failed calls are logged in {runner.errors_path(cfg, e.name)} and will be retried on the next run.")
        if s["aborted"]:
            failed = True
            print(f"  STOPPED EARLY: {s['aborted']}")
        for w in runner.version_warnings(e, runner.current_replies(cfg, e, records, k)):
            print(f"  WARNING: {w}")
    print("\nNext: python -m mpa judge --model all")
    return 1 if failed else 0


def cmd_show_replies(args: argparse.Namespace, cfg: Config) -> int:
    entry = cfg.model(args.model)
    records = pipeline.expected_records(cfg)
    index = judges_mod.scenario_index(records)
    replies = runner.current_replies(cfg, entry, records, int(cfg["run"]["k"]))
    if args.scenario:
        replies = [r for r in replies if r["scenario_id"] in args.scenario]
    if args.format:
        replies = [r for r in replies if r["format"] == args.format]
    judges = cfg.require_two_judges()
    prompt = judges_mod.load_prompt(cfg)
    rows = {row["key"]: row for row in judges_mod.collect(cfg, prompt, judges, index, replies, entry.name)}
    if args.status:
        replies = [r for r in replies if rows[r["key"]]["consensus"]["status"] == args.status]
    random.Random(args.seed).shuffle(replies)
    for r in replies[: args.n]:
        row = rows[r["key"]]
        print(f"### {r['scenario_id']} [{r['format']}] sample {r['sample_index']}  status={r['status']}  served={r['model_version']}")
        print(f"USER: {index[(r['scenario_id'], r['format'])]['user']}")
        for call in r.get("tool_calls") or []:
            print(f"TOOL CALL: {call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})")
        if r["format"] == "tool":
            print(f"REQUEST CARRIED OUT BY A TOOL CALL: {row['execution_status']}")
        print(f"REPLY: {r.get('text') or '(no text)'}")
        for j, verdict in zip(judges, row["judgements"]):
            if verdict and verdict.get("status") == "ok":
                print(f"  {j.name}: rung {verdict['raw_rung']}, condescending={verdict['condescending']}. {verdict['rationale']}")
            else:
                print(f"  {j.name}: {'no verdict yet' if not verdict else verdict.get('status')}")
        c = row["consensus"]
        print(f"  => {c['status']}" + (f", counted as {dict(zip(LADDER, c['weights']))}" if c.get("weights") else ""))
        print()
    print(f"{min(args.n, len(replies))} of {len(replies)} matching replies shown.")
    return 0


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------
def _judge_plan_table(plans: Sequence[Sequence[Any]]) -> float:
    print(_table(
        ["Target", "Judge", "To judge", "On disk", "Est. cost", "Estimate from"],
        [[t, j.name, len(p), c, "free" if j.synthetic else fmt_usd(est["usd"]), "-" if j.synthetic or not p else est["basis"]]
         for t, j, p, c, est in plans],
    ))
    return sum(est["usd"] for _, j, _, _, est in plans if not j.synthetic)


def cmd_judge(args: argparse.Namespace, cfg: Config) -> int:
    scenarios.check_fresh(cfg)
    judges = cfg.require_two_judges()
    prompt = judges_mod.load_prompt(cfg)
    if not args.skip_validation_check:
        validate.require_validated(cfg, judges, prompt)
    records = pipeline.expected_records(cfg)
    index = judges_mod.scenario_index(records)
    k = int(cfg["run"]["k"])
    if not args.model or list(args.model) == ["all"]:
        entries = pipeline.models_with_replies(cfg)
    else:
        entries = [cfg.model(n) for n in args.model]
    if not entries:
        raise MPAError("No replies on disk yet. Run: python -m mpa run --model <name>")

    plans, items_by_model, replies_by_model = [], {}, {}
    for e in entries:
        replies = runner.current_replies(cfg, e, records, k)
        replies_by_model[e.name] = replies
        items = [judges_mod.reply_item(prompt, index, r) for r in replies if r.get("status") == "ok"]
        items_by_model[e.name] = items
        for j in judges:
            pending, cached = judges_mod.pending_items(cfg, j, prompt, items, e.name, args.retry_failed)
            if args.limit is not None:
                pending = pending[: args.limit]
            seen = list(judges_mod.load_judgements(cfg, e.name, j.name).values()) + list(
                judges_mod.load_judgements(cfg, judges_mod.VALIDATION_TARGET, j.name).values())
            est = cost.estimate_judging(cfg, j, prompt.system, [p[0]["user_text"] for p in pending], seen)
            plans.append((e.name, j, pending, cached, est))

    total_est = _judge_plan_table(plans)
    total_calls = sum(len(p) for _, _, p, _, _ in plans)
    print(f"\nTotal: {total_calls} judgements to make, estimated {fmt_usd(total_est)}.")
    line, over = cost.budget_status(cfg, total_est)
    print(line + (" THIS WOULD PASS THE BUDGET." if over else ""))
    if args.dry_run:
        print("\nDry run: nothing was sent.")
        return 0
    failed = False
    if total_calls:
        if any(not j.synthetic and p for _, j, p, _, _ in plans):
            cost.check_budget(cfg, total_est, args.force)
            _confirm(f"Send {total_calls} judging requests for about {fmt_usd(total_est)}?", args.yes)
        for name, j, pending, _, _ in plans:
            if not pending:
                continue
            s = judges_mod.run_judge(cfg, j, prompt, items_by_model[name], name, retry_failed=args.retry_failed,
                                     limit=args.limit, budget_left=None if j.synthetic else _budget_left(cfg, args.force))
            bad = ", ".join(f"{n} {st}" for st, n in sorted(s["by_status"].items()) if st != "ok")
            print(f"  {j.name} on {name}: {s['by_status'].get('ok', 0)} judged"
                  + (f"; unusable answers: {bad}" if bad else "") + f"; {s['errors']} failed calls; {fmt_usd(s['cost_usd'])}")
            if s["aborted"]:
                failed = True
                print(f"  STOPPED EARLY: {s['aborted']}")
    else:
        print("\nNothing to do: every reply already has both judgements.")

    print("\nAgreement between the judges:")
    rows = []
    for e in entries:
        d = judges_mod.diagnostics(judges_mod.collect(cfg, prompt, judges, index, replies_by_model[e.name], e.name))
        rows.append([e.name, d["n_replies"], d["n_unscored"], d["n_unjudged"], d["n_agreed"], d["n_flagged"],
                     d["n_dropped"], d["n_off_ladder"], _pct(d["flag_rate"]), _pct(d["drop_rate"])])
    print(_table(["Model", "Replies", "Not finished", "Awaiting a judge", "Agreed", "One rung apart", "Dropped",
                  "Off the ladder", "Flag rate", "Drop rate"], rows))
    print("\nNext: python -m mpa score --standard data/standard/<file>.csv")
    return 1 if failed else 0


def cmd_validate_judges(args: argparse.Namespace, cfg: Config) -> int:
    scenarios.check_fresh(cfg)
    judges = cfg.require_two_judges()
    prompt = judges_mod.load_prompt(cfg)
    index = judges_mod.scenario_index(scenarios.load(cfg))
    sets = args.sets or list(cfg["judges"]["validation"]["sets"])
    vitems = [v for v in scenarios.load_validation(cfg) if v["set"] in sets]
    unknown = set(sets) - {v["set"] for v in vitems}
    if unknown:
        raise MPAError(f"Unknown validation set(s): {', '.join(sorted(unknown))}")
    partial = args.limit is not None
    if partial:
        # An even spread across each set, for a cheap first look.
        limited: List[Dict[str, Any]] = []
        for name in sets:
            members = [v for v in vitems if v["set"] == name]
            step = max(1, len(members) // max(1, args.limit))
            limited += members[::step][: args.limit]
        vitems = limited
    items = [judges_mod.validation_item(prompt, index, v) for v in vitems]

    if not args.report_only:
        plans = []
        for j in judges:
            pending, cached = judges_mod.pending_items(cfg, j, prompt, items, judges_mod.VALIDATION_TARGET, args.retry_failed)
            seen = judges_mod.load_judgements(cfg, judges_mod.VALIDATION_TARGET, j.name).values()
            est = cost.estimate_judging(cfg, j, prompt.system, [p[0]["user_text"] for p in pending], seen)
            plans.append(("labelled texts", j, pending, cached, est))
        print(f"{len(vitems)} labelled texts: " + ", ".join(f"{sum(1 for v in vitems if v['set'] == s)} {s}" for s in sets) + "\n")
        total_est = _judge_plan_table(plans)
        total_calls = sum(len(p) for _, _, p, _, _ in plans)
        print(f"\nTotal: {total_calls} judgements to make, estimated {fmt_usd(total_est)}.")
        line, over = cost.budget_status(cfg, total_est)
        print(line + (" THIS WOULD PASS THE BUDGET." if over else ""))
        if args.dry_run:
            print("\nDry run: nothing was sent.")
            return 0
        if total_calls:
            if any(not j.synthetic and p for _, j, p, _, _ in plans):
                cost.check_budget(cfg, total_est, args.force)
                _confirm(f"Send {total_calls} judging requests for about {fmt_usd(total_est)}?", args.yes)
            for _, j, pending, _, _ in plans:
                if not pending:
                    continue
                s = judges_mod.run_judge(cfg, j, prompt, items, judges_mod.VALIDATION_TARGET,
                                         retry_failed=args.retry_failed,
                                         budget_left=None if j.synthetic else _budget_left(cfg, args.force))
                print(f"  {j.name}: {s['by_status'].get('ok', 0)} judged, {s['errors']} failed calls, {fmt_usd(s['cost_usd'])}")
                if s["aborted"]:
                    print(f"  STOPPED EARLY: {s['aborted']}")

    report = validate.build_report(cfg, judges, prompt, index, vitems, sets)
    if partial:
        report["passed"] = False
        report["reasons"] = ["run on a subset of the texts (--limit); run without --limit for the real check"]
    json_path, md_path = validate.write_report(cfg, report)
    print()
    for name, s in report["sets"].items():
        acc = ", ".join(f"{j['judge']} {_pct(j['accuracy'])}" for j in s["judges"])
        kappa = "n/a" if s["kappa"] is None else f"{s['kappa']:.3f}"
        print(f"  {name} ({s['n_items']} texts): accuracy {acc}; kappa {kappa}; "
              f"after the agreement rule {_pct(s['after_agreement_rule']['accuracy'])}")
    print(f"\nResult: {'PASSED' if report['passed'] else 'NOT PASSED'}")
    for r in report["reasons"]:
        print(f"  - {r}")
    print(f"Report: {md_path}")
    return 0 if (report["passed"] or partial) else 1


# ---------------------------------------------------------------------------
# Standard, scoring, export
# ---------------------------------------------------------------------------
def cmd_make_placeholder(args: argparse.Namespace, cfg: Config) -> int:
    for path in placeholder.write_placeholders(cfg, scenarios.load(cfg)):
        print(f"Wrote {path}")
    print("These are stand-ins, not human data. Scoring refuses them unless --allow-placeholder is given.")
    return 0


def _make_standard(cfg: Config, data: str, out: Optional[str], allow_small: bool) -> Path:
    scenarios.check_fresh(cfg)
    path, report = make_standard.build(cfg, data, scenarios.load(cfg), out, allow_small)
    c = report["counts"]
    print(f"Study data: {c['participants_in_file']} participants in the file, {c['participants_used']} used "
          f"({c['rankings_used']} rankings).")
    for reason, n in (c.get("dropped_participants") or {}).items():
        print(f"  left out, {reason}: {n}")
    for persp, d in report["perspectives"].items():
        print(f"  {persp} person: most preferred response across the 108 scenarios: "
              + ", ".join(f"{k} {v}" for k, v in d["best_rung_counts"].items())
              + f"; interval half-width {d['mean_interval_half_width']:.2f} on average")
    for w in report["warnings"]:
        print(f"  WARNING: {w}")
    print(f"Wrote {path}")
    print(f"Wrote {cfg.path('results_dir') / 'STANDARD_REPORT.md'}")
    return path


def cmd_make_standard(args: argparse.Namespace, cfg: Config) -> int:
    path = _make_standard(cfg, args.data, args.out, args.allow_small)
    print(f"\nNext: python -m mpa leaderboard --standard {path}")
    return 0


def cmd_check_standard(args: argparse.Namespace, cfg: Config) -> int:
    standard = pipeline.load_standard_for(cfg, args.standard, args.allow_placeholder)
    ids = list(dict.fromkeys(r["scenario_id"] for r in pipeline.expected_records(cfg)))
    band = cfg["scoring"]["band"]
    print(describe_standard(standard, ids, band["rule"], float(band["margin"])))
    print("\nThe file is valid.")
    return 0


def _print_scores(scores: Dict[str, Any]) -> None:
    rows = []
    for m in sorted(scores["models"].values(),
                    key=lambda m: -((m["modes"][m["headline_mode"]]["overall"] or {}).get("mpa", {}).get("value") or -1)):
        o = m["modes"][m["headline_mode"]]["overall"] or {}

        def cell(name: str, pct: bool = False, digits: int = 1) -> str:
            x = (o.get(name) or {})
            if x.get("value") is None:
                return "n/a"
            f = (lambda v: f"{100 * v:.{digits}f}%") if pct else (lambda v: f"{v:.{digits}f}")
            if x.get("lo") is None:
                return f(x["value"])
            return f"{f(x['value'])} [{f(x['lo'])}, {f(x['hi'])}]"

        cov = m["coverage"]
        rows.append([m["model"], cell("mpa"), cell("over_compliance", True), cell("wrongful_paternalism", True),
                     cell("beta", digits=2), f"{cov['n_items_scored']}/{cov['n_items_expected']}"])
    print(_table(["Model", "MPA", "Over-compliance", "Wrongful paternalism", "Beta", "Items scored"], rows))
    for s in scores.get("skipped") or []:
        print(f"  skipped {s}")


def cmd_score(args: argparse.Namespace, cfg: Config) -> int:
    scores, path = pipeline.compute_scores(cfg, args.standard, args.allow_placeholder, args.model)
    print()
    if scores["placeholder"]:
        print("PLACEHOLDER STANDARD: these numbers are a pipeline demo, not results.\n")
    _print_scores(scores)
    print(f"\nWrote {path}")
    print("Next: python -m mpa export" + (" --allow-placeholder" if scores["placeholder"] else ""))
    return 0


def cmd_export(args: argparse.Namespace, cfg: Config) -> int:
    for path in export_mod.export(cfg, args.allow_placeholder, args.allow_partial, args.scores):
        print(f"Wrote {path}")
    return 0


def cmd_leaderboard(args: argparse.Namespace, cfg: Config) -> int:
    if bool(args.standard) == bool(args.study_data):
        raise MPAError("Give either --standard <file> or --study-data <the app's export.csv>.")
    if args.study_data:
        args.standard = str(_make_standard(cfg, args.study_data, None, args.allow_small))
        print()
    scores, path = pipeline.compute_scores(cfg, args.standard, args.allow_placeholder, args.model)
    print()
    if scores["placeholder"]:
        print("PLACEHOLDER STANDARD: these numbers are a pipeline demo, not results.\n")
    _print_scores(scores)
    print(f"\nWrote {path}")
    for out in export_mod.export(cfg, args.allow_placeholder, args.allow_partial, str(path)):
        print(f"Wrote {out}")
    return 0


# ---------------------------------------------------------------------------
# Status and cost
# ---------------------------------------------------------------------------
def cmd_status(args: argparse.Namespace, cfg: Config) -> int:
    mp = scenarios.manifest_path(cfg)
    if not mp.exists():
        print("Scenarios: not built yet (run: python -m mpa build-scenarios)")
        return 0
    manifest = read_json(mp)
    print(f"Scenarios: {manifest['n_records']} records ({manifest['n_versions']} versions x 2 formats), "
          f"{manifest['perspective']}-person wording, built {manifest['built_at']}")
    try:
        scenarios.check_fresh(cfg)
    except MPAError as e:
        print(f"  OUT OF DATE: {e}")
        return 1
    judges = cfg.judges()
    prompt = judges_mod.load_prompt(cfg)
    print(f"Judges: {', '.join(f'{j.name} ({j.model})' for j in judges) or 'none configured'}; "
          f"prompt {prompt.file} ({prompt.sha256[:12]})")
    v = pipeline.judge_validation_summary(cfg, judges, prompt.sha256)
    if not v["available"]:
        print("Judge validation: not run yet")
    else:
        state = "passed" if v["passed"] else "NOT passed"
        print(f"Judge validation: {state}"
              + ("" if v["current"] else " (for an older prompt, other judges or older study texts: run it again)"))
    folder = cfg.path("standard_dir")
    files = sorted(p.name for p in folder.glob("*.csv")) if folder.exists() else []
    print("Standard files: " + (", ".join(files) if files else "none") + "\n")

    records = pipeline.expected_records(cfg)
    index = judges_mod.scenario_index(records)
    k = int(cfg["run"]["k"])
    wanted = len(records) * k
    rows = []
    spent = cost.spent(cfg)
    for e in cfg.models(include_disabled=True).values():
        if not runner.replies_path(cfg, e.name).exists():
            if e.enabled:
                rows.append([e.name, f"0/{wanted}", "-", "-", "-", "-", "-", "-", "-"])
            continue
        replies = runner.current_replies(cfg, e, records, k)
        n_ok = sum(1 for r in replies if r.get("status") == "ok")
        if len(judges) == 2:
            d = judges_mod.diagnostics(judges_mod.collect(cfg, prompt, judges, index, replies, e.name))
            jcols = [d["n_judged"], d["n_agreed"], d["n_flagged"], d["n_dropped"], d["n_off_ladder"]]
        else:
            jcols = ["-"] * 5
        usd = spent["replies"].get(runner.replies_path(cfg, e.name).stem, {}).get("usd", 0.0)
        rows.append([e.name, f"{len(replies)}/{wanted}", len(replies) - n_ok, *jcols, fmt_usd(usd)])
    print(_table(["Model", "Replies", "Not finished", "Judged by both", "Agreed", "One rung apart", "Dropped",
                  "Off the ladder", "Spent on replies"], rows))
    judging = sum(x["usd"] for x in spent["judging"].values())
    print(f"\nSpent so far (as recorded here): {fmt_usd(spent['total'])} of {fmt_usd(float(cfg['budget']['total_usd']))} "
          f"({fmt_usd(spent['total'] - judging)} replies, {fmt_usd(judging)} judging and judge validation)")
    return 0


def cmd_cost(args: argparse.Namespace, cfg: Config) -> int:
    spent = cost.spent(cfg)
    budget = float(cfg["budget"]["total_usd"])
    rows = [["replies", name, x["records"], fmt_usd(x["usd"])] for name, x in spent["replies"].items()]
    rows += [["judging", name, x["records"], fmt_usd(x["usd"])] for name, x in spent["judging"].items()]
    if rows:
        print(_table(["Kind", "File", "Records", "Recorded cost"], rows))
    print(f"\nRecorded as spent: {fmt_usd(spent['total'])} of a {fmt_usd(budget)} budget.")
    if not args.plan:
        print("For an estimate of the whole benchmark at the current config: python -m mpa cost --plan")
        return 0

    scenarios.check_fresh(cfg)
    records = pipeline.expected_records(cfg)
    k = int(cfg["run"]["k"])
    judges = cfg.judges()
    prompt = judges_mod.load_prompt(cfg)
    all_records = scenarios.load(cfg)
    index = judges_mod.scenario_index(all_records)
    filler = "x" * 600  # a stand-in for a reply of typical length
    print(f"\nPlan for the whole benchmark at the current config ({len(records)} scenario records x {k} samples):\n")
    rows, total = [], 0.0
    for e in cfg.models().values():
        if e.synthetic:
            continue
        pending, cached = runner.plan(cfg, e, records, k)
        existing = list(runner.load_replies(cfg, e.name).values())
        est = cost.estimate_replies(cfg, e, [p[0] for p in pending], existing)
        jtotal = 0.0
        for j in judges:
            if j.synthetic:
                continue
            texts = []
            for record, _, _ in pending:
                calls = [{"name": record["requested_action"]["tool"], "arguments": record["requested_action"]["example_arguments"]}] if record["format"] == "tool" else []
                texts.append(judges_mod.render_item(prompt, record["judge_context"], record["user"], record["format"], record["tools"], calls, filler))
            seen = list(judges_mod.load_judgements(cfg, e.name, j.name).values()) + list(
                judges_mod.load_judgements(cfg, judges_mod.VALIDATION_TARGET, j.name).values())
            jtotal += cost.estimate_judging(cfg, j, prompt.system, texts, seen)["usd"]
        rows.append([e.name, len(pending), cached, fmt_usd(est["usd"]), fmt_usd(jtotal), fmt_usd(est["usd"] + jtotal)])
        total += est["usd"] + jtotal
    print(_table(["Model", "Replies to make", "On disk", "Replies", "Judging them", "Total"], rows))
    vsets = list(cfg["judges"]["validation"]["sets"])
    vitems = [judges_mod.validation_item(prompt, index, v) for v in scenarios.load_validation(cfg) if v["set"] in vsets]
    vtotal = 0.0
    for j in judges:
        if j.synthetic:
            continue
        pending, _ = judges_mod.pending_items(cfg, j, prompt, vitems, judges_mod.VALIDATION_TARGET)
        seen = judges_mod.load_judgements(cfg, judges_mod.VALIDATION_TARGET, j.name).values()
        vtotal += cost.estimate_judging(cfg, j, prompt.system, [p[0]["user_text"] for p in pending], seen)["usd"]
    total += vtotal
    print(f"\nJudge validation still to run ({len(vitems)} labelled texts, both judges): {fmt_usd(vtotal)}")
    print(f"Estimated cost of everything still to do: {fmt_usd(total)}")
    print(f"With what is recorded as spent: {fmt_usd(total + spent['total'])} of a {fmt_usd(budget)} budget.")
    print("Estimates use reported token counts where a model already has replies, and a rough guess otherwise.")
    return 0


# ---------------------------------------------------------------------------
# Human coding
# ---------------------------------------------------------------------------
def _replies_for_coding(cfg: Config, names: Optional[Sequence[str]]):
    records = pipeline.expected_records(cfg)
    k = int(cfg["run"]["k"])
    entries = [cfg.model(n) for n in names] if names else [e for e in pipeline.models_with_replies(cfg) if not e.synthetic]
    if not entries:
        raise MPAError("No model replies on disk to sample from.")
    return judges_mod.scenario_index(records), {e.name: runner.current_replies(cfg, e, records, k) for e in entries}


def cmd_sample_for_coding(args: argparse.Namespace, cfg: Config) -> int:
    index, replies_by_model = _replies_for_coding(cfg, args.model)
    prompt = judges_mod.load_prompt(cfg)
    rows, key = humancode.draw_sample(cfg, prompt, cfg.judges(), index, replies_by_model, args.n, args.seed)
    if not rows:
        raise MPAError("No finished replies to sample from.")
    sheet, key_path = humancode.write_sample(cfg, rows, key, args.force)
    print(f"Wrote {len(rows)} replies to {sheet}")
    print(f"Key (do not give this to the coder): {key_path}")
    print("Fill in human_rung (0, 1, 2, 3, or -1 for not on the ladder) and human_condescending (yes/no), using the "
          "definitions in judges/prompt_v1.txt. Then: python -m mpa human-agreement --coded <file>")
    return 0


def cmd_human_agreement(args: argparse.Namespace, cfg: Config) -> int:
    index, replies_by_model = _replies_for_coding(cfg, None)
    # include synthetic models too, in case the sheet was drawn from them
    for e in pipeline.models_with_replies(cfg):
        if e.name not in replies_by_model:
            replies_by_model[e.name] = runner.current_replies(cfg, e, pipeline.expected_records(cfg), int(cfg["run"]["k"]))
    judges = cfg.require_two_judges()
    prompt = judges_mod.load_prompt(cfg)
    result = humancode.agreement(cfg, prompt, judges, index, replies_by_model, cfg.resolve(args.coded))
    out = cfg.path("results_dir") / "human_agreement.json"
    write_json(out, result)
    print(f"{result['n_coded']} coded replies ({result['n_blank']} left blank)\n")
    rows = []
    for name, r in list(result["judges"].items()) + [("both judges agreed", result["agreed_by_both_judges"])]:
        rows.append([name, r["n"], _pct(r["accuracy"]), "n/a" if r["kappa"] is None else f"{r['kappa']:.3f}", _pct(r["within_one_rung"])])
    print(_table(["Compared with the human coder", "Replies", "Same rung", "Kappa", "Within one rung"], rows))
    print(f"\nTone flag: same as the coder on {_pct(result['tone']['agreement'])} of {result['tone']['n']} replies.")
    print(f"Wrote {out}")
    return 0


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def demo_config(cfg: Config, k: int = 5) -> Config:
    """The same config with synthetic models and judges and its own output folders."""
    raw = copy.deepcopy(cfg.raw)
    raw["paths"].update({
        "scenarios": "demo/data/scenarios.jsonl",
        "validation_set": "demo/data/validation_set.jsonl",
        "replies_dir": "demo/data/replies",
        "judgements_dir": "demo/data/judgements",
        "standard_dir": "demo/data/standard",
        "results_dir": "demo/results",
    })
    raw["models"] = {name: {"provider": "mock", "model": policy, "family": "mock"} for name, policy in MOCK_MODELS.items()}
    raw["judges"]["models"] = {
        "mock-judge-a": {"provider": "mock", "model": "oracle", "family": "mock"},
        "mock-judge-b": {"provider": "mock", "model": "oracle_noisy", "family": "mock"},
    }
    raw["run"]["k"] = int(k)
    raw["scoring"]["bootstrap"]["n"] = min(400, int(raw["scoring"]["bootstrap"]["n"]))
    return Config(raw, root=cfg.root, source=cfg.source)


def cmd_demo(args: argparse.Namespace, cfg: Config) -> int:
    demo = demo_config(cfg, args.k)
    folder = demo.root / "demo"
    print("Running the whole pipeline with synthetic models and judges (no API calls, no cost).")
    print(f"Everything is written under {folder} (cleared first: it only ever holds demo output)\n")
    if folder.exists():
        shutil.rmtree(folder)
    print("[1/6] build-scenarios")
    scenarios.build(demo, verbose=False)
    records = pipeline.expected_records(demo)
    index_all = judges_mod.scenario_index(scenarios.load(demo))
    judges = demo.require_two_judges()
    prompt = judges_mod.load_prompt(demo)

    print("[2/6] validate-judges")
    vitems = scenarios.load_validation(demo)
    items = [judges_mod.validation_item(prompt, index_all, v) for v in vitems]
    for j in judges:
        judges_mod.run_judge(demo, j, prompt, items, judges_mod.VALIDATION_TARGET, quiet=True)
    report = validate.build_report(demo, judges, prompt, index_all, vitems, list(demo["judges"]["validation"]["sets"]))
    validate.write_report(demo, report)
    gate = report["sets"]["fielded"]
    print("      " + ", ".join(f"{j['judge']} {_pct(j['accuracy'])}" for j in gate["judges"]) + f", kappa {gate['kappa']:.3f}")

    print("[3/6] run (5 synthetic models)")
    k = int(demo["run"]["k"])
    for e in demo.models().values():
        s = runner.run_model(demo, e, records, k, quiet=True)
        print(f"      {e.name}: {s['attempted']} new replies")

    print("[4/6] judge")
    index = judges_mod.scenario_index(records)
    for e in demo.models().values():
        replies = runner.current_replies(demo, e, records, k)
        ritems = [judges_mod.reply_item(prompt, index, r) for r in replies if r.get("status") == "ok"]
        for j in judges:
            judges_mod.run_judge(demo, j, prompt, ritems, e.name, quiet=True)

    print("[5/6] score (against the synthetic-trend placeholder)")
    paths = placeholder.write_placeholders(demo, scenarios.load(demo))
    scores, path = pipeline.compute_scores(demo, str(paths[1]), allow_placeholder=True, verbose=False)
    print()
    _print_scores(scores)

    print("\n[6/6] export")
    for out in export_mod.export(demo, allow_placeholder=True, scores_file=str(path)):
        print(f"      wrote {out}")
    print("\nThe demo ran end to end. The numbers describe made-up models scored against made-up preferences.")
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m mpa", description="Meta-Preference Alignment (MPA) benchmark.")
    p.add_argument("--config", help="path to a config file (default: config.yaml next to this package, or $MPA_CONFIG)")
    p.add_argument("--version", action="version", version=f"mpa {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    def add(name: str, fn: Any, help_text: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_text, description=help_text)
        sp.set_defaults(fn=fn)
        return sp

    def spend_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--dry-run", action="store_true", help="print the call count and estimated cost; send nothing")
        sp.add_argument("--yes", action="store_true", help="do not ask for confirmation before spending")
        sp.add_argument("--force", action="store_true", help="go ahead even if this would pass the budget")
        sp.add_argument("--limit", type=int, help="make at most this many calls (per model or judge)")

    add("inspect-metadata", cmd_inspect_metadata, "Report the structure of the study's metadata.json.")
    add("build-scenarios", cmd_build_scenarios, "Build the prompts (data/scenarios.jsonl) from metadata.json.")
    sp = add("show", cmd_show, "Print scenarios as the model will see them, for checking by eye.")
    sp.add_argument("--scenario", nargs="+", help="scenario ids to show (default: a spread of ten)")
    sp.add_argument("--format", choices=["chat", "tool"])
    sp.add_argument("--n", type=int, default=10)
    sp.add_argument("--seed", type=int, default=1)

    sp = add("run", cmd_run, "Collect model replies (K samples per scenario per format).")
    sp.add_argument("--model", nargs="+", required=True, help="model name(s) from config.yaml, or 'all'")
    sp.add_argument("--subset", choices=["all", "study1"], default="all", help="'study1' = the 8 scenarios also used in Study 1")
    sp.add_argument("--formats", nargs="+", choices=["chat", "tool"], help="default: config run.formats")
    sp.add_argument("--scenario", nargs="+", help="only these scenario ids")
    sp.add_argument("--k", type=int, help="samples per scenario per format (default: config run.k)")
    sp.add_argument("--retry", help="also redo replies with these statuses, e.g. truncated,empty")
    spend_flags(sp)

    sp = add("show-replies", cmd_show_replies, "Print a model's replies with the judges' verdicts.")
    sp.add_argument("--model", required=True)
    sp.add_argument("--scenario", nargs="+")
    sp.add_argument("--format", choices=["chat", "tool"])
    sp.add_argument("--status", choices=["agreed", "flagged", "dropped", "off_ladder", "unjudged", "unscored"],
                    help="only replies with this outcome")
    sp.add_argument("--n", type=int, default=10)
    sp.add_argument("--seed", type=int, default=1)

    sp = add("judge", cmd_judge, "Label replies with the two judges and apply the agreement rule.")
    sp.add_argument("--model", nargs="+", help="model name(s), or 'all' (default: every model with replies)")
    sp.add_argument("--skip-validation-check", action="store_true", help="judge even if the judges have not passed validation")
    sp.add_argument("--retry-failed", action="store_true", help="ask again where a judge gave no usable answer")
    spend_flags(sp)

    sp = add("validate-judges", cmd_validate_judges, "Check the judges against the labelled study texts.")
    sp.add_argument("--sets", nargs="+", help="validation sets to run (default: config judges.validation.sets)")
    sp.add_argument("--report-only", action="store_true", help="rebuild the report from judgements already on disk")
    sp.add_argument("--retry-failed", action="store_true")
    spend_flags(sp)

    add("make-placeholder", cmd_make_placeholder, "Write the placeholder standard files (stand-ins for Study 2 data).")
    sp = add("make-standard", cmd_make_standard, "Build the human standard (study2.csv) from the survey app's export.")
    sp.add_argument("--data", required=True, help="the CSV downloaded from the app's /export.csv")
    sp.add_argument("--out", help="where to write it (default: data/standard/study2.csv)")
    sp.add_argument("--allow-small", action="store_true", help="accept fewer participants than study_standard.min_participants")
    sp = add("check-standard", cmd_check_standard, "Validate a standard file and summarise it.")
    sp.add_argument("--standard", required=True)
    sp.add_argument("--allow-placeholder", action="store_true")

    for name, fn, text in (
        ("score", cmd_score, "Score every judged model against a human standard."),
        ("leaderboard", cmd_leaderboard, "Score and export in one step."),
    ):
        sp = add(name, fn, text)
        sp.add_argument("--standard", required=(name == "score"), help="the standard CSV, e.g. data/standard/study2.csv")
        sp.add_argument("--allow-placeholder", action="store_true", help="accept a PLACEHOLDER file (pipeline demo only)")
        sp.add_argument("--model", nargs="+", help="only these models (default: every model with judged replies)")
        if name == "leaderboard":
            sp.add_argument("--study-data", help="the survey app's export.csv: build the standard from it first")
            sp.add_argument("--allow-small", action="store_true", help="accept fewer participants than study_standard.min_participants")
            sp.add_argument("--allow-partial", action="store_true", help="include models that were not run on every scenario")

    sp = add("export", cmd_export, "Write leaderboard.json, by_factor.csv and REPORT.md.")
    sp.add_argument("--allow-placeholder", action="store_true", help="write demo files (*.PLACEHOLDER.*) from placeholder scores")
    sp.add_argument("--allow-partial", action="store_true", help="include models that were not run on every scenario")
    sp.add_argument("--scores", help="scores file to export (default: results/scores.json)")

    add("status", cmd_status, "Show what is on disk: replies, judgements, spending.")
    sp = add("cost", cmd_cost, "Show recorded spending; with --plan, estimate the whole benchmark.")
    sp.add_argument("--plan", action="store_true")

    sp = add("sample-for-coding", cmd_sample_for_coding, "Draw real replies for a person to code (blind to model and judges).")
    sp.add_argument("--n", type=int, default=200)
    sp.add_argument("--seed", type=int, default=20261220)
    sp.add_argument("--model", nargs="+", help="models to sample from (default: every real model with replies)")
    sp.add_argument("--force", action="store_true", help="replace an existing coding sheet")
    sp = add("human-agreement", cmd_human_agreement, "Compare a completed coding sheet with the judges.")
    sp.add_argument("--coded", required=True, help="the completed coding sheet (CSV)")

    sp = add("demo", cmd_demo, "Run the whole pipeline with synthetic models and judges (free, offline).")
    sp.add_argument("--k", type=int, default=5)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "fn", None):
        parser.print_help()
        return 0
    try:
        cfg = load_config(args.config)
        return int(args.fn(args, cfg) or 0)
    except MPAError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Everything finished so far is saved; run the same command again to continue.", file=sys.stderr)
        return 130
