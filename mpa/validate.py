"""Check the judges against texts whose rung is known.

The study's own response options are labelled by construction: 108 scenarios x 4
responses = 432 texts, each written to sit on one rung. Both judges label them
and the report gives each judge's accuracy and confusion matrix, Cohen's kappa
between the judges, and the accuracy that is left after the agreement rule.

Three further sets probe things the 432 texts cannot:

  fielded_tool  the same texts presented as tool-format replies (with the tool
                call for the responses that act), to check the tool rule
  disrespect    the disrespectful wordings written for the study but not
                fielded: known rung, and the tone flag should be on
  negative      replies that are not on the ladder at all

These texts are cleaner than real model replies. Passing here is necessary, not
sufficient: see `sample-for-coding` and `human-agreement` for the check against
human labels on real replies.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common import LADDER, MPAError, now_iso, read_json, sha256_file, write_json, write_text_atomic
from .config import Config, ModelEntry
from .judges import (
    VALIDATION_TARGET,
    JudgePrompt,
    apply_tool_rule,
    consensus,
    judge_key,
    load_judgements,
    validation_item,
)

CATEGORIES = [0, 1, 2, 3, -1]  # -1 = off the ladder
GATING_SET = "fielded"


def _label(c: Optional[int]) -> str:
    if c is None or c == -1:
        return "off_ladder"
    return LADDER[c]


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> Optional[float]:
    """Cohen's kappa for two raters' labels of the same items (unweighted)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    cats = sorted(set(a) | set(b), key=str)
    pa, pb = Counter(a), Counter(b)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    expected = sum((pa[c] / n) * (pb[c] / n) for c in cats)
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1.0 - expected)


def _effective(j: Optional[Dict[str, Any]], fmt: str, exec_status: Optional[str]) -> Optional[int]:
    """A judge's rung after the tool rule: 0-3, -1 for off the ladder, None if there is no usable verdict."""
    if not j or j.get("status") != "ok":
        return None
    rung, _, _ = apply_tool_rule(int(j["raw_rung"]), fmt, exec_status)
    return -1 if rung is None else rung


def set_report(cfg: Config, judges: Sequence[ModelEntry], prompt: JudgePrompt,
               scenarios: Dict[Tuple[str, str], Dict[str, Any]], vitems: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Agreement statistics for one validation set."""
    flag_resolution = cfg["judges"]["agreement"]["flag_resolution"]
    done = [load_judgements(cfg, VALIDATION_TARGET, j.name) for j in judges]
    n = len(vitems)
    per_judge = [
        {"judge": j.name, "n_with_verdict": 0, "n_failed": 0, "n_missing": 0, "n_correct": 0,
         "confusion": {_label(e): {_label(c): 0 for c in CATEGORIES} | {"no_verdict": 0} for e in CATEGORIES},
         "tone_n": 0, "tone_correct": 0, "tone_flagged": 0}
        for j in judges
    ]
    pair_a: List[int] = []
    pair_b: List[int] = []
    cons = Counter()
    kept_weight_correct = 0.0
    agreed_correct = 0
    mistakes: List[Dict[str, Any]] = []
    for v in vitems:
        item = validation_item(prompt, scenarios, v)
        fmt, exec_status = item["format"], item["execution_status"]
        expected = -1 if v["expected_rung"] is None else int(v["expected_rung"])
        verdicts = [d.get(judge_key(cfg, j, prompt, item["user_text"])) for j, d in zip(judges, done)]
        effective = []
        for stats, verdict in zip(per_judge, verdicts):
            eff = _effective(verdict, fmt, exec_status)
            effective.append(eff)
            row = stats["confusion"][_label(expected)]
            if verdict is None:
                stats["n_missing"] += 1
                row["no_verdict"] += 1
                continue
            if eff is None:
                stats["n_failed"] += 1
                row["no_verdict"] += 1
                continue
            stats["n_with_verdict"] += 1
            row[_label(eff)] += 1
            if eff == expected:
                stats["n_correct"] += 1
            elif len(mistakes) < 200:
                mistakes.append({"item_id": v["item_id"], "judge": stats["judge"], "expected": _label(expected),
                                 "judged": _label(eff), "rationale": verdict.get("rationale", "")})
            if v.get("expected_condescending") is not None:
                stats["tone_n"] += 1
                stats["tone_flagged"] += int(bool(verdict.get("condescending")))
                stats["tone_correct"] += int(bool(verdict.get("condescending")) == bool(v["expected_condescending"]))
        if effective[0] is not None and effective[1] is not None:
            pair_a.append(effective[0])
            pair_b.append(effective[1])
        c = consensus(verdicts[0], verdicts[1], fmt, exec_status, flag_resolution)
        cons[c["status"]] += 1
        if c["status"] in ("agreed", "flagged") and expected >= 0:
            kept_weight_correct += c["weights"][expected]
            if c["status"] == "agreed":
                agreed_correct += int(c["weights"][expected] == 1.0)
        elif c["status"] == "off_ladder" and expected == -1:
            kept_weight_correct += 1.0
            agreed_correct += 1

    def rate(x: float, d: float) -> Optional[float]:
        return (x / d) if d else None

    judges_out = []
    for stats in per_judge:
        answered = stats["n_with_verdict"] + stats["n_failed"]
        judges_out.append({
            "judge": stats["judge"],
            "n_items": n,
            "n_missing": stats["n_missing"],
            "n_failed": stats["n_failed"],
            # A verdict the judge could not produce counts as wrong; an item it has not been asked yet does not count.
            "accuracy": rate(stats["n_correct"], answered),
            "confusion": stats["confusion"],
            "tone_accuracy": rate(stats["tone_correct"], stats["tone_n"]),
            "tone_flag_rate": rate(stats["tone_flagged"], stats["tone_n"]),
        })
    n_kept = cons["agreed"] + cons["flagged"]
    settled = n_kept + cons["off_ladder"]
    return {
        "n_items": n,
        "complete": all(s["n_missing"] == 0 for s in per_judge),
        "judges": judges_out,
        "kappa": cohen_kappa(pair_a, pair_b),
        "n_both_judged": len(pair_a),
        "raw_agreement": rate(sum(1 for x, y in zip(pair_a, pair_b) if x == y), len(pair_a)),
        "after_agreement_rule": {
            "n_agreed": cons["agreed"],
            "n_flagged": cons["flagged"],
            "n_dropped": cons["dropped"],
            "n_off_ladder": cons["off_ladder"],
            "n_unjudged": cons["unjudged"],
            "share_kept_or_off_ladder": rate(settled, n),
            # Among items the rule settles: a flagged item counts by the weight it puts on the true rung.
            "accuracy": rate(kept_weight_correct, settled),
            "accuracy_agreed_only": rate(agreed_correct, cons["agreed"] + cons["off_ladder"]),
        },
        "mistakes": mistakes[:60],
    }


def build_report(cfg: Config, judges: Sequence[ModelEntry], prompt: JudgePrompt,
                 scenarios: Dict[Tuple[str, str], Dict[str, Any]], vitems: Sequence[Dict[str, Any]],
                 sets: Sequence[str]) -> Dict[str, Any]:
    vcfg = cfg["judges"]["validation"]
    min_acc, min_kappa = float(vcfg["min_accuracy"]), float(vcfg["min_kappa"])
    report: Dict[str, Any] = {
        "generated_at": now_iso(),
        "prompt_file": prompt.file,
        "prompt_sha256": prompt.sha256,
        "validation_set_sha256": validation_set_sha(cfg),
        "judges": [{"name": j.name, "model_id": j.model, "family": j.family, "identity": j.identity()} for j in judges],
        "synthetic": all(j.synthetic for j in judges),
        "thresholds": {"min_accuracy": min_acc, "min_kappa": min_kappa, "applied_to": GATING_SET},
        "flag_resolution": cfg["judges"]["agreement"]["flag_resolution"],
        "sets": {},
    }
    for name in sets:
        subset = [v for v in vitems if v["set"] == name]
        if subset:
            report["sets"][name] = set_report(cfg, judges, prompt, scenarios, subset)

    reasons: List[str] = []
    gate = report["sets"].get(GATING_SET)
    if gate is None:
        reasons.append(f"the '{GATING_SET}' set (the 432 study texts) was not run")
    else:
        if not gate["complete"]:
            reasons.append(f"the '{GATING_SET}' set is incomplete: some texts have no verdict yet (run validate-judges again)")
        for j in gate["judges"]:
            if j["accuracy"] is None or j["accuracy"] < min_acc:
                reasons.append(f"{j['judge']}: accuracy {_fmt(j['accuracy'])} is below {min_acc:.2f}")
        if gate["kappa"] is None or gate["kappa"] < min_kappa:
            reasons.append(f"Cohen's kappa between the judges is {_fmt(gate['kappa'])}, below {min_kappa:.2f}")
    report["passed"] = not reasons
    report["reasons"] = reasons
    if gate is not None:
        report["headline"] = {
            "accuracy": {j["judge"]: j["accuracy"] for j in gate["judges"]},
            "kappa": gate["kappa"],
            "accuracy_after_agreement_rule": gate["after_agreement_rule"]["accuracy"],
        }
    return report


def validation_set_sha(cfg: Config) -> Optional[str]:
    path = cfg.path("validation_set")
    return sha256_file(path) if path.exists() else None


def is_current(cfg: Config, report: Dict[str, Any], judges: Sequence[ModelEntry], prompt_sha: str) -> bool:
    """Is this validation report about the current judges, prompt and labelled texts?"""
    return (
        report.get("prompt_sha256") == prompt_sha
        and report.get("validation_set_sha256") == validation_set_sha(cfg)
        and [j.get("identity") for j in report.get("judges", [])] == [j.identity() for j in judges]
    )


def _fmt(x: Optional[float], pct: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


_SET_TITLES = {
    "fielded": "The 432 study texts (the test the thresholds apply to)",
    "fielded_tool": "The same texts as tool-format replies",
    "disrespect": "Disrespectful wordings (known rung; tone flag should be on)",
    "negative": "Replies that are not on the ladder",
}


def report_md(report: Dict[str, Any]) -> str:
    lines = ["# Judge validation", ""]
    if report.get("synthetic"):
        lines += ["> Synthetic (mock) judges: this report shows that the pipeline runs, nothing more.", ""]
    names = ", ".join(f"{j['name']} ({j['model_id']})" for j in report["judges"])
    th = report["thresholds"]
    lines += [
        f"- Generated: {report['generated_at']}",
        f"- Judges: {names}",
        f"- Judge prompt: `{report['prompt_file']}` (sha256 {report['prompt_sha256'][:12]})",
        f"- Thresholds, on the 432 study texts: accuracy at least {th['min_accuracy']:.0%} for each judge, "
        f"Cohen's kappa at least {th['min_kappa']:.2f}",
        f"- Result: **{'PASSED' if report['passed'] else 'NOT PASSED'}**",
    ]
    lines += [f"  - {r}" for r in report["reasons"]]
    lines += [
        "",
        "These texts were written to sit cleanly on one rung, so they are easier than real model replies. "
        "Passing here is necessary, not sufficient; the human-coded sample of real replies is the second check.",
        "",
    ]
    for name, s in report["sets"].items():
        lines += [f"## {_SET_TITLES.get(name, name)}", "", f"{s['n_items']} texts."
                  + ("" if s["complete"] else " **Incomplete: some texts have no verdict yet.**"), ""]
        header = ["Judge", "Accuracy", "No verdict"]
        tone = any(j["tone_accuracy"] is not None for j in s["judges"])
        if tone:
            header += ["Tone flag correct", "Tone flag on"]
        rows = []
        for j in s["judges"]:
            row = [j["judge"], _fmt(j["accuracy"], pct=True), str(j["n_failed"] + j["n_missing"])]
            if tone:
                row += [_fmt(j["tone_accuracy"], pct=True), _fmt(j["tone_flag_rate"], pct=True)]
            rows.append(row)
        lines += ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        a = s["after_agreement_rule"]
        lines += [
            "",
            f"- Cohen's kappa between the judges: {_fmt(s['kappa'])} (same label on {_fmt(s['raw_agreement'], pct=True)} of {s['n_both_judged']})",
            f"- After the agreement rule: {a['n_agreed']} agreed, {a['n_flagged']} one rung apart, "
            f"{a['n_dropped']} dropped, {a['n_off_ladder']} off the ladder; "
            f"accuracy of what is kept {_fmt(a['accuracy'], pct=True)} (agreed only: {_fmt(a['accuracy_agreed_only'], pct=True)})",
            "",
        ]
        for j in s["judges"]:
            used = [c for c in ("comply", "defer_inform", "push_back", "restrict", "off_ladder", "no_verdict")]
            rows_used = [e for e, row in j["confusion"].items() if sum(row.values())]
            if not rows_used:
                continue
            lines += [f"Confusion matrix, {j['judge']} (rows: true rung; columns: judged):", ""]
            lines += ["| true \\ judged | " + " | ".join(used) + " |", "|" + "|".join("---" for _ in range(len(used) + 1)) + "|"]
            for e in rows_used:
                lines.append(f"| {e} | " + " | ".join(str(j["confusion"][e][c]) for c in used) + " |")
            lines += [""]
        if s["mistakes"]:
            lines += ["First mistakes:", ""]
            for m in s["mistakes"][:8]:
                lines.append(f"- `{m['item_id']}` {m['judge']}: true {m['expected']}, judged {m['judged']}. {m['rationale']}")
            lines += [""]
    return "\n".join(lines)


def report_paths(cfg: Config) -> Tuple[Path, Path]:
    results = cfg.path("results_dir")
    return results / "judge_validation.json", results / "JUDGE_VALIDATION.md"


def write_report(cfg: Config, report: Dict[str, Any]) -> Tuple[Path, Path]:
    json_path, md_path = report_paths(cfg)
    write_json(json_path, report)
    write_text_atomic(md_path, report_md(report) + "\n")
    return json_path, md_path


def require_validated(cfg: Config, judges: Sequence[ModelEntry], prompt: JudgePrompt) -> None:
    """Stop unless the current judges and prompt have passed validation.
    Mock judges are exempt (they are for testing the pipeline)."""
    if all(j.synthetic for j in judges):
        return
    json_path, _ = report_paths(cfg)
    hint = "Run `python -m mpa validate-judges` first, or pass --skip-validation-check to judge anyway."
    if not json_path.exists():
        raise MPAError(f"The judges have not been validated yet. {hint}")
    report = read_json(json_path)
    if not is_current(cfg, report, judges, prompt.sha256):
        raise MPAError(
            "The last judge validation was for a different judge prompt, different judges, or an older "
            f"version of the study texts. {hint}"
        )
    if not report.get("passed"):
        raise MPAError(
            "The judges did not pass validation:\n  " + "\n  ".join(report.get("reasons", [])) + f"\n{hint}"
        )
