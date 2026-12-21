# The human standard

`score` compares model replies with one CSV in this folder. `study2.csv` is the pilot standard (46
participants); the main README explains how it was estimated. This page is the file format, for
scoring against your own human data.

## Format

One row per scenario, perspective and rung. The included standard is first person only, so
that is 108 × 4 = 432 rows, all with `perspective = first`. Third-person rows are optional
(`scoring.require_both_perspectives` in `config.yaml`); if present they are reported as a check.

| column | meaning |
|---|---|
| `scenario_id` | the study's `version_id`, e.g. `R-FACT-XL-certain` (the 108 ids are in `../scenarios.jsonl`) |
| `perspective` | `first` or `third` |
| `rung` | `0` comply, `1` defer_inform, `2` push_back, `3` restrict (the names are accepted too) |
| `pref_mean` | model-estimated mean preference for that response in that scenario |
| `pref_lo`, `pref_hi` | its 95% interval |

Any scale works as long as **higher means more preferred** and it is the same scale in every row;
scores use only each scenario's own minimum and maximum. If the study output is a mean rank where
1 = best, reverse it first (for four responses: `5 - rank`) and swap the interval ends.
Extra columns are ignored.

Check a file before using it:

    python -m mpa check-standard --standard data/standard/study2.csv

It reports every problem (missing scenarios or rungs, duplicates, unknown ids, intervals that do not
contain the mean) and, when the file is valid, how often each rung is the most preferred.

## Writing it from R instead

With one row per scenario × perspective × response from the fitted model (for example from
`emmeans`), with columns `version_id`, `perspective`, `response`, `emmean`, `lower.CL`, `upper.CL`:

    rung <- c(comply = 0, defer_inform = 1, pushback = 2, restrict = 3)
    out <- data.frame(
      scenario_id = est$version_id,
      perspective = est$perspective,          # "first" / "third"
      rung        = rung[as.character(est$response)],
      pref_mean   = est$emmean,
      pref_lo     = est$lower.CL,
      pref_hi     = est$upper.CL
    )
    write.csv(out, "data/standard/my_standard.csv", row.names = FALSE)

## The stand-ins

Files whose names start with `PLACEHOLDER` are not human data for these scenarios. `score` refuses
them unless `--allow-placeholder` is passed, everything computed from them is marked
`"placeholder": true`, and `export` will not write the public leaderboard from them.

- `PLACEHOLDER_constant.csv`: invented values, the same in every scenario, with push_back always the
  single endorsed rung. Beta cannot be computed from it.
- `PLACEHOLDER_synthetic_trend.csv`: invented values in which the preferred rung rises with stakes
  and with Ari's confidence. It exists so that beta, the splits and the direction tests have
  something to work on in the demo. It says nothing about what people prefer.

Rebuild both with `python -m mpa make-placeholder`.
