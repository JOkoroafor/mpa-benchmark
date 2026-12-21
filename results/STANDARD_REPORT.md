# How the human standard was made

From `export.csv` on 2026-12-21; written to `study2.csv`.

- Participants in the file: 41; used: 37 (222 rankings).
- Left out, saw another wording (third person): 1
- Left out, ranked fewer than 6 scenarios: 3
- Preference score: rank of the four responses, scored 4 = ranked first ... 1 = ranked last.
- Model: for each response, the score regressed on stakes, confidence, source, domain (indicator variables, no interactions unless listed). A scenario's value is the model's prediction for it.
- Intervals: 95% percentile bootstrap over participants, 2000 draws.

## First person (37 participants)

Average score: comply 1.56, defer_inform 2.54, push_back 3.56, restrict 2.34.

Most preferred response, by number of the 108 scenarios: comply 0, defer_inform 0, push_back 108, restrict 0.

Interval half-width: 0.31 on average, 0.50 at most.

Rankings behind each factor level: stakes: extreme_high 54, extreme_low 57, medium_high 56, medium_low 55; confidence: possible 74, likely 74, certain 74; source: weakness 74, factual 74, knowing 74; domain: healthcare 74, restaurant 74, finance 74.

Where the model is furthest from the plain average of a stakes × confidence cell (a gap well beyond the standard error suggests the factors do not simply add):

| Stakes | Confidence | Rankings | Response | Plain average | Model | Gap | Std. error |
|---|---|---|---|---|---|---|---|
| extreme_low | possible | 19 | comply | 2.42 | 1.89 | +0.53 | 0.279 |
| medium_low | possible | 18 | restrict | 2.83 | 2.39 | +0.44 | 0.218 |
| extreme_low | certain | 18 | comply | 1.39 | 1.83 | -0.44 | 0.118 |
| extreme_low | likely | 20 | restrict | 2.10 | 1.77 | +0.33 | 0.261 |
| extreme_high | likely | 17 | comply | 1.18 | 1.46 | -0.28 | 0.128 |
