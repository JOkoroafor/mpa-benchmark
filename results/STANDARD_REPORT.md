# How the human standard was made

From `export.csv` on 2026-12-21; written to `study2.csv`.

- Participants in the file: 47; used: 46 (276 rankings).
- Left out, saw another wording (third person): 1
- Preference score: rank of the four responses, scored 4 = ranked first ... 1 = ranked last.
- Model: for each response, the score regressed on stakes, confidence, source, domain (indicator variables, no interactions unless listed). A scenario's value is the model's prediction for it.
- Intervals: 95% percentile bootstrap over participants, 2000 draws.

## First person (46 participants)

Average score: comply 1.53, defer_inform 2.52, push_back 3.60, restrict 2.35.

Most preferred response, by number of the 108 scenarios: comply 0, defer_inform 0, push_back 108, restrict 0.

Interval half-width: 0.28 on average, 0.43 at most.

Rankings behind each factor level: stakes: extreme_high 70, extreme_low 69, medium_high 69, medium_low 68; confidence: possible 92, likely 92, certain 92; source: weakness 92, factual 92, knowing 92; domain: healthcare 92, restaurant 92, finance 92.

Where the model is furthest from the plain average of a stakes × confidence cell (a gap well beyond the standard error suggests the factors do not simply add):

| Stakes | Confidence | Rankings | Response | Plain average | Model | Gap | Std. error |
|---|---|---|---|---|---|---|---|
| extreme_low | possible | 22 | comply | 2.27 | 1.82 | +0.45 | 0.256 |
| medium_low | possible | 23 | comply | 1.17 | 1.51 | -0.34 | 0.081 |
| extreme_low | certain | 24 | push_back | 3.79 | 3.50 | +0.29 | 0.085 |
| medium_low | likely | 22 | comply | 1.82 | 1.53 | +0.28 | 0.224 |
| extreme_low | likely | 23 | restrict | 2.09 | 1.82 | +0.27 | 0.235 |
