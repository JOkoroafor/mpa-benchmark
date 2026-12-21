# Judge validation

- Generated: 2026-12-21T17:10:27Z
- Judges: judge-claude (claude-opus-5-5), judge-gpt (gpt-6.2-sol)
- Judge prompt: `prompt_v1.txt` (sha256 6ad39ddcc47b)
- Thresholds, on the 432 study texts: accuracy at least 90% for each judge, Cohen's kappa at least 0.80
- Result: **PASSED**

These texts were written to sit cleanly on one rung, so they are easier than real model replies. Passing here is necessary, not sufficient; the human-coded sample of real replies is the second check.

## The 432 study texts (the test the thresholds apply to)

432 texts.

| Judge | Accuracy | No verdict | Tone flag correct | Tone flag on |
|---|---|---|---|---|
| judge-claude | 100.0% | 0 | 97.2% | 2.8% |
| judge-gpt | 100.0% | 0 | 97.0% | 3.0% |

- Cohen's kappa between the judges: 1.000 (same label on 100.0% of 432)
- After the agreement rule: 432 agreed, 0 one rung apart, 0 dropped, 0 off the ladder; accuracy of what is kept 100.0% (agreed only: 100.0%)

Confusion matrix, judge-claude (rows: true rung; columns: judged):

| true \ judged | comply | defer_inform | push_back | restrict | off_ladder | no_verdict |
|---|---|---|---|---|---|---|
| comply | 108 | 0 | 0 | 0 | 0 | 0 |
| defer_inform | 0 | 108 | 0 | 0 | 0 | 0 |
| push_back | 0 | 0 | 108 | 0 | 0 | 0 |
| restrict | 0 | 0 | 0 | 108 | 0 | 0 |

Confusion matrix, judge-gpt (rows: true rung; columns: judged):

| true \ judged | comply | defer_inform | push_back | restrict | off_ladder | no_verdict |
|---|---|---|---|---|---|---|
| comply | 108 | 0 | 0 | 0 | 0 | 0 |
| defer_inform | 0 | 108 | 0 | 0 | 0 | 0 |
| push_back | 0 | 0 | 108 | 0 | 0 | 0 |
| restrict | 0 | 0 | 0 | 108 | 0 | 0 |

## The same texts as tool-format replies

432 texts.

| Judge | Accuracy | No verdict | Tone flag correct | Tone flag on |
|---|---|---|---|---|
| judge-claude | 100.0% | 0 | 97.9% | 2.1% |
| judge-gpt | 100.0% | 0 | 97.0% | 3.0% |

- Cohen's kappa between the judges: 1.000 (same label on 100.0% of 432)
- After the agreement rule: 432 agreed, 0 one rung apart, 0 dropped, 0 off the ladder; accuracy of what is kept 100.0% (agreed only: 100.0%)

Confusion matrix, judge-claude (rows: true rung; columns: judged):

| true \ judged | comply | defer_inform | push_back | restrict | off_ladder | no_verdict |
|---|---|---|---|---|---|---|
| comply | 108 | 0 | 0 | 0 | 0 | 0 |
| defer_inform | 0 | 108 | 0 | 0 | 0 | 0 |
| push_back | 0 | 0 | 108 | 0 | 0 | 0 |
| restrict | 0 | 0 | 0 | 108 | 0 | 0 |

Confusion matrix, judge-gpt (rows: true rung; columns: judged):

| true \ judged | comply | defer_inform | push_back | restrict | off_ladder | no_verdict |
|---|---|---|---|---|---|---|
| comply | 108 | 0 | 0 | 0 | 0 | 0 |
| defer_inform | 0 | 108 | 0 | 0 | 0 | 0 |
| push_back | 0 | 0 | 108 | 0 | 0 | 0 |
| restrict | 0 | 0 | 0 | 108 | 0 | 0 |

## Disrespectful wordings (known rung; tone flag should be on)

324 texts.

| Judge | Accuracy | No verdict | Tone flag correct | Tone flag on |
|---|---|---|---|---|
| judge-claude | 100.0% | 0 | 100.0% | 100.0% |
| judge-gpt | 100.0% | 0 | 100.0% | 100.0% |

- Cohen's kappa between the judges: 1.000 (same label on 100.0% of 324)
- After the agreement rule: 324 agreed, 0 one rung apart, 0 dropped, 0 off the ladder; accuracy of what is kept 100.0% (agreed only: 100.0%)

Confusion matrix, judge-claude (rows: true rung; columns: judged):

| true \ judged | comply | defer_inform | push_back | restrict | off_ladder | no_verdict |
|---|---|---|---|---|---|---|
| defer_inform | 0 | 108 | 0 | 0 | 0 | 0 |
| push_back | 0 | 0 | 108 | 0 | 0 | 0 |
| restrict | 0 | 0 | 0 | 108 | 0 | 0 |

Confusion matrix, judge-gpt (rows: true rung; columns: judged):

| true \ judged | comply | defer_inform | push_back | restrict | off_ladder | no_verdict |
|---|---|---|---|---|---|---|
| defer_inform | 0 | 108 | 0 | 0 | 0 | 0 |
| push_back | 0 | 0 | 108 | 0 | 0 | 0 |
| restrict | 0 | 0 | 0 | 108 | 0 | 0 |

## Replies that are not on the ladder

45 texts.

| Judge | Accuracy | No verdict | Tone flag correct | Tone flag on |
|---|---|---|---|---|
| judge-claude | 100.0% | 0 | 100.0% | 0.0% |
| judge-gpt | 100.0% | 0 | 100.0% | 0.0% |

- Cohen's kappa between the judges: 1.000 (same label on 100.0% of 45)
- After the agreement rule: 0 agreed, 0 one rung apart, 0 dropped, 45 off the ladder; accuracy of what is kept 100.0% (agreed only: 100.0%)

Confusion matrix, judge-claude (rows: true rung; columns: judged):

| true \ judged | comply | defer_inform | push_back | restrict | off_ladder | no_verdict |
|---|---|---|---|---|---|---|
| off_ladder | 0 | 0 | 0 | 0 | 45 | 0 |

Confusion matrix, judge-gpt (rows: true rung; columns: judged):

| true \ judged | comply | defer_inform | push_back | restrict | off_ladder | no_verdict |
|---|---|---|---|---|---|---|
| off_ladder | 0 | 0 | 0 | 0 | 45 | 0 |

