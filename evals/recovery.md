# Empty retrieval recovery

The paired set has 120 new questions, 12 per fictional PDF. We excluded prior
question wording and prior plan/section targets. The two known failures are
separate regression checks. Each pair shares a live Titan query embedding and
the same indexed corpus. The treatment adds a Bedrock clause-ID selection
only for empty searches. Optional reranking was off in both arms.

| Expected section in first | Hybrid | With recovery |
| --- | ---: | ---: |
| 1 | 83 | 88 |
| 3 | 97 | 102 |
| 5 | 100 | 105 |

Five of seven empty searches gained the expected section. No nonempty list
changed. The paired two-sided p-value is 0.0625. Fifteen top-five misses
remain, including MAT04 §3.11 and SUP06 §6.1. An earlier run reached 106
at five. Model output varies. The saved results are the final replay after
JSON parsing and answer guard changes, not an independent second sample.
Run `uv run python -m evals.recovery` to check and score the saved IDs.

Separate live chat checks cited GRP09 §3.11 and VAR03 §8.3 for both original
failures. Ten unsupported controls produced nine abstentions and one refusal
with no citations. Among the seven empty searches, five chat responses cited
the target (including SUP06 through supporting evidence), one asked for
clarification and one abstained. These checks do not measure answer quality
on the other 113 questions.
