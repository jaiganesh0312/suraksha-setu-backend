# Hosted PDF evaluation

## Live paired retrieval runs

Both the replay of the previous retriever and the updated run completed all
162 answerable, single-plan questions. The earlier aggregate-only run below
did not retain individual rankings. [Case-by-case results](recall-cases.csv)
include all 162 questions, the expected section and both top-ten lists.

| Scoring method | Replay @5 | Updated @5 | Replay @10 | Updated @10 |
| --- | ---: | ---: | ---: | ---: |
| Plan and section, including named annexures | 146 (90.12%) | 153 (94.44%) | 147 (90.74%) | 153 (94.44%) |
| Original literal matcher | 123 (75.93%) | 124 (76.54%) | 124 (76.54%) | 124 (76.54%) |

The original matcher requires a space after the annexure name. All 29 annexure
questions use headings with a colon, such as “Annexure A: Procedure Limits”.
The original metric therefore has a ceiling of 133/162 (82.10%) on these PDFs.
The corrected scorer also accepts the exact title before the colon. It still
requires the matching plan and gives no credit for child sections when a
parent was requested. The same correction applies to both runs. The measured
retrieval gain is seven additional top-five hits and six additional top-ten
hits. Model outputs can vary between runs.

| Plan | Cases | Replay @5 | Replay @10 | Updated @5 | Updated @10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AAR01 | 17 | 15 | 15 | 16 | 16 |
| GBH05 | 9 | 7 | 8 | 9 | 9 |
| GRP09 | 17 | 16 | 16 | 16 | 16 |
| KUT02 | 17 | 15 | 15 | 16 | 16 |
| MAT04 | 17 | 16 | 16 | 16 | 16 |
| MDH07 | 17 | 15 | 15 | 16 | 16 |
| NAR08 | 17 | 14 | 14 | 16 | 16 |
| PRM10 | 17 | 16 | 16 | 16 | 16 |
| SUP06 | 17 | 16 | 16 | 16 | 16 |
| VAR03 | 17 | 16 | 16 | 16 | 16 |

Five hospital directory rewrites lost the public identifier to masking.
One premium rewrite retained only the plan name. The updated search preserves
the sanitized question when rewrites lose information and uses scoped public
table keys. In GBH05 four illustrations previously pushed the survival clause
to sixth. Limiting sibling sections in the first five recovered it.

The nine remaining misses are maternity questions. Five labels name §3 and
four name §5. All nine returned §3.14 or §5.21 within the first two results.
These remain misses. Across the 29 table cases, the requested procedure,
age and zone, or hospital code appeared in a top-five child for 20 cases in
the replay and 29 in the updated run. This measures row presence, not answer
accuracy. The updated full run also scored 9/10 for cited waits, 4/5 for
comparisons, 10/10 for payment routing and 10/10 for isolation.

To repeat the paid evaluation with public per-case diagnostics, run
`uv run python -m evals.production --live --trace .diagnostics/fresh.jsonl`
using a new path. Add `--retrieval-only` to skip account and synthesis probes.

## Earlier aggregate-only run

The local PostgreSQL publication contains 2,559 Titan v2 child vectors for ten
fictional policies. All ten have prose, definitions, exclusions and table rows.
Amazon Rerank v1 in us-west-2 ranks up to 40 fused candidates per scope.
Nova Pro generates answers from the expanded evidence.

| Check | Passed | Total | Score |
| --- | ---: | ---: | ---: |
| Retrieval completed | 158 | 162 | 97.53% |
| Recall@5 | 119 | 162 | 73.46% |
| Recall@10 | 120 | 162 | 74.07% |
| Grounding of cited waiting periods | 9 | 10 | 90% |
| Paired waiting-period comparisons | 4 | 5 | 80% |
| Payment routing with synthetic account reads | 10 | 10 | 100% |
| Cross-customer probes with synthetic reads | 10 | 10 | 100% |

Results combine separate live account and policy runs of `evals.production`.
The policy run used the PDF catalog for name masking and evaluation-specific
backoff. Four unavailable requests counted as misses. The hosted endpoint has
a shorter retry budget, so these numbers do not measure production availability.
The 162 recall cases exclude ten unsupported and four cross-policy questions.
The five comparison probes use the ten plans in pairs. The scorer requires the
literal expected value and citation. Karmachari Group Cover received a cited
first-day answer instead of the expected “0 months” in both synthesis checks.
These probes do not establish general factual accuracy or test every benefit.

Payment cases use three phrasings across ten fictional owners. The isolation
probes verify read ownership and absence of another owner's receipt. Two
separate rollback-only PostgreSQL tests passed for customer and payment isolation.
The full default test suite passed 501 tests and skipped 69.
