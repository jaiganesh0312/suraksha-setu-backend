# Live benefit comparison evaluation

The evaluation uses the ten synthetic v1.2 policy wordings in index revision
`8e2165f78bcef4a14eb198157fa04adb2c092227ca519cb5502cbd6587ea1d80`.
[Per-measure results](benefit-results.csv) include every published procedure and day-care row. The case number is the zero-based ID accepted by the runner.

## Coverage and results

| Stage | Passing questions | Scope |
| --- | ---: | --- |
| Baseline at ea179a5 | 19/32 | 10 content failures and 3 service errors |
| Full revised run | 44/46 | 30/32 general comparisons and 14/14 annexure batches |
| Targeted reruns | 2/2 | Grace period and free-look period, with one additional retry after a Comprehend connection error |

The latest successful responses cover 164 measures and 1,640 plan rows. This combines the full run and targeted reruns. It does not represent a single error-free run.
A separate live planning check with the final instructions routed all 46 questions to the comparison tool. This check verified tool selection only.

- The 32 questions cover all 15 distinct section 3 benefit headings, related schedule amounts and conditions, waiting periods, exclusions where applicable, cost sharing and deductions. The runner checks all ten rows, the cited source and relevant text, winner sets including ties, and agreement between streamed and completed answers. Where only one plan has verified wording, the answer identifies that plan without claiming a comparative win.
- The other 14 questions group up to ten public keys each. They cover all 20 section 12 procedure rows and all 112 section 13 package codes. The check independently calculates each plan's highest published amount across listed columns and verifies its column, source and the cross-plan winners. A published maximum is not a claim decision. The suite does not test every possible column-specific request, direction, paraphrase or combination of member conditions.
- The tests use the production chat service from planning through synthesis, including hosted redaction, Titan embeddings, PostgreSQL hybrid retrieval and Bedrock reranking. They check emitted answer text in-process. HTTP transport and browser rendering are outside this evaluation.

## Failures and corrections

Previously, separate evidence choices for each plan could mix waiting periods, definitions, unrelated table cells and overall coverage. A single requested field and unit now govern the comparison. Operative benefits retain their own source even when the contract has broader restrictions. When terms are qualitative, the answer displays them without creating a numerical ranking. Annual increments and aggregate caps are selected independently of sort direction.

For tables, column headers and other rows could supply unrelated prices. Only published cells from the matched row are scored. Exact public identifiers masked by hosted redaction are matched locally inside retrieved tables. The final two duration questions had gone to document search. The planner instructions now specify how to express duration comparisons in the existing ranking tool.

## Reproduce

This runs paid inference against the configured live services. The default 31-second spacing limits contention with the reranker. Use a fresh output file because results are appended.

```sh
uv run python -m evals.benefits --live --output /tmp/benefit-run.jsonl
uv run python -m evals.benefits --live --output /tmp/benefit-retry.jsonl --only 21 22
```

The evaluator keeps expected winners and source values separate from inference. It exits nonzero if any question fails. Service failures count as failures even when a later attempt succeeds.
