# Agent workflow evaluation

Run from the backend with the local PostgreSQL socket, populated policy index and
public query vectors in `.embedding-cache/eval/vectors.sqlite3`. The runner
rejects an explicit database URL. Missing vectors fail the run without invoking Titan.

```sh
env -u SURAKSHA_DATABASE_URL uv run python -m evals.agents
```

The default run makes no AWS calls. For paid checks only, append
`--live --max-calls 7` for three requests or
`--live --classifier-only --max-calls 5` for the two that exercise intent
classification. Each cap covers Comprehend and Bedrock combined. The runner
uses APAC Nova Lite v1 without fallback. It prints case numbers, timings,
counts and failure categories and exits nonzero on a mismatch.

## Measured results

The offline run passed 39/39 with median 12 ms and nearest-rank p95 39 ms.
It covered seven claim turns, three account checks, four payment questions,
five policy questions, two mixed requests, one classifier follow-up, seven
access checks, three ticket turns and seven recovery cases. All responses
carried no-store. No foreign account identifiers or unexpected ticket writes
were detected. The payment snapshot is fixed at 2026-12-25.

| Live synthetic request | Initial | After classifier prompt change |
| --- | --- | --- |
| Claim decision after submitting discharge papers | Correct owner and status, 2.627 s | Correct, 2.571 s |
| Setu Senior room rent | Refused before retrieval, 2.824 s | INR 5,000 with §4.1, 4.203 s |
| Own sum insured, claim and premium balance | Correct Basic §3 and both live account branches, 2.665 s | Skipped because mixed routing bypassed the classifier |

The initial refusal followed classification. The original label was not captured.
The revised prompt distinguishes public limits from account lookups. The rerun
recorded the validated labels claims and policy. One retest per question
cannot establish model stability, general accuracy or production p95.

Five Comprehend calls used 15 estimated units. Six Bedrock completions used
1,797 input and 111 output tokens. Estimated total **USD 0.001659** before
credits, taxes and infrastructure. No new embeddings. The runner uses Mumbai
first-tier [DetectPiiEntities rates](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/comprehend/current/ap-south-1/index.json)
of USD 0.0001 per [100 characters with a three-unit minimum](https://aws.amazon.com/comprehend/pricing/)
and [Nova Lite rates](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/ap-south-1/index.json)
of USD 0.071 input and USD 0.284 output per million tokens. Update
`estimated_usd` for other regions or rates. Errors without returned usage may
leave billable tokens uncounted.

## Scope

FastAPI TestClient times each POST /chat through response serialization,
excluding login and fixture setup. Mock OTP verification creates real sessions
in a rollback-only schema. MCP tools execute in process. Parallel account
branches share a locked database connection. Policy retrieval reads the local
pgvector index using cached Titan queries, accepting a trailing question mark
for the split coverage clause. The timings exclude embedding latency, network
transport to the API and any external MCP hop.

Only the three live scenarios enable the classifier in the harness, including
their offline counterparts. Offline checks replay sanitized intent labels,
simulate an empty PII detector result and quote the first retrieved chunk.
They exercise routing and validation, not independent model quality. Other
checks use local routing. Failure injection covers unavailable claims and
ticket tools, detector failure, fabricated quotes and partial results.

Scoring checks expected status, route, answer fragments, branch order,
exact catalog citations, record IDs against owner-scoped fixtures, ticket
ownership and retry behavior. A changed claim must refresh immediately.
These targeted checks cannot detect every semantic error or privacy leak.
