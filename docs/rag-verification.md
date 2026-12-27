# Retrieval and chat verification

All tests in this batch used local data, cached vectors or simulated hosted responses.
No additional Bedrock or Comprehend calls were made.

## P0 — Scope, metadata and retrieval

The local database has 1,252 vectors for 13 product IDs. Of these, 1,192 belong to
the ten supplied PDF wordings. The remaining 60 belong to the original Markdown
plans. The full-text GIN and cosine HNSW indexes are present. The database was
returned to its original stopped state after inspection.

On 71 scoped searches from the cached Markdown query sets, the top five in
indexed mode overlapped 355 of 355 exact neighbors. The measured p95 was
2.13 ms for the indexed-mode database call. This measures the local query
path, including any planner-selected scan. It excludes embedding, model,
network and end-to-end HTTP latency. The sample is too small to establish
performance at production scale.

Tests also exercise a vector hit absent from the lexical list, rejected stale
versions, a renumbered exclusion, mixed-format product comparisons and a
new product registered from a text file and a JSON descriptor.

## P1 — Grounding and calibration

The cosine threshold is a candidate filter before reciprocal rank fusion.
With a 0.54 cutoff, the 39 numbered prompts retained at least one relevant
clause each, but only 13 of 26 challenge prompts did. At 0.34, the corresponding
counts were 39 and 25. Relative to 0.25, the candidate counts fell from 725 to
487 and from 400 to 200. Both datasets were used during tuning. These figures
are not recall at a fixed rank. The PDF query questions do not have cached
Titan query vectors, so transfer of the cutoff to PDF searches remains unverified.

The supplied PDF evaluation found a matching product and section in the top
five for 162 of 162 single-product positive questions. All 10 unsupported
queries returned no lexical evidence. All four comparison summaries contained
the reference values. These scores do not establish full answer correctness.
Reference labels are used only by the scoring code.

## P2 — Additional evaluation and operations

| Offline chat checks | First run | After tuning |
| --- | ---: | ---: |
| Original paraphrases, product and expected text | 8/12 | 12/12 |
| Additional wording variants | 6/8 | 8/8 |
| Refusal and abstention controls | 4/4 | 4/4 |

The first set exposed vocabulary and filler-word handling gaps. The second
revealed a worked claim illustration being selected for an ICU benefit and
a missed entry-age paraphrase. Both sets are now regression checks. Reserve a
separate blind set for any future claims about generalization.

The integration harness used isolated Redis and PostgreSQL instances with
the full cached corpus. It covers cache privacy, worker coordination, queue
isolation, AWS backpressure, stale data, version boundaries, and server-side
validation of generated IDs. The new semantic prompts were tested with mock
responses. Their live quality, latency and cost remain unmeasured.

## Reproduce

Run in the backend directory with local PostgreSQL, pgvector 0.8+, Poppler,
the cache files and the supplied policy folder. Point the test URLs at isolated
services. Seed fictional accounts and load the cached snapshots before the suite.

```sh
uv run python -m evals.calibrate
uv run python -m evals.index_check
uv run python -m evals.pdf_recall
uv run python -m evals.paraphrases
TEST_PGVECTOR=1 TEST_REDIS_URL="$ISOLATED_REDIS_URL" uv run python -m pytest -q
```

### Cached question transfer to PDF prose

Run `uv run python -m evals.pdf_transfer` with both local embedding caches.
This offline diagnostic forces each PDF scope for 15 existing Setu questions
across five topics. The original product names remain in both text and vectors.
It compares lexical search, exact cosine and production fusion before support
expansion. It bypasses routing, approximate search and answer generation.
These are repeated templates, so the scores cannot establish performance on
unseen customer questions.

Of 150 pairs, six lacked a matching benefit heading for pre- or
post-hospitalisation in the lump-sum product. They are reported separately
and do not measure abstention. On the 144 eligible pairs, lexical retrieval
ranked the target first 144 times. Dense and hybrid each ranked it first 131
times. All 13 misses for each method involved pre-existing diseases. All
three methods returned the target in the first five for every eligible pair.
Keep separate evaluation questions for validating any ranking changes.

### Fresh synthetic questions

Run `uv run python -m evals.pdf_probes` offline after populating the query
cache with `uv run python -m evals.pdf_probes --max-calls 6` (paid Titan).
Six fresh questions used 83 input tokens. Replaying cached vectors reproduced
the results. The same forced-scope and heading limitations apply as above.
Two pairs lacked target headings. Across 58 eligible pairs, lexical ranked
the reference first in 19 and within five in 28. Dense scored 27 and 48,
and hybrid scored 27 and 46 respectively. Hybrid missed first place on all
co-payment and post-discharge probes and 12 of 20 existing-condition pairs.
This measures heading retrieval only. Inspect alternative valid evidence
before interpreting misses as incorrect answers.

### PDF reranking and live selection verification

After fusion, PDF retrieval can promote a matching operative heading using
contextual vocabulary in `data/policy_topics.json`. A high-ranked definition
also supplies a heading for finding the corresponding benefit in the same
scope. The selector rejects a definition alone when the corresponding rule
is present, except for definition requests. This is a metadata-assisted
reranker. No new embedding model was trained.

The ranking diagnostics now use 20 lexical candidates as in the service
and exclude definitions from benefit hits. With the reranker disabled,
the six synthetic questions scored 27/58 first and 46/58 within five.
With it enabled they scored 58/58 on both. The transfer set scored 144/144
on both. These are development regressions with repeated templates. They
do not estimate general customer accuracy or test routing.

Run `uv run python -m evals.pdf_live --live` only against an isolated seeded
database with the imported vectors and an authorized AWS account. This
makes paid requests. The harness uses an empty in-memory response cache,
enables PDF vectors and document selection for the run, and disables the
optional intent classifier. Five synthetic HTTP questions across three
products exercised Comprehend PII detection, Titan embedding, pgvector HNSW,
and Nova Lite source-ID selection. The application renders verified wording.
The first run passed four of five. Invalid JSON caused a safe abstention.
After prompt changes and tightening checks for extraneous references, all
five returned the expected plan, section, condition and complete excerpt.
The cases were used during debugging. This smoke test provides limited
coverage and model responses can vary.

### Independent HTTP evaluation across ten policies

Application revision `f732476`. The 25 synthetic questions and references in
`evals/pdf_independent.json` were frozen before running either mode
(SHA-256 `12acbe2fbc3058ee27c597ce6795bb278bbd9b7d98cfe38cef7b1bd31beec002`).
The questions were written from the policy texts and include topics previously
tested. This is a new question set, not an external audit or an unseen corpus.
No application tuning took place during the evaluation.

Run `uv run python -m evals.pdf_independent` for the offline baseline.
Add `--live` for paid AWS evaluation with a seeded isolated database and
imported PDF vectors. Both use a fresh local response cache and disable the
optional intent classifier. Only the question goes to the HTTP endpoint.
The command reports misses without treating them as infrastructure errors.

| Category | Offline | AWS enabled |
| --- | ---: | ---: |
| Ambiguous standalone questions | 6/10 | 8/10 |
| Competing clauses and exceptions | 0/10 | 7/10 |
| Two- and three-product comparisons | 5/5 | 5/5 |
| Overall | 11/25 | 20/25 |

Ambiguity requires clarification or abstention without citations. All eight
live successes were abstentions. Other cases require an answered status,
the expected plans and clauses, exact versioned source excerpts and the
complete requested excerpts in the answer. This checks evidence coverage,
not the correctness of every inference or the clarity of the explanation.
A first scorer version omitted schedule rows from the source inventory.
After including tables, the offline suite and all four affected live-mode
cases were replayed. Those four were local routes with AWS blocked on replay.

The live run made 20 Comprehend PII requests, 20 Titan embedding requests
and 11 Bedrock Converse requests. Comparisons used deterministic rendering,
with two vector lookups and three local schedule lookups. No wrong-plan
citations were observed. Case numbers follow the order within each category.

| Live miss | Observed behavior |
| --- | --- |
| Ambiguous 3, GRP09 | Chose section 14 without knowing what “the other one” meant. |
| Ambiguous 5, MAT04 | Returned both hospitalisation clauses without a referent. |
| Conflict 1, AAR01 | Included the initial wait but missed the cataract accident exception. |
| Conflict 4, KUT02 | Abstained on the general and hernia waiting periods. |
| Conflict 6, MDH07 | Returned the schedule and prior illness wait but missed the specified disease wait. |

Offline, ambiguous cases 3, 5, 6 and 9 received answers. Conflict cases
4, 5 and 7 abstained and the other seven lacked required evidence.
Prioritize clarification for missing context and evidence retrieval for
each part of a question. Keep this set as a regression benchmark once used
for fixes and reserve fresh cases for the next independent measurement.

### Clarification, exception and schedule follow-up

The PDF path now asks for a missing subject before hosted retrieval. It
uses document headings, vocabulary and enumerated exceptions to retrieve
multiple requested clauses independently. Exact table constraints remain
local. Schedule rows can link to operative clauses outside the candidate
shortlist. When generation succeeds, the application includes requested
source clauses that the model omitted. Abstentions remain abstentions.

Run `uv run python -m evals.pdf_independent` for the original 25 cases.
Use `--fresh` or `--holdout` to select the two subsequent sets. Add
`--live` for paid AWS evaluation. Both new sets span all ten products.
Each was written and frozen before its own first run, with the same
source and excerpt checks as the original evaluation.

| First run | Offline | AWS enabled |
| --- | ---: | ---: |
| Fresh ambiguity | 7/10 | 8/10 |
| Fresh competing clauses | 9/10 | 9/10 |
| Fresh comparisons | 4/5 | 4/5 |
| Fresh total | 20/25 | 21/25 |
| Subsequent holdout ambiguity | 3/3 | 3/3 |
| Subsequent holdout competing clauses | 4/4 | 4/4 |
| Subsequent holdout comparisons | 2/3 | 2/3 |
| Subsequent holdout total | 9/10 | 9/10 |

The fresh run exposed vague references resolved by ordinary verbs, an
offline omission of reimbursement paperwork, rejection of an enhanced
sum-insured waiting provision and a public comparison misclassified as
a private payment question. The subsequent holdout found a different
failure. A question about co-payment rates and age cutoffs retrieved
unrelated procedure and premium tables. The last change promotes the
named benefit when those tables lack the requested heading and there is
no numeric constraint.

First-run scores are retained because the misses guided changes. All three
sets are now regressions. These synthetic probes measure evidence inclusion
and safe ambiguity handling. They cannot establish that every cited clause
is necessary or that the answer correctly resolves every legal interaction.
The service may render answers locally in live mode. The first fresh run
made 18 Comprehend, 18 Titan and 13 Converse calls. The first subsequent
holdout made four Comprehend, four Titan and three Converse calls.

Final regression verification passed 60/60 offline and 60/60 with AWS
enabled across the three sets. The final AWS-enabled replay used 30
Comprehend calls, 30 Titan calls and 22 Converse calls. The remaining
requests used local paths. The full suite passed 434 tests with temporary
PostgreSQL, pgvector HNSW and Redis. The two first-run evaluations above
remain the independent measurements for their respective revisions.
