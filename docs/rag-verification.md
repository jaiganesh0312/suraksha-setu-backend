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
