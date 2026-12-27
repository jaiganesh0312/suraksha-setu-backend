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

### Extended unseen-question evaluation

At baseline `b8d268d`, 70 new questions were grouped into seven categories
with ten questions each. Every category used every product. A further
20 questions were reserved for a separate evaluation after the fixes.
The sets were frozen before the first run. The normalized question bodies
were distinct from each other, the previous evaluation files and PDF
ground truth after removing product prefixes and punctuation. Topics and
products recur. These are synthetic questions against known policies.

| Suite | SHA-256 |
| --- | --- |
| pdf_broad.json | `248972118b23504d63ccd9be2e88ce2dc469f280f7188e8c68c4a0787d5be16c` |
| pdf_reserve.json | `645232efafb091f3c40dd9d05664da7fb3ec58188bc1f139057e5d9ac76b45a0` |

Use a separate seeded database with the PDF vectors imported. Run
`uv run python -m evals.pdf_independent --broad` or replace `--broad`
with `--reserve`. Add `--live` to enable paid calls. Each run gets a cold
in-memory response cache. The evaluation process sets its guest AI turn
allowance to the number of questions, with no change to service defaults.
Use a fresh test database for each live suite to avoid sharing reservations.
The optional intent classifier stays disabled. The evaluator reports paths,
AWS operations and citations outside the reference set for manual review.

| First attempt on the main set | Offline | AWS enabled |
| --- | ---: | ---: |
| Claims administration | 8 | 9 |
| Contract terms | 7 | 9 |
| Benefits | 10 | 10 |
| Paired clauses | 4 | 6 |
| Comparisons | 10 | 10 |
| Ambiguity | 9 | 9 |
| Rights and obligations | 9 | 8 |
| Total | 57/70 | 61/70 |

The first live attempt included 32 generation responses, 17 fallbacks
after provider unavailability, 20 document responses and one refusal.
Its 59 Comprehend, 59 Titan and 49 Converse operations include failed
attempts. Later runs space requests after Converse to limit bursts.
Scores count the actual HTTP response, including fallback. A pass means
the required original excerpts appeared with correct plan and version,
or an ambiguous question was safely declined or clarified. Extra in-plan
citations are reported separately and can be useful or irrelevant.

The paced main rerun passed 68/70 with 50 generation responses and 20
document responses. No provider fallbacks occurred. The two abstentions
were a question about consent to inspect records and a question about
restoration of the sum insured. Both passed targeted rechecks after the
consent provision could be quoted directly and the grounding check
distinguished restoration from base coverage. Two adjacent checks covered
day care and an ambiguous charge. These four checks passed. This was a
targeted replay, not another independent measurement.

The reserved 20 questions scored 17/20 offline and 19/20 with AWS enabled
on their first run. Ten public clause questions used generation and ten
comparisons used document rendering, with 19 Comprehend, 19 Titan and
10 Converse operations. Both modes missed whether cashless refusal implies
claim rejection. Offline also missed policy amendments and restoring
depleted cover. The follow-up changes distinguish implications from
definition requests and extend the vocabulary for endorsements and
restoration. All three affected questions passed targeted AWS-enabled
rechecks. The reserved set has now moved into offline regression tests.

A final confirmation set across all ten products uses
`uv run python -m evals.pdf_independent --confirmation` and the same
optional `--live` flag. Its SHA-256 before execution was
`e526fabd213e881d9377272a8d814b987dc174c74bcbae61d86074909a3d9025`.

Confirmation scored 9/10 in each mode on first use. Offline only returned
the settlement clause when asked about the reimbursement submission deadline
as well. Live selection abstained on automatic termination after exhaustion
of cover. The follow-up change recognizes reimbursement documents and checks
the explicit exhaustion language in the termination provision. The base
benefit and restoration still require separate grounding when requested.

After those corrections a separate ten-question audit was frozen across
all ten plans. Use `--audit` with the same evaluator. Its SHA-256 was
`f7d6ecc465820d80ea38829c424556effc70176714571c6820a0fe581fbdeb97`.

The confirmation replay passed 10/10 in each mode. The independent audit
also passed 10/10 in each mode on first use. In AWS mode, six audit answers
used generation and four used document rendering, with nine Comprehend
requests, nine Titan requests, six Converse requests and no fallback.
The extra references were one schedule and two fraud clauses alongside
the requested moratorium provisions. All belonged to the requested plans.
No audit result was used to adjust the application. Ten audit questions
are insufficient to estimate accuracy across real customer requests.

### Hundred-question evaluation and independent verification

The application baseline was `87cb59f`. The new evaluation has ten groups
of ten, each covering every product. A separate 30-question verification
set spans the same products with new wording. Questions were authored from
the fictional policy wording, with expected sections and first-sentence
anchors saved separately from the HTTP message. The scorer requires the
whole matching versioned excerpt in the answer. The ambiguous cases require
a clarification or abstention with no citations. Related topics repeat.
This is a check on unseen questions about known policies.

| File | SHA-256 frozen before first run |
| --- | --- |
| pdf_century.json | `2ecc791fd15420ef7585d20aa2f729a9bc4210e8f66f3a5cc1d67a59ffc2d5cd` |
| pdf_blind.json | `16b20b579b60e018fb13391ae5986bbf5b59adf71d69652a30ca06d5d0428726` |

Run `uv run python -m evals.pdf_independent --century` or use `--blind`
for the verification set. Add `--live` only for an authorized paid run
with an isolated seeded database, imported vectors and a new guest budget.
The service uses local rendering when appropriate, including comparisons.
No expected section or answer is passed to retrieval.

| First run | Offline | AWS enabled |
| --- | ---: | ---: |
| Definitions | 2 | 9 |
| Exclusions | 10 | 10 |
| Continuity | 9 | 10 |
| Benefit terms | 9 | 10 |
| Claims | 9 | 10 |
| Paired clauses | 9 | 9 |
| Administrative comparisons | 10 | 10 |
| Coverage comparisons | 9 | 9 |
| Policy wording | 8 | 10 |
| Ambiguity | 9 | 9 |
| Total | 84/100 | 96/100 |

The first AWS-enabled run used 89 Comprehend, 89 Titan and 68 Converse
operations. There were 68 generation paths, 31 document paths, one refusal
and no provider fallbacks. It missed the policy year definition, refused
a public claim-free benefits question, abstained on a comparison of
different benefit types and guessed a subject for an unspecified option.

Review identified a fifth issue outside the pass criteria. The dental
answer included a cosmetic surgery citation because both provisions
mentioned accidents. Retrieval now filters unrelated exclusions when the
question identifies a specific exclusion. The review also found that a
longer definition title could hide a separately requested shorter title.
Glossary lookup now resolves each mention separately. The last overlap
refinement was unit tested during the verification run and did not use
verification labels.

The 16 distinct main cases missed in either mode and the dental question
were replayed with AWS enabled. An experimental prompt still included
the extra citation and caused an abstention on endorsements. That prompt
was reverted. Both cases passed a targeted rerun with just the requested
citations. The automated offline regression exercises all 100 cases.
These targeted live checks do not constitute a second full live run.

| First attempt on separate verification set | Offline | AWS enabled |
| --- | ---: | ---: |
| Interpretation | 10/10 | 10/10 |
| Paired clauses | 10/10 | 10/10 |
| Comparisons | 10/10 | 10/10 |
| Total | 30/30 | 30/30 |

Every verification question used Comprehend and Titan in the live run.
Twenty used Converse for evidence selection. The ten comparisons were
rendered from retrieved documents. There were no provider fallbacks.
Two additional in-plan references defined migration and portability
alongside the waiting-period credit provision. No wrong-plan citations
were observed. Comparing the glossary result lists before and after the
overlap refinement gave identical lists for all 40 question/product pairs.
This result measures evidence coverage on fictional wordings. It does not
measure completeness of reasoning or general accuracy on real policies.

## Policy layouts and customer language

The [HDFC ERGO wording](https://customer-portal-assets.hdfcergo.com/documents/PolicyWordings_myOptimaSecure-318158523271.pdf#page=1)
informed the nested definitions, base benefits, optional covers and exclusions.
The [CMS sample benefits summary](https://www.cms.gov/files/document/samplecompletedsbctemplateaccessibleformatpdf.pdf#page=2)
informed the network columns and conditions. Both five-page PDFs and all
questions are fictional. The sources supplied layout examples only.

Regenerate the fixtures with
`uv run --no-project --with reportlab==5.2.0 evals/build_wordings.py`.
Review the sidecars when onboarding a different wording. With
`wrap_last_column` enabled in column layout, a continuation must start at
the previous row's final cell position on the same page. A repeated header
ends the row. Other wrapped columns, scanned pages and merged cells require
separate review. Section-specific `search_phrases` guide local routing and
are excluded from excerpts and embedding text.

Use an isolated seeded test database with the original ten PDF vectors
cached, a working Redis instance and Poppler. The first command below
can make up to 20 paid Titan calls. Each live suite can incur further charges.

```bash
POLICY_PDF_DIR="$PWD/evals/wordings" uv run python -m app.rag.pdf_vectors --max-calls 20
export POLICY_PDF_DIR="$(mktemp -d)"
ln -s "$PWD"/../files/all_policies/*.pdf "$PWD"/evals/wordings/*.pdf* "$POLICY_PDF_DIR"/
export POLICY_HNSW=1
uv run python -m app.rag.pdf_vectors --import-cache
# Repeat with field and schedule, each in its own seeded test database.
uv run python -m evals.pdf_independent --layouts
uv run python -m evals.pdf_independent --layouts --live
```

Both PDFs initially failed on wrapped conditions. After parsing was fixed,
the 40-question suite scored 30 offline and 34 with AWS enabled. Local
phrase routing and topic updates raised these to 40 and 39. The selector
then received guidance that a stated visit count answers a frequency question.
The final run passed 40/40 in both modes, including one question per original
policy. The live run used 27 Comprehend calls, 27 Titan queries and 24
Converse selections. Sixteen answers or clarifications used the document
path. Two answers included an additional in-plan citation.

The first fresh set covered the two new plans. On its first use it scored
19/20 offline and 19/20 with AWS. A rollover question about physiotherapy
produced an offline abstention and an irrelevant nursing clause on the live
path. Generic overlap was too weak to retain the service row. A sidecar
can now name the first column with `row_label_column`. A unique exact
label gets priority in nonnumeric searches. This bypass is disabled for
multiple matches and duplicate labels. A second set of 12 new questions
targets service conditions, contrasting renewal rules and comparisons.

The 20-case rerun passed offline and with AWS (10 Converse selections,
10 document responses). The new 12-case set passed offline. The first
AWS-enabled attempt shared the previous suite's guest meter and fell
back twice without any AWS calls. The runner correctly rejected that run.
In a fresh isolated database the same 12 cases passed with 10 local
table answers and two live Comprehend, Titan and Converse paths. Neither
successful rerun had extra citations or fallbacks.

The score checks source version, exact excerpts, plan scope and required
evidence in the answer. It cannot establish complete reasoning, performance
on unreviewed insurer documents or accuracy on real customer traffic.
The fixtures and questions are now public regression material.

## Public insurer wording benchmark

This isolated evaluation used eight complete provisions from HDFC ERGO's
[my: Optima Secure](https://customer-portal-assets.hdfcergo.com/documents/PolicyWordings_myOptimaSecure-318158523271.pdf#page=12)
(pages 12–13 and 16) and five from its
[Hospital Daily Cash Rider](https://customer-portal-assets.hdfcergo.com/documents/hospital-daily-cash-pw-394399241366.pdf#page=5)
(pages 5–7). The benchmark treats the wordings as independent documents.
It makes no assumption that these products can be bought together.

The PDFs, transcripts and embeddings stay outside the repository. The
extractor pins the PDF and extracted text hashes, reads reviewed Poppler
line spans and retains cross-page clauses without running headers. The UIN
identifies the wording version. Section IDs in the test cases identify a
single complete clause each. Empty match strings mean the entire cited
excerpt must still appear verbatim in the answer. The scorer checks plan,
version, section and source text and separately reports additional citations.
It measures evidence selection, not the correctness of claim decisions.

| Set | First offline | First AWS-enabled | Follow-up |
| --- | ---: | ---: | --- |
| main | 9/14 | 7/14 | Full rerun 14/14 in both modes, 13 Converse calls and one comparison |
| extended | 11/12 | 11/12 | Renewal pricing case passed a targeted live rerun |
| holdout | 9/10 | 9/10 | Different offline and live misses, both passed targeted live reruns |
| confirm | 10/10 | 10/10 | Fresh after fixes, ten Comprehend, Titan and Converse calls each |

The extension informed payment routing and counts as development data.
The first holdout exposed numbered heading mismatches offline and an
overly strict balance check on a named benefit live. The final offline
run passed all 36 earlier cases plus the ten new ones. The three targeted
live reruns and the final fresh set had no extra citations or fallbacks.
Only one insurer and a reviewed subset of two wordings were exercised.
All customer questions were authored for testing. Results do not establish
performance on full contracts, real traffic or new document layouts.

### Reproduction

Save the linked PDFs as `health.pdf` and `cash.pdf` in a fresh scratch
directory. Use a disposable seeded PostgreSQL database with pgvector,
the standard application schema and isolated Redis. Set `work` to the
absolute scratch path. The following prepares the catalog once. Embedding
can incur up to 13 paid calls.

```bash
uv run python -m evals.public_wordings "$work"
export POLICY_PDF_DIR="$work/catalog"
export POLICY_HNSW=1
uv run python -m app.rag.pdf_vectors --cache-dir "$work/vectors" --max-calls 13
```

For each suite (main, extended, holdout, confirm), use a separate test
database to isolate guest quotas. The live command incurs AWS charges.
Check the category counts, paths and AWS operations in the output.

```bash
uv run python -m app.rag.pdf_vectors --cache-dir "$work/vectors" --import-cache
uv run python -m evals.pdf_independent --public confirm
uv run python -m evals.pdf_independent --public confirm --live
```

## Full contracts from two insurers

The isolated benchmark processes the complete PDFs linked below. It uses
fictional customer questions and keeps insurer files, transcripts and
embeddings outside the repository and production catalog.

| Public wording | PDF pages | Body lines | Titan vectors |
| --- | ---: | ---: | ---: |
| [HDFC ERGO my: Optima Secure](https://customer-portal-assets.hdfcergo.com/documents/PolicyWordings_myOptimaSecure-318158523271.pdf) | 69 | 3,019 | 162 |
| [Tata AIG Auto Secure compulsory personal accident for owner-drivers](https://www.tataaig.com/s3/Auto_Secure_Compulsory_Personal_Accident_Owner_Driver_Base_Policy_Wording_2e4af18337.pdf) | 11 | 751 | 21 |

The benchmark pins PDF and Poppler raw-text hashes. It checks every page
number and UIN, removes repeating mastheads, masks contact patterns and
retains the nonempty body lines in order, including annexures. The HDFC
landscape appendix has a different masthead. Reviewed boundaries and
numbered definitions allow clauses to continue across pages. A locator
such as p13-L3 means page 13, third body line after the masthead. A
separate comparison of all parsed passages with the masked body streams
matched 3,770 lines. PostgreSQL import verified 183 embeddings, with
49,212 input tokens in the Titan cache.

### Results

| Set | First offline | First AWS-enabled | Follow-up |
| --- | ---: | ---: | --- |
| main | 9/12 | 12/12 | Full rerun passed both modes after glossary and local routing changes |
| holdout | 9/10 | 10/10 | Narrowed migration labels after a broad label interfered with moratorium questions |
| boundary | 5/8 | 7/8 | Fixed glossary lookup, regional procedures and public contribution routing |
| confirm | 5/6 | 6/6 | Scoped two expense amendments to the named Lite variant |
| variants | 6/6 | 6/6 | Fresh after changes, no extra citations or fallbacks |

The final offline run passed all 42 questions. Live rechecks after the
initial suites targeted affected questions. The last six used Comprehend,
Titan and Bedrock Converse on every turn. A live domestic cashless-care
recheck dropped the foreign procedure but still included three additional
in-policy references, including home care. The scorer checks the expected
passage, anchor, exact excerpt, version and plan. Extra in-plan references
are reported separately. A passing score does not establish minimal
citations or correctness of an individual claim decision.

The two PDFs have text layers. Reviewed line boundaries, routing labels
and variant annotations are specific to these editions. The benchmark
does not establish zero-configuration ingestion, OCR quality, faithful
reconstruction of every multi-column benefit table or comprehensive
variant handling. Poppler can concatenate words and flatten columns.

### Reproduction

Save the PDFs as `health.pdf` and `auto.pdf` in a fresh directory and
set `work` to that absolute path. Use isolated seeded test databases
with pgvector and Redis as above. Run preparation once. Titan generation
and live evaluation incur charges. Two service interruptions occurred
during embedding. Rerunning with the same cache resumed the missing inputs.
The interval paces submissions without automatic retries.

```bash
uv run python -m evals.full_contracts "$work"
export POLICY_PDF_DIR="$work/catalog"
export POLICY_HNSW=1
uv run python -m app.rag.pdf_vectors --cache-dir "$work/vectors" --max-calls 183 --interval 1.2
```

Repeat the following in a fresh test database for each suite to separate
guest limits. Replace variants with main, holdout, boundary or confirm.

```bash
uv run python -m app.rag.pdf_vectors --cache-dir "$work/vectors" --import-cache
uv run python -m evals.pdf_independent --contracts variants
uv run python -m evals.pdf_independent --contracts variants --live
```

## Automatic PDF staging

The mixed-page benchmark uses the same two pinned public editions as the
full-contract benchmark. It renders three original pages at 300 dpi and
replaces them with image-only pages. The OCR engine gets no text layer on
those pages. These are clean raster simulations. No historical photocopies,
handwriting or camera captures were evaluated.

| Document | Pages | Image-only pages | Structured rows | Indexed passages |
| --- | ---: | --- | ---: | ---: |
| [HDFC ERGO Optima Secure](https://customer-portal-assets.hdfcergo.com/documents/PolicyWordings_myOptimaSecure-318158523271.pdf) | 69 | 37 | 41 | 110 |
| [Tata AIG Auto Secure](https://www.tataaig.com/s3/Auto_Secure_Compulsory_Personal_Accident_Owner_Driver_Base_Policy_Wording_2e4af18337.pdf) | 11 | 2, 5 | 21 | 32 |

The directory CLI inferred both identities. For repeatable customer prompts
the live benchmark used short public titles. No manual line boundaries,
question aliases or section maps were supplied. The generated transcripts
and descriptors matched on repeat extraction. Page locators identify prose,
and p63-t1-r2 identifies the second data row of the first accepted table on
page 63. Headings and table column labels are retained with the values.

Local OCR recovered all four percentages on the scanned injury table.
The digital plan chart retained the separate columns for the two global
plans and the Lite variant. The importer flagged 23 pages for review,
including the three OCR pages. Some grids were lists without a header.
The final extractor requires a bold native header and consistent body
geometry before converting a grid. Unresolved content remains page text.
The audit is a review aid. It cannot certify all cell values or the
association of conditions across pages.

### Customer queries

The first offline main run scored 9/10. Matching consecutive subject words
separated the one-limb and two-limb rows. The main live run passed 10/10
with extra in-plan citations. A subsequent filter reduced unrelated rows
but regressed to 9/10 on a repeated live run by confusing a filing deadline
with a benefit period. Restricting the filter to one source table restored
both affected queries on a targeted live recheck.

The first holdout passed 8/8 offline and live. After the final fix a second
fresh set passed 6/6 offline and live. All 14 holdout responses used
Comprehend, Titan and Converse, without extra citations or provider fallback.
The final offline rerun passed all 24. Each score requires the full
versioned source excerpt and an expected text anchor. The score does not
measure answer brevity or the accuracy of every cell in the contract.

### Reproduce the evaluation

Save the original PDFs as `auto.pdf` and `health.pdf` under a fresh absolute
`work` directory. Use the prerequisites in the README. The input builder
uses only the prior source hashes, titles, UINs and page counts. It ignores
the reviewed clause boundaries. The application needs a seeded isolated
PostgreSQL test database with pgvector and isolated Redis. The embedding
and live steps incur AWS charges.

```sh
uv run --group onboarding python -m evals.automatic_inputs "$work"
export POLICY_PDF_DIR="$work/mixed/catalog"
export POLICY_HNSW=1
# Review the generated transcripts and page reports before hosted calls.
uv run python -m app.rag.pdf_vectors --cache-dir "$work/vectors" --max-calls 142 --interval 1
uv run python -m app.rag.pdf_vectors --cache-dir "$work/vectors" --import-cache
uv run python -m evals.pdf_independent --automatic main
uv run python -m evals.pdf_independent --automatic main --live
```

Repeat the import and evaluation with separate guest quotas for holdout
and confirm. The 142-vector budget is for a clean run on the final catalog.
Development also embedded superseded passages. Counts may vary with OCR,
Poppler and rendering versions.
