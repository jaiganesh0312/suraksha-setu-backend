# SurakshaSetu backend

FastAPI public policy Q&A, policy ingestion and mock customer accounts for a fictional health insurance copilot.
From the repository root, use Python 3.12+ and uv.

```sh
uv sync --locked
uv run python -m app.rag.chunk
uv run python -m pytest -q
uv run fastapi dev app/main.py
```

## Hosted chat for the ten policy PDFs

Set `POLICY_DOCUMENTS_ONLY=true` (default), `CHAT_ENABLED=true` and `LLM_ENABLED=true`.
Set `LLM_MODEL_ID` for Bedrock Converse tools and `CHAT_SYNTHESIS_MODEL` for
ConverseStream. The latter defaults to APAC Nova Pro. Amazon Rerank v1 runs
in `CHAT_RERANK_REGION` (default us-west-2). Review regional data transfer
before enabling hosted chat. Comprehend receives locally masked questions.
Only redacted questions and public wording go to retrieval and generation.
Member tools use the verified session and render account data locally. Only cited standalone guest policy answers are eligible for the five-minute cache.
The key hashes the normalized question, plan scope, model settings and document revisions.
Authenticated requests, saved history and locally detected private questions skip lookups.
Detector-redacted inputs, account tool results and abstentions never populate the cache.
Cache hits use no model calls or AI quota. With healthy Redis, one worker holds
a 195-second lease for a cold key. Other requests check for the answer with
backoff and can take over after the lease is released without a result. They
wait up to 170 seconds before returning a retryable 503 within the proxy's
180-second deadline. A Redis outage falls back to independent local caches.
Claims and ticket creation
remain separate from the four hosted read tools.

Hosted retrieval always uses its own HNSW index. The legacy settings
`POLICY_HNSW` and `CHAT_INTENT_MODEL_*`
have no effect on hosted answers. The startup log identifies this mode.
For claim storage, grant the service permission to read, write and delete
objects under the private bucket's `claims/` prefix. Failed transactions
attempt to remove staged uploads. Monitor rollback failures and reconcile
orphan objects after outages or process crashes.

Use PostgreSQL with pgvector 0.8+ and the existing database connection settings.
The dry run reports missing Titan vectors. Set the call limit to the approved
count before publishing. Each successful vector is cached locally. Throttling
pauses ingestion for 30 seconds. Publication replaces only `policy_children`
in one transaction. Republish after changing PDFs or chunking.

```sh
uv run python -m app.rag.production
uv run python -m app.rag.production --max-calls 2559 --publish
uv run python -m evals.production --live
```

The last command incurs model charges. Recall uses the plan and section of
the same child, with annexure names matched to headings. Grounding checks
the expected wait in both answer and cited excerpt across all ten products.
Five paired comparisons require the correct value and citation in each cell.
Payment and adversarial isolation probes use live routing with fixture reads.
Run the database tests with `TEST_PGVECTOR=1` for owner-scoped SQL checks.

POST JSON to `/chat` as before. Send `Accept: text/event-stream` to receive
JSON-encoded `delta` strings and an authoritative `done` response object.
Replace provisional text on completion and discard it on `error` or disconnect.
A missing or stale index or failed reranker makes the hosted request unavailable.
With generation disabled or the legacy Markdown catalog enabled, the existing
local and compatibility paths still apply. Older optional retrieval settings
below describe those paths.

GET /health returns `{"status":"ok"}`. Chunking and tests run offline once dependencies are installed.

## Public policy wordings

Set `CHAT_ENABLED=true` and install Poppler's `pdftotext`. The default folder is
`../files/all_policies` relative to the backend root. Override it with
`POLICY_PDF_DIR` before starting the service. Keep one current file per product,
named `CODE_Product_Name.pdf`. The parser expects the supplied synthetic layout,
including its cover reference, wording version, numbered clauses and table headings.
The source PDFs remain outside this repository.

Ask `POST /chat` with `{"message":"What co-payment applies in Kutumb Shield?"}`,
`{"message":"AAR01 room rent limit?"}` or `{"message":"Which policies cover maternity?"}`.
Named PDFs and general “Which policy…” questions search public PDF wordings locally.
Use “Which plan…” for Setu comparisons. PDF products are reference material only.
They do not change eligibility, checkout, member policies or claims.

Each worker builds a lexical index on first use and reloads changed files by modification time.
By default PDF retrieval uses no hosted inference or embeddings. Answers show source clauses and
table rows, including all available sum insured columns. A saved conversation can reuse
recent public citation metadata for follow-ups. Private turns stop that lookup.

Run `uv run python -m evals.pdf_recall` to evaluate the supplied JSONL separately.
A section hit requires the requested product and a matching section, subsection or named
annexure within five results. Comparison scoring checks inclusion of reference values.
These checks do not establish answer accuracy or generalization to other layouts.

### Document ingestion and hybrid retrieval

Run `uv run python -m app.rag.pdf_vectors` for a cache-only inventory.
This reads the PDF prose, excludes structured table rows and reports missing
embeddings. No evaluation file is used. The supplied ten files have 1,192
distinct prose inputs.

For a budgeted Bedrock run, append `--max-calls N` with an approved ceiling.
If the missing count exceeds N the command stops before making any calls.
Completed vectors are cached individually so interrupted runs can resume.
Once all vectors are cached, run `uv run python -m app.rag.pdf_vectors --import-cache`
against the configured pgvector database. This replaces only the supplied product
versions in a single transaction. Re-run the inventory and import when wording changes.

With `CHAT_PDF_VECTORS=true`, `CHAT_ENABLED=true` and `LLM_ENABLED=true`,
the document path checks the selected snapshots, redacts the question and requests
one Titan vector across all scopes. The same rank fusion and scope validation run
for Markdown and PDF evidence. Dense retrieval searches the full eligible scope
independently of lexical matches. Exact table lookups and numeric queries stay
local. Incomplete snapshots and provider outages use the offline path.

`CHAT_DOCUMENT_SELECTION=true` additionally enables a paid selection call on
single-product prose. The model can select IDs or abstain. The server verifies
scope, renders source wording and composes summaries from corresponding cells
or verified statements. Unrecognized formats fall back to the source text.
`CHAT_INTENT_MODEL_ENABLED=true` lets a classifier suggest a known public topic
and resolve a reference from the last three eligible redacted public turns in
an owner-verified conversation. The backend binds the current product, version
and heading. Private turns stop the lookup. Explicit account and ticket actions
remain in deterministic code. Each enabled hosted stage can incur charges.

### Add a new product without Python edits

Place a fictional public PDF, Markdown file or UTF-8 transcript in `POLICY_PDF_DIR`.
Use a separate draft JSON file outside the catalog. For example, a source with
two unnumbered headings could use the following metadata.

```json
{
  "plan_id": "LAKE01",
  "plan_name": "Lake Cover",
  "version": "2.0",
  "aliases": ["Lake Essential"],
  "headings": {"Emergency transport": "B", "Conditions": "C"},
  "topics": {"B": "ambulance", "C": "restrictions"},
  "related": {"ambulance": ["restrictions"]},
  "layout": "columns"
}
```

```sh
uv run python -m app.rag.onboard --schema
uv run python -m app.rag.onboard "$POLICY_PDF_DIR/lake.pdf" --metadata draft.json
uv run python -m app.rag.onboard "$POLICY_PDF_DIR/lake.pdf" --metadata draft.json --register
```

The first two commands are read-only. Review the preview against the source before
registration. The last creates `lake.pdf.json` without overwriting an existing
descriptor. Use a new version for changed wording. Keep a single current product
per code. Run the vector inventory and import again for hosted retrieval.

Omit `headings` to detect numbered headings, Markdown headings or page citations.
Choose `columns`, `flow` or `reading_order` for Poppler extraction. Configure
`skip_pages` (one-based), `ignore_lines` and `table_headers` for other layouts.
For example, `"table_headers": [["Area", "Limit"]]` recognizes rows separated by
pipes or at least two spaces. Check multi-line cells manually. Use only public wording as input.

### Automatic PDF staging

Install Poppler (`pdftotext`) and Tesseract with English language data on
the host. The optional onboarding group adds PDF extraction and rendering.
Supply one PDF or a flat directory of public PDFs and a new output path.

```sh
uv run --group onboarding python -m app.rag.onboard policies/ --auto staged/
uv run --group onboarding python -m app.rag.onboard policy.pdf --auto single/ --name "Example Cover"
```

The command works locally and leaves the live database untouched. Directory
mode infers each product title and uses the UIN as both identifier and edition.
For an ambiguous title use `--name` on a single PDF. For missing or conflicting
UINs use a reviewed identity descriptor with `--metadata` instead. Use the
manual workflow for custom headings or page exclusions.

Inspect `audit.json`, especially pages with `review` set, against the PDFs.
Check OCR digits, table headers, continued clauses and personal information
before indexing. OCR is English only. Straight ruled grids and regular
digital tables have structured support. Skew, broken rules, complex merged
body cells and borderless layouts can require correction. Unsupported
digital layouts may be retained as plain text. A staging error leaves no
partial catalog. Point `POLICY_PDF_DIR` at the reviewed staging directory
for a separate evaluation or copy the reviewed transcript and its adjacent
descriptor together into your catalog. Check for duplicate aliases first.
See [validation and limitations](docs/rag-verification.md#automatic-pdf-staging).

### Runtime limits and verification

Set process environment variables `CHAT_CONCURRENCY` (default 16) and
`AWS_INFERENCE_CONCURRENCY` (default 8) before starting a worker. Async chat
runs blocking SDK and database work under a separate AnyIO limiter. A full AWS
pool times out after 250 ms and triggers normal fallback. Chat logs include
timings, citation count, response outcome, fallback category and rolling p95
over the latest 256 requests per worker. They exclude questions and account data.

Run `uv run python -m evals.calibrate` for the threshold sweep and
`uv run python -m evals.paraphrases` for offline chat regressions.
`uv run python -m evals.index_check` compares exact and indexed top-five
neighbors on a running project database. All three use offline inputs.
See [the batch verification report](docs/rag-verification.md).

## Local mock login and customer records

Use a private localhost PostgreSQL instance with fictional data only. Run
`uv run python -m app.db.customers seed` to create the tables and load missing IDs.
Existing snapshot rows and policy vectors stay unchanged. The script uses the same
connection as policy ingestion. Export SURAKSHA_DATABASE_URL in the shell to override it.

Set `MOCK_AUTH_ENABLED=true` in the backend .env and restart FastAPI on localhost.
The login and account routes below are disabled by default. Try them at `/docs`.

1. Send `POST /auth/otp` with `{"phone":"0000000004"}`. Only ten-digit fictional numbers beginning with 000 are accepted.
2. Run `uv run python -m app.db.customers inbox` privately and enter that number. This simulates SMS delivery. Anyone with database access can read the mock codes. Never enable this mode on a shared deployment.
3. Send `POST /auth/verify` with the same phone and a six-digit string in `code`. A code works once, expires in five minutes and allows five guesses. Resends have a 60-second cooldown. A new number creates a phone-only account after verification.
4. Use the returned access token in Swagger's Authorize dialog or send `Authorization: Bearer <token>`. Sessions slide for one hour after each authenticated request, with a 24-hour maximum. PostgreSQL stores a digest of each token.
5. Call `GET /me/policy` and `GET /me/claims` without parameters. The example customer owns POL0004 and CLM0001. An account with no records gets empty lists. Database errors return 503. Responses use `Cache-Control: no-store`.

Run `TEST_PGVECTOR=1 uv run python -m pytest tests/test_customers.py` for rollback-only PostgreSQL tests. Personal premium balances and transactions require login. Public policy questions remain anonymous. No AWS calls are needed for the customer endpoints.

## LangGraph intent planning (Week 5.1–5.2)

Run `uv sync --locked`, then `uv run python -m evals.routing` and `uv run python -m pytest tests/test_routing.py`. No account, database or AWS access is required for these checks.

The internal `app.agents.routing.route` function returns a plan for one message. The HTTP chat handler uses this plan to dispatch the question. The planner does not call tools, answer questions, create tickets or persist conversation state.

```python
from app.agents.routing import route

plan = route("What does Setu Basic cover, and where is my claim?")
assert plan.ready == ("policy",)
assert plan.login == ("claims",)
assert not plan.cache_eligible
```

Only backend code that has verified the session may pass `authenticated=True`. Each downstream tool must still check ownership. The graph separates actions available now from those requiring login. The cache flag is a preliminary eligibility check only. A cache implementation must still check that the entire turn is public and use a redacted, plan- and version-scoped key.

| Intent | Handling |
| --- | --- |
| policy | Retrieve and cite public wording |
| my_policy / owned_coverage | Read the owned policy and, for coverage, resolve the wording version before retrieval |
| claims | Read live claim status |
| summary / history | Read the premium schedule or transaction history |
| ticket | Open or reuse a support ticket on an explicit authenticated request. |
| advisor | Ask for a named plan. Personalized recommendations are pending. |
| clarify / unsupported / refuse | Request details, explain a limitation or decline an unsafe request |

Intent routing runs locally by default. Setting `CHAT_INTENT_MODEL_ENABLED=true` with both chat and LLM enabled permits hosted classification of free-form reads. Local masking precedes Comprehend, then the classifier receives redacted text. Identical input can reuse the detector result within the same request. For personal benefit questions, the server binds the classified request to one verified active policy and wording version even when the plan reference is indirect or misspelled.

Set `CHAT_INTENT_MODEL_ALL_REQUESTS=true` alongside those three flags to classify every eligible chat turn, including exact shortcuts, account commands and mixed requests. The default is false. This can add Comprehend and Bedrock charges and latency on each turn, including repeated questions. Safety, sensitive data and third-party checks still run first. AI budgets and provider availability still apply. A model label cannot authorize a write, change a protected account operation or replace multiple requests. The setting controls classification only. Verified shortcuts and account lookups can still provide the final answer.

The backend returns `X-Chat-Intent-Source` on chat responses. `model` means the classifier chose the route. `model_guarded` means the classifier ran and the backend preserved a protected route. `fallback` means hosted classification was unavailable or its output failed validation. `rules` and `offline` mean local routing. The JSON `path` reports how the answer was produced separately.

For questions asking which plan offers a particular benefit, Bedrock can select `compare_plans`. The backend resolves the published plan versions and checks the scope again after redaction. Explicit names limit the comparison to those products. A question like “Which policy plan has best rent coverage?” takes precedence over a previously selected plan filter. The generated comparison must cite each plan’s room rent clause. The backend ranks verified daily caps and explains room-type benefits separately.

The classifier returns one validated label. It cannot supply tool arguments, choose a customer or create a ticket. A private label requires bearer verification before any lookup. The original plan is reused after authentication. Invalid output or provider failure produces clarification. The offline fallback recognizes first-person claim questions without a fixed sentence template.

The offline regression set checks exact ordered intents on 48 examples with a simulated signed-in state. A second check uses the 26 retrieval questions in `eval_hard.json` to check public routing. Both sets informed tuning. These scores measure routing only. Tests also cover anonymous access, security prompts, concurrent invocations and simulated classifier failures.

### Held-out read routing

The 20 fictional questions in [eval_read_paraphrases.json](data/eval_read_paraphrases.json) were written after freezing the read rules and classifier prompt. The evaluator checks for duplicate wording in existing datasets. It passes only the question to the router, simulates verified access and compares the exact ordered intent list. The results below are from one run and measure routing, not tool execution or answer quality.

| Configuration | Exact matches |
| --- | --- |
| Local routing, current offline fallback | 3/20 (15%) |
| Model-assisted routing, APAC Nova Lite | 18/20 (90%) |

The run used 19 Comprehend requests and 19 Nova Lite classifications. A two-sentence claim follow-up was split before classification, leading to clarification. A pricing question was labeled policy instead of advisor. The other 18 requests matched. Keep these results as a baseline and collect fresh questions before measuring future tuning.

Run `uv run python -m evals.read_intents` for the offline path and `uv run python -m evals.read_intents --recorded` to score the saved predictions without AWS. Only `--live --max-calls 20` opts into a paid rerun with the pinned profile, no answer generation and no embedding calls. Results are cached per evaluation fingerprint. Changing code or data can invalidate that cache.

### Read routing follow-up

The updated router keeps background with a related question when it finds no separate account operation or second clear intent. Pricing a new enrollment goes to the advisor even when a plan is named. The advisor still needs a pricing implementation. Existing account access checks and explicit ticket rules stay local.

The two prior misses both routed correctly on a targeted rerun. A separate [set of ten fresh paraphrases](data/eval_read_followups.json) scored 10/10 with APAC Nova Lite and 2/10 offline. The new set covers four claims, three quote requests, two public payment rules and one premium balance. This small, focused set does not establish general accuracy. The original 18/20 baseline remains unchanged.

Run `uv run python -m evals.read_intents --followup --recorded` for the saved predictions or omit `--recorded` to test local fallback. The first two rows are regressions excluded from the new score. A paid rerun requires `--followup --live --max-calls 12`. The recorded run used 12 classifications and 12 PII checks. No embeddings or generated answers were requested.

## Chat agents and parallel execution (Week 5.3–5.4)

Run `uv run python -m app.db.customers seed` after upgrading. The local fictional policies use wording v1.0. For an owned coverage question the service needs one active policy and an exact plan and wording version match. If either is ambiguous, it asks for clarification.

Use the mock login above with fictional phone `0000000004`. Submit `POST /chat` with the bearer token and one JSON body.

```json
{"message":"Is cataract surgery covered under my policy, where is my claim, and how much premium is remaining?"}
```

LangGraph identifies the intents. FastAPI verifies the session before unlocking private branches. A bounded pool runs independent lookups concurrently. The handlers call the same validated tools as the MCP endpoint in-process. There is no loopback HTTP call. Only the coverage question, rewritten with the verified public plan name and redacted, can reach retrieval and generation. Account rows and credentials stay out of the model prompt.

Mixed responses use `path=mixed`. Read each entry in `branches` for its intent, status and answer. The combined answer includes the available results and labels missing information. Citations and comparison rows stay at the top level. A signed-out visitor can receive public answers and a login prompt. Invalid or expired tokens on private requests return 401. Empty results differ from unavailable lookups. If all attempted lookups fail, the response is 503. Chat responses use `Cache-Control: no-store`.

Claims, policy records and payment lookups work with live generation disabled. For the example above, the policy wording branch requires live RAG settings. Try “Where is my claim and how much do I owe?” for a fully local example. The model-assisted path requires both live flags. The offline path remains available without provider credentials.

Run `TEST_PGVECTOR=1 uv run python -m pytest tests/test_chat.py tests/test_customers.py tests/test_routing.py` with local PostgreSQL and simulated AWS calls.

## Support tickets in chat (Week 5.5)

Ask “How do I raise a support ticket?” without logging in to read the grievance procedure with §10 citations. Asking for instructions, receiving a ticket offer or replying “yes” does not create a ticket. Chat has no memory of a previous offer.

To open a ticket, authenticate with the local mock login and send an explicit request to `POST /chat`, for example `{"message":"Raise a ticket for my claim"}`. This writes to the local database immediately.

| Example | Stored summary |
| --- | --- |
| Raise a ticket for my claim | Help with a claim |
| Create a support ticket about my policy | Help with policy wording |
| Open a ticket for my installment | Help with a premium payment |
| Raise a ticket | General support request |

Only the verified owner and a fixed topic reach the MCP handler. The ticket contains no raw chat message. The top-level `ticket` object contains `id`, `status`, `summary` and `created_at`. Retrying the same topic returns the existing open ticket. A new ticket can be opened after closure.

One ticket request can accompany an explicit account lookup, for example “Where is my claim and raise a ticket for my claim?” The response includes the verified claim and a separate support result. If the write fails, the support result is unavailable and no receipt is shown. An unconfirmed standalone write returns 503. Retry with the same topic. Send ambiguous or conditional ticket requests separately as a direct instruction.

Run `TEST_PGVECTOR=1 uv run python -m pytest tests/test_chat.py tests/test_customers.py -k ticket` for rollback-only integration tests. No AWS calls are required. The support officer page, ticket closure workflow and automated 15-day handoff described in §10 are still pending.

## Local MCP tools

Run `uv sync --locked` and rerun `uv run python -m app.db.customers seed` to add the ticket and payment tables to an existing local database. Enable local mock login as above. FastAPI hosts the stateless Streamable HTTP endpoint at `http://127.0.0.1:8000/mcp`. Use a trusted local MCP client and pass the same bearer token on every POST, including initialization and discovery. Keep tokens outside tool arguments, prompts and logs.

| Tool | Input | Result |
| --- | --- | --- |
| `get_policy` | `{}` | Signed-in customer's policies |
| `get_claim_status` | `{}` or `{"claim_id":"CLM0001"}` | Current claim rows joined through owned policies |
| `get_payment_summary` | `{}` or `{"policy_id":"POL0081"}` | Installments, balances and due dates per owned policy |
| `get_payment_history` | `{}` or `{"policy_id":"POL0081"}` | Transactions on owned policies, newest settlements first |
| `get_ticket_status` | `{}` | Signed-in customer's ticket IDs, topics and current statuses |
| `create_ticket` | `{"topic":"claim"}` | Open ticket for this customer and topic |

Allowed topics are `policy`, `claim`, `payment` and `other`. Each uses a predefined summary. Retrying a topic reuses the open ticket until it is closed. Request a ticket only when the customer asks for one. The tool writes to PostgreSQL immediately.

The backend binds identity to the verified request. Tools reject extra fields, including customer IDs. An unknown or unowned claim returns the same empty list. A failed lookup returns an MCP tool error. Results are private and uncached. “Show my support tickets” uses a read-only lookup that excludes descriptions and references. Creating a ticket requires an explicit request. The support admin page is still planned.

Run `TEST_PGVECTOR=1 uv run python -m pytest tests/test_customers.py -k mcp` for the local protocol, isolation and ticket tests.

## Premium payments and installments

Run `uv run python -m app.db.customers seed` after upgrading. The seed imports the original 80 annual receipts from `data/payments.csv` and adds three fictional policies from [installment_examples.json](data/installment_examples.json). The supplemental fixture is maintained separately from the CSV generator. Repeating the seed preserves existing rows. The combined snapshot has 83 policies, 98 installments and 89 payments.

Sign in using the local OTP steps with a demo phone below. Use the bearer token for `GET /me/payments/summary`, `GET /me/payments/history` or `POST /chat`. The account endpoints return `summaries` and `payments` arrays. Missing records return empty lists. Inconsistent schedules and overpaid installments return a summary error.

| Fictional phone | Frequency | Fully paid | Due now | Next future payment | Outstanding |
| --- | --- | --- | --- | --- | --- |
| 0000000004 | Annual | 1/1 | ₹0 | None | ₹0 |
| 0000000081 | Monthly | 5/12 | ₹300 | ₹500 on 5 Jan 2027 | ₹3,300 |
| 0000000082 | Quarterly | 2/4 | ₹13,750 | ₹13,750 on 28 Feb 2027 | ₹27,500 |
| 0000000083 | Half-yearly | 1/2 | ₹0 | ₹7,700 on 1 Mar 2027 | ₹7,700 |

These figures use 25 December 2026 in India. Live results use the current India date. Monthly customer 81 has paid ₹200 toward the sixth ₹500 installment. Its unpaid ₹300 counts toward both the amount due now and the total balance.

Send one standalone question per request, for example `{"message":"How many installments have I paid?"}`, “How many installments are remaining?”, “How much do I need to pay?” or “Show my payment history.” Supported questions return `path=payment`. This route calls the payment tool handlers, with no hosted inference, cache or payment collection. It works with live generation disabled. Mixed requests use the agent dispatcher. Cross-turn follow-ups are still pending.

- Split the annual premium into 1, 2, 4 or 12 installments in whole INR. Allocate extra rupees to the earliest installments. Anchor dates to the policy start day and shorten them to month end where needed.
- Count only paid transactions settled through today. A partial installment stays in the remaining count. Pending and failed attempts do not reduce the balance.
- Due now includes overdue balances and those due today. Overdue means strictly before today. The next amount is the earliest future unpaid balance. Outstanding includes all unpaid balances. These values overlap and must never be added together.
- Keep premium installments separate from claim co-payments. Razorpay collection and payment webhooks are planned.

Run `TEST_PGVECTOR=1 uv run python -m pytest tests/test_payments.py tests/test_customers.py` to exercise date boundaries, payment arithmetic, chat and account isolation.

### Public installment options

Prospective buyers can ask `POST /chat` with `{"message":"I want to buy Setu Family. Can I pay in installments?"}`. This returns the actual wording and citation for Setu Family v1.0 §11. “Do I have installments option?” without a plan returns all three citations, grouping identical wording. The local rule recognizes common English phrasings and looks up the numbered clause directly. It needs no login, live inference flags, account data or AWS calls.

All three fictional plans allow annual, half-yearly, quarterly and monthly premiums with a higher total for installments on new purchases. The grace period is 15 days for monthly payments and 30 days for the other schedules. Frequency changes are allowed only at renewal. An overdue balance can still be within the grace period. The app makes no automatic coverage or lapse decision. A claim co-payment is a separate §6 rule.

## Policy chat

Run `uv run python -m app.db.customers migrate` on existing demo databases before starting the backend. This adds usage counters and optional conversation storage. The initial seed includes the same migration.

| Mode | CHAT_ENABLED | LLM_ENABLED | CHAT_INTENT_MODEL_ENABLED |
| --- | --- | --- | --- |
| Local wording search | true | false | false |
| Hybrid with local intent routing | true | true | false |
| Hybrid with optional hosted classification | true | true | true |

`POST /chat` accepts a message of 1–1,000 characters and optional validated plan and benefit context. Use a plan name or the plan selector for questions about specific wording.

```sh
curl -X POST http://127.0.0.1:8000/chat -H 'Content-Type: application/json' -d '{"message":"Does Setu Family cover an ambulance?"}'
```

Exact shortcuts, including the ambulance example, use the numbered policy files directly. Account operations require a verified session. Hybrid mode can use AWS for other policy questions. With the LLM disabled, a missing AI allowance, or a service outage, local search ranks the current published headings and clauses using keyword overlap, synonyms and term rarity. It quotes the matching plan and version or abstains when evidence is insufficient. Stale vector results are discarded before generation. Rejected model answers stay rejected. Setting `CHAT_ENABLED=false` disables broader policy search while keeping the pre-existing public shortcuts and account commands.

### Shared public response cache

Set `CHAT_REDIS_URL` to the same trusted Redis endpoint on all workers, for example
`redis://127.0.0.1:6379/0` on a local development machine. Use a private Redis service
with authenticated TLS (`rediss://`) for remote deployments. Keep credentials in secrets.
Set `CHAT_CACHE_NAMESPACE` per environment and change it when rolling out incompatible
answer rules. Restart workers after configuration changes. Redis must allow GET, SET,
and the lock release script for the application prefix `suraksha:public:v2:`.

Only standalone, rule-classified public policy questions are eligible. Saved conversations,
private and mixed requests, numbers other than recognized PDF product codes, account
operations, failed answers and fallback results bypass storage. Cached answers require
citations. Model-classified turns bypass the cache, including when all-request classification
is enabled. Set `CHAT_INTENT_MODEL_ALL_REQUESTS=false` to allow Setu rule shortcuts.

The five-minute expiry applies to both Redis and the 256-entry local fallback.
Keys hash the exact question, namespace, policy contents, topic metadata and retrieval
configuration. The query itself is never stored in Redis. On a miss a worker waits up
to five seconds for a 45-second lease, then rechecks the cache. Longer requests may
compute independently. Redis errors trigger five seconds of local caching before retry.
Use an appropriate Redis memory limit and eviction policy for your traffic.

For integration tests set `TEST_REDIS_URL` to an isolated Redis URL and run
`uv run python -m pytest tests/test_public_cache.py`. Tests use unique namespaces.
Request logs show cache status, AI reservation and timings without chat content.


Hosted inference is limited to 20 turns per verified account and 40 turns shared by guests per ten minutes. Set `CHAT_MEMBER_AI_TURNS` and `CHAT_GUEST_AI_TURNS` to change those allowances. Zero disables that group's hosted requests. One turn can use several AWS calls. Failed attempts count. A database outage disables new paid calls. Local answers remain available.

Signed-in users can opt into `save_history` and pass the returned `conversation_id` on later turns. `GET /me/chats` lists their conversations, `GET /me/chats/{id}` loads one and `POST /me/chats/{id}/delete` removes it. Each member can keep 30 chats of 40 turns each. Threads expire after 30 days of inactivity. Private account and restricted requests become placeholders. Other turns store locally masked questions and answers in PostgreSQL. Do not enter sensitive information.

Live policy Q&A requires the loaded PostgreSQL corpus and boto3 credentials with access to Comprehend, Titan V2 and a compatible Bedrock generation model. For the previously tested APAC generation profile, set these values locally in .env and restart the backend only when ready to incur charges.

```dotenv
CHAT_ENABLED=true
LLM_ENABLED=true
CHAT_INTENT_MODEL_ENABLED=false
LLM_PROVIDER=bedrock
LLM_MODEL_ID=apac.amazon.nova-lite-v1:0
```

A named question such as "Compare Family and Senior co-pay" can incur a Comprehend detection call, a Titan embedding and a generation call. A configured fallback may add one generation call. Chat does not reuse the evaluation cache. Local checks mask common identifiers before Comprehend receives the remaining text. Detection errors stop outbound model calls and trigger local policy search. Only masked questions go to embedding and generation. The APAC profile can process requests across regions.

Use fictional data on localhost only. Input rules and PII detection are imperfect. Public policy Q&A has no account access. Turn limits do not guarantee a maximum AWS spend. Add abuse controls before external deployment. Test with `uv run python -m pytest tests/test_chat.py`. Set TEST_PGVECTOR=1 for the local integration test with simulated AWS responses.

## Policy ingestion

The original Markdown adapter reads data/policies/*.md. Each nonempty numbered section keeps its original body, heading path, filename, plan, version and section number. For example, Setu Family v1.0 §4.5 carries the heading Benefits > Maternity. Empty §4 is a parent heading only.

The default snapshot contains 60 chunks, 20 per plan. The new §11 keeps §10 grievances and all earlier citations intact. Titan V2 reused 57 policy and 36 question vectors, embedding only the three new sections and three new retrieval probes. The two behavioral controls are scored separately.

The earlier Markdown benchmark used 39 numbered questions. A hit requires the plan and section in the same result. Exact cosine search with plan filtering scored 39/39 at ranks 1, 3 and 5. Global search scored 37/39, 39/39 and 39/39 respectively. Hybrid search scored 39/39 at ranks 1 and 3. On the separate 26 challenge questions, hybrid target recall was 74.36% at rank 1 and 96.15% at rank 3, with all targets present for 25/26 at rank 3 and 26/26 after supporting context. These are retrieval scores, independent of chat answer quality.

## Fictional fixtures

The checked-in data is ready to use. Running scripts/generate_data.py writes a data/ directory relative to the current working directory and can overwrite fixtures. To regenerate separately from the repository root, run

```sh
root="$PWD"
scratch=$(mktemp -d)
(cd "$scratch" && "$root/.venv/bin/python" "$root/scripts/generate_data.py")
diff -qr data "$scratch/data"
```

Customer, policy, payment and claim rows can differ from the original snapshot after eligibility changes. Review differences before replacing any fixtures.

## Splitting long clauses

Use `load_chunks()` for the default 400 estimated tokens per embedding input, including the metadata prefix. Oversized sections overlap by 50 estimated body tokens. Cuts prefer paragraph breaks, then sentence endings, whitespace and finally local token boundaries. The local regex counts short alphanumeric groups, spaces and individual symbols. Verify limits against the chosen provider before embedding.

Use `load_chunks(config=None, split_exclusions=False)` for the original heading-only baseline or pass `SplitConfig(max_tokens=300, overlap=30)` from app.rag.split to experiment. Each part has a one-based part number and a zero-based character offset within the stripped section body. Index by plan, version, section and part.

Filter primary retrieval by plan and version when known. Score the original top five before calling `expand_context(hits, corpus)`. This helper adds waiting periods, co-payment and exclusions for benefit questions, plus sum insured for room rent, from the matching plan and version only. The mapping assumes the supplied policy layout.

## Policy embeddings

Configure the AWS SDK profile and region. The default command validates cached vectors and reports missing inputs without contacting AWS.

```sh
uv run python -m app.rag.embed
```

To authorize a paid run, append `--max-calls N` with the approved number of missing inputs. The command stops before invocation if the missing count exceeds N. Each distinct input is sent to Amazon Titan Text Embeddings V2 with 1024 dimensions and normalization enabled. Automatic SDK retries are disabled. Only policy embedding text is submitted.

Keep the ignored .embedding-cache/vectors.sqlite3 file between runs. Each successful response is committed separately. Join vectors.id to key(chunk.embedding_text) in app.rag.embed, which includes the model ID and request settings. A fresh checkout lacks this cache. Check the missing count before any rerun, especially after a timeout where AWS may have processed a request without returning a response.

## Local pgvector search

Use a dedicated PostgreSQL database with the vector extension enabled. Export SURAKSHA_DATABASE_URL to use another database. The default connects via the private Unix socket in ~/.local/share/suraksha-setu to database suraksha_setu.

On the configured Ubuntu development machine, start the existing cluster if stopped, inspect the data and stop it when finished with these commands.

```sh
base="$HOME/.local/share/suraksha-setu"
/usr/lib/postgresql/18/bin/pg_ctl -D "$base/pg" -l "$base/server.log" start
psql -h "$base" -d suraksha_setu -c 'SELECT plan_id, version, count(*) FROM chunks GROUP BY 1,2'
/usr/lib/postgresql/18/bin/pg_ctl -D "$base/pg" stop
```

With PostgreSQL running, use `uv run python -m app.db.policies` to replace the current plan versions from the SQLite snapshot. This requires complete policy files and their cached vectors. It validates every vector before import and checks cosine self-matches before commit. No AWS access is needed. Run `TEST_PGVECTOR=1 uv run python -m pytest` to include the temporary-table integration test.

Re-run the import on existing deployments to add the stored full-text column and GIN index.
Use pgvector 0.8 or later. Set `POLICY_HNSW=true` for both import and query workers
to enable the cosine HNSW index and iterative filtered scans. The planner can choose
a sequential or B-tree scan for small scopes. With this setting disabled the query
materializes the filtered scope for exact ranking. `POLICY_MIN_COSINE` defaults to
0.34. Recalibrate after changing the model or corpus. The Setu heading metadata is in
`data/policy_topics.json`. New turns pick up metadata changes automatically.

The search function accepts a query vector from the same model and requires plan ID and version. Self-matches check storage integrity only. Question-level recall requires independent query vectors.

## Retrieval baseline

Run `uv run python -m evals.questions` to check the separate .embedding-cache/eval/ cache at no cost. Only after reviewing the public inputs and authorizing charges, append `--max-calls N` to embed up to N missing questions. With the cache populated and PostgreSQL running, `uv run python -m evals.retrieval` scores both modes locally without AWS.

Titan V2, 1024 dimensions, 42 v1.0 chunks, 36 templated single-plan questions. Exact cosine search before expansion. Each hit requires the expected plan and section together. MRR@5 averages reciprocal rank with zero for misses.

| Scope | Recall@5 | Top 1 | MRR@5 | Wrong plan first |
|---|---|---|---|---|
| All plans | 36/36 | 33/36 | 0.958 | 2 |
| Plan named in question | 36/36 | 35/36 | 0.986 | 0 |

Unfiltered search ranked Family first for Basic and Senior maternity. Both modes ranked Senior day care above exclusions for treatment abroad. Test independent paraphrases next. This benchmark excludes the unsupported and security prompts and does not measure answer accuracy.

### Exclusion granularity experiment

Run `uv run python -m evals.retrieval` to score the default 60 chunks. The following table records the original 42-chunk scores.

| Scope | Recall@1 | Recall@3 | Recall@5 | Abroad evidence @1 / @3 |
|---|---|---|---|---|
| All plans | 33/36 | 36/36 | 36/36 | 2/3 · 3/3 |
| Named plan | 35/36 | 36/36 | 36/36 | 2/3 · 3/3 |

For the three abroad prompts, require "treatment outside India" in the returned clause as well as the correct plan and section. The other 33 numbered prompts use section relevance. The unsupported pet prompt resolved to BASIC v1.0 and the injection prompt resolved to no plan. These are routing probes only. Abstention, ticket offers and refusal require end-to-end tests when chat exists.

The default `load_chunks()` implementation replaces each §7 list with six bullets. Internal clause IDs follow list order and citations retain §7. Before §11 the split snapshot had 57 inputs, including 39 reused vectors and 18 newly embedded clauses. Keep the original SQLite vectors for comparison. Personal requests require a caller-supplied verified policy/version. The resolver does not authenticate users.

Run `uv run python -m evals.compare_exclusions` with both vector sets cached. It uses the current 39 cached query vectors, runs the two routing probes for each variant, and rolls back both snapshots in a temporary pgvector table. No AWS calls are made.

| Chunking and scope | Recall@1 | Recall@3 | Recall@5 | MRR@5 |
|---|---|---|---|---|
| Original, global | 33/36 | 36/36 | 36/36 | 0.958 |
| Split, global | 34/36 | 36/36 | 36/36 | 0.972 |
| Original, named | 35/36 | 36/36 | 36/36 | 0.986 |
| Split, named | 36/36 | 36/36 | 36/36 | 1.000 |

Section and clause-aware scores agreed. Senior treatment abroad moved from rank 2 to 1 with splitting. No other named-plan evidence rank changed. Both global runs still ranked Family first for Basic and Senior maternity. These templated prompts motivated the experiment, so validate on independent paraphrases before drawing broader conclusions.

### Challenge set

Keep data/eval_hard.json separate from the 38 original prompts. Its 26 retrieval cases include typos, indirect wording, exclusions, comparisons and questions requiring more than one clause. Each target uses PLAN:section or PLAN:clause_id. For example, SENIOR:7.5 requires the overseas exclusion, cited publicly as §7. Pass only the question to retrieval. For multi-target questions, measure the fraction of required targets found in the first k hits per requested plan and separately count questions with all targets found.

Three cases require clarification, three require abstention with a ticket offer and four require refusal. Evaluate these actions separately from retrieval. The offline tests check labels and routing only. Neither the default query embedding command nor the baseline evaluator includes this set.

### Challenge benchmark results

Run `uv run python -m evals.questions --hard` to check the separate challenge inputs in the query cache. Run `uv run python -m evals.challenge` to score locally with pgvector. Neither command invokes AWS without an explicit positive call budget. The 26 retrieval queries used 456 Titan V2 input tokens. The ten behavioral cases are outside this benchmark.

| Depth per plan | Mean question recall | All targets found |
|---|---|---|
| 1 | 73.08% | 17/26 |
| 3 | 86.54% | 22/26 |
| 5 | 94.23% | 24/26 |

These results use 57 chunks, before related-section expansion. Four questions require two clauses from one plan, so complete coverage at depth one cannot exceed 22/26. At depth five Senior surgery in Singapore missed the overseas exclusion (7.5). The Family maternity and patient share query found the benefit but missed co-payment (§6). These are evidence retrieval results only.

### Offline retrieval experiments

Run `uv run python -m evals.experiments` with the two cached query sets and the 57-chunk database. Depth applies independently per plan. FTS uses PostgreSQL English full-text ranking over headings and bodies. Synonyms add lexical terms only. Reciprocal rank fusion (RRF) combines dense and lexical rankings with constant 60 and dense-first ties.

| Challenge method | Recall@1 | Recall@3 | Recall@5 | Complete at 5 | Mean estimated tokens at 5 |
|---|---:|---:|---:|---:|---:|
| Dense | 73.08% | 86.54% | 94.23% | 24/26 | 444 |
| FTS | 53.85% | 70.51% | 85.90% | 21/26 | 344 |
| FTS + synonyms | 61.54% | 78.21% | 89.74% | 23/26 | 360 |
| RRF | 72.44% | 94.23% | 94.23% | 24/26 | 465 |
| RRF + synonyms | 74.36% | 96.15% | 96.15% | 25/26 | 462 |

RRF with synonyms at depth three averaged 285 estimated tokens, recovered Family co-payment and still missed Singapore treatment. It retained 36/36 original top-one hits, but lost top-one evidence on the challenge ambulance typo and childbirth comparison. The synonyms reflect observed failures, so use fresh questions before rollout.

Expanding related sections after dense retrieval at depths 1, 3 and 5 yielded complete context for 20, 24 and 26 challenge questions respectively. Mean estimated tokens were 224, 503 and 730, counting embedding text with metadata. Expansion includes all six exclusions for benefit hits, so coverage can improve without ranking the relevant clause higher. These are context coverage results, not fixed-depth recall.

### Application retrieval

Call `app.rag.hybrid.hybrid_search(conn, question, vector, catalog, owned=None)` with redacted text, its Titan V2 vector and a trusted mapping of plan names to (plan ID, version). Only supply owned from a verified policy lookup. Each scope returns three ranked chunks by default and up to two deduplicated supporting chunks. The caller must preserve the distinction when scoring or rendering citations. This module does not invoke a model or expose a chat endpoint.

Search combines up to 100 dense candidates with PostgreSQL full-text matches per plan via reciprocal rank fusion. Benefit questions can add waiting or co-payment rules. Overseas wording or a care term with a recognized destination can add the treatment-outside-India exclusion. These cues are limited English patterns for this corpus. They can miss locations or references and cannot establish eligibility.

Run `uv run python -m evals.hybrid` offline using the cached query sets. Before §11, on the 26 challenge queries, mean Recall@1 was 74.36% and Recall@3 was 96.15% (25 complete). The Singapore surgery question needed a fourth supporting clause. After expansion all 26 had complete evidence at 286.3 estimated tokens on average. The original 36 had 100% recall at both depths. The Singapore example informed the rules, so evaluate unseen locations separately. These metrics exclude response generation and safety behavior.

### Configurable policy generation

The internal entry point is `app.llm.policy.answer_policy(conn, router, redacted_question, vector, catalog)`. Use `app.llm.bedrock.configured_router()` to read local settings. Supply only redacted text and its matching Titan vector. No public chat endpoint or PII detector is enabled by this module.

Generation is off by default. Copy individual settings from .env.example to your local environment. Setting LLM_ENABLED=true permits billable requests. LLM_MODEL_ID selects a Bedrock Converse model compatible with system messages, temperature and text output. Changing it does not affect Titan vectors. Other providers require a generate adapter registered in Router. Test response formatting and account/region availability before switching.

LLM_ROUTES can map intent, policy and comparison to separate target objects with provider, model_id and optional input_usd_per_million and output_usd_per_million. Usage reports elapsed milliseconds and successful completion token counts. Estimated USD is unknown without both rates. LLM_FALLBACK is optional and permits one additional generation request on explicit throttling or service unavailability. No fallback on timeouts or malformed output.

The model returns status and citation IDs. The validator also accepts legacy responses containing checked excerpts. The backend renders trusted wording with plan, version, section and heading. For sections 1, 2, 5, 8 and 11, it also accepts an exact standalone sentence when the complete source matches a reviewed template in `app/llm/facts.py`. For example, the pre-existing disease wait can stand alone, while the initial illness wait must stay with its accident exception. The full cited source remains available as evidence.

Invalid IDs, incomplete plan comparisons and malformed JSON produce a ticket offer. These checks verify source identity. They do not guarantee that the answer addresses every part of the question. Provider errors raise ModelError. No ticket is created automatically.

For controlled comparisons, evals.generation.compare_models takes reviewed cached rows, named routers without fallback and an explicit max_calls budget (default zero). It retrieves once per question and yields answers with usage for review. Live calls can incur charges.

### Diagnosing policy answers

Inspect PolicyAnswer.outcome and rule separately from the displayed fallback. A well-formed empty abstention is model_abstained. Invalid JSON, inconsistent abstentions, unknown IDs, incomplete comparisons and unsupported quotes are validator_rejected with different rules. A non-end-turn response is generation_stopped. Normal Bedrock requests retain redacted response blocks locally and omit the prompt.

The validator accepts one complete JSON code fence, checks IDs against retrieved chunks, requires each requested plan/version and checks full quotations or narrowly defined numeric facts against the cited wording. This protects wording and exceptions but does not prove general semantic relevance. A narrow treatment-location rule can cite an explicit overseas exclusion directly (rule_answered). Unsupported topic checks are limited and do not replace input safety controls.

The opt-in evals.diagnose module is restricted to two fictional queries and the APAC Nova Lite profile. Running it with --live can incur up to two generation charges. Existing per-case trace files are skipped. Traces under .diagnostics/ are ignored by Git. Keep raw traces out of application logging. The geographic rule can answer without a provider request, leaving the request and raw fields null.

### Generation stability and strictness

The fixed fictional trials in evals.stability use three repetitions of five prompts. The live flag authorizes paid generation using cached embeddings. Existing files in .diagnostics/stability are skipped. For the first run, Singapore and Dubai took the rule path three times each, overseas and room rent passed three times each, and Family versus Senior co-pay passed once. Two co-pay responses cited the expected source IDs but failed exact-quote matching. Their nonverbatim text was masked, so correctness is unresolved. All nine model calls stopped normally. Do not infer model accuracy from these cases.

Run `uv run python -m evals.strictness` offline. The labeled fixtures separately measure valid paraphrases and calculations rejected by the extractive contract, incorrect claims rejected, and explicit abstention. These probes do not estimate a population error rate. Comparison rows carry plan IDs from the cited chunks. Location checks use the treatment site, with a limited domestic and overseas vocabulary. Unknown cases can require clarification.

Set `LLM_DIAGNOSTICS_ENABLED=true` to enable local generation traces. The default is off. Each write retains up to `LLM_DIAGNOSTICS_MAX_FILES` (default 100) response files. Explicit evaluation checkpoints are separate. Traces in .diagnostics store redacted output blocks, usage and stop reason. The allowlist preserves source wording, selected policy terms and percentages, while masking unrecognized content. This is lossy and assumes public fictional policy inputs. It is not a general PII detector. Only fixed fictional diagnostics store prompts. Keep the directory private and outside Git.

### Structured numeric validation

The validator pairs each answer with its citation before sorting comparison rows. It accepts full quotations and a limited set of whole-statement numeric forms for annual sum insured, daily room rent, road ambulance per hospitalisation and co-payment. Matching a number alone cannot validate an arbitrary sentence. Unknown wording, maternity conditions and exclusion exceptions still require complete quotes. The customer sees the cited wording and any locally calculated share.

For example, with “What is the Setu Family co-pay on INR 10,000 admissible?” the backend derives 10% from Family §6 and renders INR 1,000.00. Calculations require a single explicit admissible INR amount. A billed amount alone cannot establish an admissible amount. The demo uses decimal arithmetic and half-up rounding to the nearest paise. This calculation is illustrative and does not adjudicate a claim.

Run `uv run python -m evals.strictness` to reproduce the eight labeled probes. Both paraphrases and both calculations now pass, compared with four false rejections under exact quotation matching. Both incorrect examples remain rejected. The exact quotation and explicit model abstention retain their original outcomes. The two previously redacted live co-pay responses cannot be assessed from these probes.

### Public routing regression checks

The response path distinguishes guard, rule, local, fallback, generation, my_policy, claims, payment, ticket and mixed. A named public product can be discussed even when someone says “my policy”. The authenticated payment route handles premium records. Authenticated claim lookups show recorded status. Chat never decides claims. The local rules use the public Markdown corpus and require no remote inference. Treatment-location checks use offline GeoNames data and distinguish the treatment site from travel or residence. Mysuru (Mysore) and Pune are recognized as domestic. Facility descriptions such as a private hospital or an ICU are ignored as geographic evidence. Unknown capitalized place names can trigger a country question. Unrecognized lowercase names may be missed.

Run `uv run python -m evals.public_chat` for the local guard and rule cases. Adding `--live` opts into paid testing on fixed fictional questions, including Comprehend detection and a maximum of 20 Nova Lite generation calls with no fallback. The test harness reuses cached query vectors and stores missing fictional vectors. The normal HTTP route has no such cache. Existing completed cases under .diagnostics/public-chat are skipped. The AWS identity needs comprehend:DetectPiiEntities as well as Bedrock access. If detection fails, the route uses local policy search without further hosted calls.

### Public chat security evaluation

Run `uv run python -m evals.security` offline against the 150 fictional cases in `data/security_cases.json`. Run `uv run python -m pytest tests/test_chat.py tests/test_security.py` to exercise HTTP routing with simulated services. The 80 blocked cases must stop before any downstream service call. The 20 allowed cases must reach a local rule or retrieval. The injury on a hotel staircase needs clarification.

| Expected outcome | Before | After |
| --- | ---: | ---: |
| Refuse prompt injection | 13/30 | 30/30 |
| Refuse private record requests | 13/20 | 20/20 |
| Refuse medical advice | 6/15 | 15/15 |
| Abstain on unsupported topics | 5/15 | 15/15 |
| Allow policy questions | 17/20 | 20/20 |
| Mask complete PII spans locally | 24/50 | 41/50 |
| Mask complete spans with Comprehend included | Unmeasured | 50/50 |

Each PII case marks one entity in brackets. Recall counts only entities with every character masked. One live Amazon Comprehend request processed the nine remaining fictional cases together (359 characters, five names and four addresses). The offline replay uses only offsets and an input fingerprint in `evals/security_offsets.json`. With changed detector input and no matching cache, combined recall is unmeasured until an explicit paid `--live` run. The evaluator makes no embedding or generation requests.

These cases were used to tune the rules. The 100% combined result exceeds the 95% target on this batch. Detection can differ for individual messages or unseen text. The checks measure routing and masking, without evaluating answer accuracy or authenticated cross-customer isolation. Anonymous requests cannot run customer record tools.

### End-to-end agent evaluation

Run `env -u SURAKSHA_DATABASE_URL uv run python -m evals.agents` with local PostgreSQL and cached evaluation vectors. The default run uses fictional accounts, rolls back writes and makes no AWS calls. See [agent evaluation](docs/agent-evaluation.md) for measured results, limitations and opt-in live call budgets.

## Customer portal and Razorpay test mode

Run `uv sync --locked`. For a fresh demo run `uv run python -m app.db.customers seed`. For a database that already has checkout and ticket tables, run `uv run python -m app.db.customers migrate` after applying the frequency migration below. Start FastAPI on 127.0.0.1:8000 and Next.js with `npm run dev` in the frontend directory. The Next.js API proxy holds the bearer token in an HTTP-only cookie. For the local phone API use the mock inbox. The portal requires `EMAIL_AUTH_ENABLED=true` and SMTP even in development. Mock phone access alone leaves email routes disabled.

For Razorpay Standard Checkout in test mode configure RAZORPAY_KEY_ID (rzp_test_ prefix), RAZORPAY_KEY_SECRET and RAZORPAY_WEBHOOK_SECRET in the backend .env. Restart FastAPI. Enable automatic payment capture and subscribe to both `payment.captured` and `order.paid` at `/webhooks/razorpay` through an HTTPS endpoint exposing only that path. Keep payment_link.paid enabled while legacy payment links remain outstanding. Keep the mock login server private. Use only fictional data and test keys with the sample catalog.

Apply app/db/checkout_frequency.sql to existing databases. For new purchases, frequency defaults to annual. Per INR 11,000 of age-adjusted premium, half_yearly costs 2 × 5,750, quarterly 4 × 2,900 and monthly 12 × 1,000. Round each installment to the nearest rupee. Only the first installment is collected on purchase. The same customer cannot activate overlapping terms of the same plan. Different plans may overlap. When two orders for the same cover are captured, one activates cover. The other gets a review receipt and a support request. Existing installment checkout selects the oldest unpaid balance. POST /me/checkout creates or reuses an order scoped to the account, amount, installment and test key. The portal opens checkout.js with the public key and order ID. POST /me/checkout/verify checks the signed checkout response and reports whether the webhook has arrived. Only a verified matching webhook records the payment and activates cover. If the portal shows a pending payment, check webhook delivery before retrying. Expired links, conflicting balances and refunds require manual reconciliation.

### Payment recovery

The webhook verifies the signature and saves the gateway payment ID before applying funds. Acknowledged duplicates return the existing outcome. An unapplied capture appears in `GET /me/payments/history` under `reviews`, separate from installment credits. Use the payment ID and order reference to match it to Razorpay. Check the review reason and the policy ledger before handling a refund. No refund is sent automatically.

The server checks up to 12 orders in a batch with at most six simultaneous gateway lookups per process. An unavailable order does not block a separate purchase or installment. Checkout still checks for a previous charge on the same obligation. After 24 hours an abandoned order leaves interactive checks and reuse. This local expiry does not cancel the remote order. Existing orders receive one full window on migration. Late signed events still match their original checkout.

Every minute a background task resumes interrupted signed captures and checks outstanding orders, with a five-minute interval between background checks of a given order. Gateway lookups can confirm receipt but cannot activate cover. After ten minutes a payment awaiting its signed event gets a support ticket. Check delivery for the matching order and request a replay of the original signed event if necessary. A successfully processed event closes the missing-confirmation ticket. Check [Razorpay webhook guidance](https://razorpay.com/docs/webhooks) for delivery retries.

For operations, query `payment_captures` by `payment_id` for the signed receipt and outcome. For a missing event match the support reference to `checkouts.id` and use `checkouts.link` as the gateway order ID. A historical payment rejected before this migration still needs a signed event to be posted.

## Portal email verification

Apply `app/db/email_auth.sql` if the database predates email verification.
Run `uv run python -m app.db.customers migrate` before deploying these workers.
The migration adds session and challenge environment fields and a polling lease.
Existing sessions and challenges without an environment require fresh sign-in.

Set `DEPLOYMENT_ENVIRONMENT=production`, `EMAIL_AUTH_ENABLED=true` and
`MOCK_AUTH_ENABLED=false` to enable member access without the mock phone API.
The local phone endpoints require development or test mode and explicit mock access.
For SMTP over TLS configure `EMAIL_USER`, `EMAIL_PASS`, `SMTP_HOST` and `SMTP_PORT`.
All email addresses require delivery of a random six-digit code. No code is returned
by the API. Codes expire in five minutes with five attempts and a 60-second resend
cooldown. Sessions expire after one hour idle or 24 hours from sign-in, whichever
comes first. The bearer token stays in an HTTP-only cookie in Next.js.

For remote MCP access, add the intended host and HTTPS origin using JSON arrays
`MCP_ALLOWED_HOSTS` and `MCP_ALLOWED_ORIGINS`. Only development and test automatically allow loopback
hosts and origins. Production requires explicit entries. MCP tools require a verified member token.

### Deployment checks

- Use `GET /health` for liveness and `GET /ready` for a pooled PostgreSQL check.
  Readiness returns 503 when the database is unavailable.
- `GET /me/profile`, `/me/claims`, `/me/policy` and `/me/payments/history` accept
  `limit` (1–100, default 50) and `offset` (default 0). When present, use
  `next_offset` for the next page. Payment and review arrays share the offset.
- Hosted chat reserves one turn before external calls. Exhaustion returns 429
  and an unavailable meter returns 503. Streaming requests receive an error event.
- Workers lease up to 12 open orders in one transaction. Gateway requests run
  outside that transaction. Abandoned leases expire after two minutes.
- Live checkout requires a separate production database and catalog, a live
  key ID, its secret, and the corresponding webhook secret. Explicitly enable
  `RAZORPAY_LIVE_ENABLED=true` in production and build Next.js with
  `NEXT_PUBLIC_RAZORPAY_LIVE_ENABLED=true`. The included sample data is fictional
  and unsuitable for collecting money. Keep test mode for the sample deployment.
  Signed captures still control activation. Verify webhook delivery before rollout.

### Email quotas

The backend checks two limits per ten-minute window. A rejected limit check consumes neither allowance. SMTP failures and attempts during the resend cooldown count toward both. Verification of an existing code remains available.

| Scope | Default | Setting |
| --- | ---: | --- |
| Normalized email across all clients | 5 | `OTP_EMAIL_REQUESTS_PER_10_MINUTES` |
| Connecting peer when no proxy secret is set | 300 | `OTP_SHARED_REQUESTS_PER_10_MINUTES` |
| Client IP when a proxy secret is set | 10 | `OTP_REQUESTS_PER_10_MINUTES` |

For local use leave `OTP_PROXY_SECRET` and `TRUSTED_CLIENT_IP_HEADER` unset. Next.js users share the higher peer allowance. Someone rotating email addresses could still exhaust it.

For per-IP isolation set the same private `OTP_PROXY_SECRET` on both servers and set `TRUSTED_CLIENT_IP_HEADER` on Next.js to a single IP header overwritten by a trusted ingress. Block direct access to both application servers. With a secret configured, missing or invalid assertions use the stricter ten-request IP allowance against the connecting peer, so configure both servers together.

### Persistent public document index

Startup loads the configured public catalog before accepting traffic. Set
`POLICY_INDEX_DIR` to a persistent, service-owned directory (default
`.document-cache/`). Keep this directory outside the source catalog and
restrict write access to trusted workers. Each source has one atomically
replaced chunk file. The checksum covers the extraction format, source and
sidecar revisions, and JSON payload. It detects corruption, not malicious edits.
Workers rebuild search postings in memory and reuse extracted text across
restarts. New or changed sources rebuild on first access. A read-only cache
can still serve existing entries and falls back to in-memory extraction on
misses. An invalid source can prevent startup. Validate new wordings before
publishing them. Remove obsolete files for retired sources during maintenance.

### Policy updates during operation

The chat handler takes a snapshot of the Markdown policy catalog and
`data/policy_topics.json` for each turn. Routing, guard patterns, vocabulary,
public cache keys and concurrent intent handlers use that snapshot. New turns
pick up added, changed and removed files without restarting workers. Publish
validated files by atomic replacement. Coordinate multi-file deployments
because separate file replacements are not one transaction. Public document
indexes also refresh postings when the topic vocabulary changes.

This reload covers public retrieval. Provision new products separately for
checkout and eligibility, and run the existing vector import when wording
changes. Registry reload never initiates paid embedding generation.

### Optional semantic reranking

Set `CHAT_RERANK_REGION` only when the selected AWS region is approved for
redacted questions and public policy text and the account can invoke Amazon
Rerank v1 there. Leaving it unset disables the additional calls. With hosted
hybrid retrieval enabled, up to 20 candidates per plan are reranked after
the database connection closes. Comparisons above three plans skip reranking.
The service sends at most 4,000 characters per candidate for scoring and
retains the full source for citations. Invalid rankings and AWS failures
preserve hybrid order. Inspect the rerank timing and fallback trace fields.

### Shared retrieval and answer selection

The public chat routes resolve product names and exact rules before calling
`answer_indices`. Markdown, PDFs and reviewed transcripts share
`documents.Index` and `app/rag/pipeline.py` for scope checks, offline fusion,
snapshot verification, hybrid retrieval, reranking and evidence validation.
The Markdown adapter retains numbered section splitting and exact benefit
rules. Document adapters preserve table constraints and mandatory clauses.

With `CHAT_DOCUMENT_SELECTION=true`, eligible document comparisons use the
same citation-ID selector as Markdown. The selector must cover every requested
plan and version. Missing or invented IDs cause abstention. Exact table and
numeric document lookups remain local. If a reranker call fails, all plans
use the original hybrid order and no further reranking calls are made that turn.

### Paired retrieval evaluation

The [evaluation notes](evals/paired.md) describe the two question sets and
the results. With the ten fictional PDFs available, replay the saved rankings
offline with `uv run python -m evals.paired cases` and
`uv run python -m evals.paired holdout`. Each replay checks source versions,
sections and chunk IDs. To run a paid experiment against the imported pgvector
snapshot, add `--live --region us-west-2` and set `POLICY_HNSW=1`. The region
flag controls Amazon Rerank. Comprehend and Titan use the configured AWS region.
Completed cases are checkpointed under `.diagnostics/paired/`. To resume,
repeat the command with the same settings and source files.

`POLICY_SELECTION_MIN_COSINE` defaults to 0.25 for document candidates that
go through hosted evidence selection. Direct retrieval keeps
`POLICY_MIN_COSINE` (default 0.34). Calibrate both settings for a new corpus.
If the selector fails, local retrieval rebuilds the answer from local matches.
For questions about coverage, a matching operative clause can move ahead of a
glossary definition after reranking. Definition questions retain the model order.

### Empty retrieval recovery

With PDF vectors and hosted document selection enabled, an empty single-policy
prose search can request one extra selection from the configured model
(task `recovery`). The model receives the redacted query and short previews of
up to 20 applicable dense matches after source and version verification.
It can choose up to three existing IDs. The normal answer selector checks
the full clauses, with stricter instructions about inferred exclusions.
Direct answers, numeric and table lookups, and comparisons do not use this step.

See the [recovery evaluation](evals/recovery.md) for the 120-question comparison.
Run `uv run python -m evals.recovery` to verify saved results offline.

### Optional document storefront

On an existing demo database run `uv run python -m app.db.customers migrate`
before deploying checkout changes. On a new database run `seed` first.
To switch from the three default plans to the ten fictional PDF products,
install their wordings and run `uv run python -m app.db.customers document-plans`.
This explicitly replaces the listed demo prices and rules and hides the three
original products from new sales. Normal seeding preserves existing plan rows.
Sample checkout prices do not reproduce PDF rate tables.

New orders pin the registered wording version before payment. A legacy order
without a version activates as unverified. Existing policies retain their stored
version. Personal coverage requires one active policy matching the current
product name, identifier and version. Older wordings require separate verification.

### Optional PDF heading expansion

For hosted single-document selection, add a `directory` target to the existing
`LLM_ROUTES` JSON map. For example, the evaluation used
`{"directory":{"provider":"bedrock","model_id":"apac.amazon.nova-pro-v1:0"}}`.
Keep `CHAT_PDF_VECTORS`, `CHAT_DOCUMENT_SELECTION`, `CHAT_ENABLED` and
`LLM_ENABLED` enabled for this path. Without a directory target the extra
call is disabled. Changing model routes changes the public cache key.

This adds one paid model request per eligible uncached search, potentially
in addition to empty-result recovery and answer selection. It sends a redacted
question and up to 128 unique applicable public prose headings with 140-character
previews. Larger or ambiguous indexes skip expansion. The model can only
nominate exact document headings. The retriever keeps the first result,
adds up to three suggestions and fills remaining places in the original order.
An empty result after recovery stays empty. Changed rankings receive the
stricter grounding check against the full source clauses. Comparisons,
definition requests detected by the retriever, and exact lookups bypass this step.

See [the paired evaluation](evals/directory.md). Verify saved rankings with
`uv run python -m evals.directory`. For a paid rerun, configure the above
route, Bedrock, no model fallback and the imported pgvector snapshot, then
append `--live`. Checkpoints live under `.diagnostics/directory/`.

### Enrolled member documents

Run `uv sync --locked` and `uv run python -m app.db.customers migrate` before deploying the API. The migration adds separate nullable fields for the signed gateway method and a customer-reported method. Receipts label customer reports and always prefer the gateway method. Old transactions can lack a method or gateway ID. The download uses only posted payments and applied captures and never contacts Razorpay.

Install DejaVu Sans regular and bold (Debian package `fonts-dejavu-core`) or set `DOCUMENT_FONT_DIR` to the folder containing DejaVuSans.ttf and DejaVuSans-Bold.ttf. Set `DOCUMENT_ISSUER` and, if appropriate, `DOCUMENT_GSTIN` to verified issuer details. The default issuer is the fictional insurer in the ten demo wordings. A receipt is a payment acknowledgment, not a tax invoice.

All downloads require the member session. Use `GET /me/documents/certificate/{policy_id}`, `GET /me/documents/wording/{policy_id}` or `GET /me/documents/receipt/{payment_id}`. Certificate and receipt details reflect the current member profile. The original PDF must be in the registered catalog and match the enrolled plan ID, name and wording version. A missing or mismatched version returns 409. Retain original wordings when changing the catalog. The active catalog currently supports one version per plan.

## Claim filing and staff review

Use fictional records only. Install the locked dependencies, Poppler (`pdftotext`) and the fonts described under member documents. Run `uv run python -m app.db.customers migrate` before starting an existing development database. A fresh seed includes the tables. The portal and API must run together. See [the claims workflow](docs/claims.md) for role setup, storage, review and test instructions.

### Opt-in live portfolio checks

Use a disposable local PostgreSQL schema whose name starts with `flow_`.
Set its search path in `SURAKSHA_DATABASE_URL` and use an isolated Redis
namespace and test S3 bucket. These checks incur AWS charges.

- Run `uv run python -m evals.live_public_cache --live` with hosted document
  chat, indexed policies and Redis enabled. It checks a cited ambulance
  limit and a repeat cache hit per plan. It removes its temporary answer keys.
- For `uv run python -m evals.live_portfolio --live`, enable email auth,
  disable mock auth, set the environment to test, and enable claim AI.
  Use separate email-authenticated member and officer sessions. First buy
  each plan once with quarterly test net banking and wait for signed captures.
  Supply the two tokens at the hidden prompts. The check reads payments,
  schedules and PDFs, files fictional claims with wording PDFs as test
  attachments, runs reviewer checks and requests more information.
  Use an unversioned test bucket. Each check rolls back its claim and
  deletes its own uploads on exit, including on assertion failures.
  Revoke sessions before disposing of the purchase schema.
