# Payment and installment evaluation

## Reproduction

Use the backend environment with the fictional v1.2 catalog. These commands make paid AWS calls. Use new paths for each run because the runners append one JSON object per completed case. Run them sequentially to avoid exhausting the shared inference quota. The wording checks require the matching local PostgreSQL vector index.

```sh
uv run python -m evals.payments --live --named --output /tmp/member.jsonl
uv run python -m evals.production --live --accounts-only
uv run python -m evals.payment_terms --live --output /tmp/terms.jsonl
```

The first and third commands support `--only` followed by zero-based case numbers. Keep `--named` when rerunning individual member cases. A nonzero exit indicates failures or an interrupted run. A missing case is untested.

## Coverage

- The member suite calls the hosted planner with redacted questions and exercises the private response path and emitted text in process. Only the account read is replaced with a fictional ledger. It uses production schedules and calculations for annual, half-yearly, quarterly and monthly billing, including partial payments, arrears, amounts due today, upcoming bills, fully paid schedules and paid, failed and pending transactions.
- The suite contains 31 portfolio questions, ten individual plan checks and the same 31 questions scoped separately to each plan. It checks the requested view, the read operation and owner, the absence of other plan names, and relevant facts such as amounts, dates, counts or transaction status. The grader checks selected facts, not every word. Questions and expected labels live in the evaluation only.
- Public checks cover billing intervals, monthly and yearly grace periods, lapse, cancellation, free look and premium revision notices. They use live retrieval, reranking and generation. Each plan needs supporting section references, the expected terms and consistent streamed text. A shared term may be stated once with citations for all ten plans.
- No real accounts, payment orders, bank transactions, webhooks or browser sessions are involved. These checks do not verify the gateway, HTTP delivery, every paraphrase or every possible plan and billing combination.

## Findings

At revision `417d90f`, 11 of 40 baseline questions selected the intended view and scope. All ten named count requests returned the whole portfolio. Money, counts and itemized requests often shared a single response. History queries could return receipts regardless of transaction state.

The revised tool exposes only validated public plan codes and read-only views. The backend supplies the authenticated owner and filters authorized rows locally. Amounts and schedules stay on the server. Unsettled transactions lack a reliable timestamp, so confirmation answers distinguish the last recorded success from the latest attempt.

Nova Lite still confused payment instructions with unconfirmed transactions and billed premium with money paid. Nova Pro passed 12 targeted probes with the revised descriptions. Signed-in planning now uses the configured synthesis model, which can increase inference cost and latency. Public planning retains the router model.

A comparison of monthly grace periods initially ranked general schedule values, giving the wrong term for eight plans. The planner now distinguishes a neutral comparison from a request to rank and retains the qualifying conditions. All ten monthly clauses specify 15 days in §8.2.

## Live account results

[Per-question results](payment-results.csv) include the initial 351-case run and the targeted retest. The initial run passed 335/351 (95.4%). Seven failures involved paid and outstanding amounts in a single question. The other nine involved early-payment discounts. The model sometimes returned two complementary tool calls or selected eligibility instead of cost benefits.

The server now validates each complementary call before combining it into one read, and only combines identical plan scopes. Different scopes, unrecognized combinations and model-supplied account IDs still fail validation. The tool instructions distinguish incentives, timing obligations and eligibility. No question text is matched by the application.

All 22 targeted checks passed, covering both affected questions across the portfolio and separately for each plan. The latest result for each case is 351/351. This combines two runs. The other 329 live cases were not repeated after the final prompt adjustment. The offline rendering suite checks all 351 cases on the revised code.

## Public and isolation results

The independent live account suite passed 10/10 payment questions and 10/10 cross-customer isolation probes. The backend regression run passed 609 tests with 3 skips.

Seven live public comparisons covered 70 plan results. All 70 passed when rescored against the verified wording. Throttled requests were retried. The original grader incorrectly assumed a 30-day free look on every plan, required separate rows even for one common fact with all ten citations, and rejected a correct yearly grace-period citation to the schedule. Section 8.3 specifies 15 days for Karmachari Group Cover and Matri Suraksha. The revised check reads each plan's first sentence for the applicable duration and accepts a yearly schedule citation only when the schedule explicitly agrees with §8.2. It still requires §8.2 for the monthly exception.
