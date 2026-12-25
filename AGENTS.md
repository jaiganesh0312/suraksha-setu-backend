# SurakshaSetu contributor guide

This repository contains the FastAPI backend. Run uv run python -m pytest before sharing changes.

## Data and eligibility

- Use fictional data only. The checked-in snapshot lives in data/. The generator writes data/ under its working directory. Generate into a separate scratch directory and review differences before replacing fixtures.
- Keep scripts/generate_data.py, plans.json, policy §2, evaluation answers and PRD §4 consistent. Use inclusive min_age and max_age. Basic accepts 18–60, Family 18–65 and Senior 50–80. Family covers one adult in v1.
- Calculate eligibility and premiums in code. Test Senior at 49, 50, 51, 80 and 81. Age 50 qualifies and still uses the 1.4 premium factor.

## Chat and privacy

- Resolve identity from the verified token. Scope all API and MCP reads to the owner, including claims joined through policies. Never accept a customer ID from chat or a model.
- Mask personal data before logging, tracing or sending text to hosted generation and embedding models. Keep secrets out of source control.
- Cache only public policy answers. Bypass both reads and writes for mixed or personal turns. Never cache claim status.
- Run independent intents concurrently and return one checked response. Show live claim fields directly. Distinguish a failed lookup from an empty result. Never decide a claim or give medical advice.
- Offer a ticket when evidence is missing. Activate a purchase only after a verified test webhook.
- Use configurable, low-cost hosted models. Evaluate candidates against cost, latency and grounding before committing to a provider.

## Retrieval and verification

- Split policy Markdown by numbered headings. Preserve plan_id, version, section as a string, parent heading and original text. Keep exceptions with the rule they qualify. Embed only policy content in the shared index.
- Start with exact cosine search. Cite the matching plan and section for each coverage statement. Check supporting clauses for waits and exclusions.
- Score recall@5 on the numbered questions in eval_questions.json. A hit requires both plan and section in the same result. Never feed expected labels to the retriever. Test none and security separately for abstention and refusal.
- Report measured results separately from PRD targets. Include cross-customer API, MCP, chat and cache checks when those paths exist.
