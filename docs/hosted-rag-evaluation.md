# Hosted PDF evaluation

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
