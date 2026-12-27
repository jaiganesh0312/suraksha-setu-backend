# Paired retrieval on ten fictional policies

The largest gain came from admitting more candidates to hosted evidence
selection. Keep Amazon Rerank opt-in. It changed the first result on several
questions, with little net improvement and no gain at rank five.

## Results

Each question has one expected plan, version and section. The table counts
questions with a hit in the first K results, including empty retrievals in
the denominator. These are retrieval results, not answer accuracy.

| Set | Method | Recall@1 | Recall@3 | Recall@5 |
| --- | --- | ---: | ---: | ---: |
| Development, 100 | Hybrid, 0.34 | 72 | 77 | 78 |
| Development, 100 | Same candidates, raw Amazon Rerank | 70 | 78 | 78 |
| Holdout, 40 | Original hybrid, 0.34 | 27 | 30 | 30 |
| Holdout, 40 | Selection hybrid, 0.25 | 33 | 38 | 38 |
| Holdout, 40 | Same candidates, raw Amazon Rerank | 33 | 38 | 38 |
| Holdout, 40 | Same candidates, Amazon Rerank with rule preference | 34 | 38 | 38 |

On the development set, 19 searches were empty and 39 returned a single
clause. Of the remaining 42, raw reranking improved five top-one results and
lost seven (two-sided exact sign test p = 0.774). Four questions would have
taken the local table path in chat. Excluding those, hybrid and raw reranking
both found 74 of 96 targets in the top five.

The 40 holdout questions used different plan-section pairs from development.
All were eligible for prose retrieval. Lowering the selection cutoff recovered
eight top-five hits with no losses. The new pool was empty twice and returned
a singleton eleven times. Among the 27 reranked questions, the corrected
reranker gained two first-place hits and lost one (p = 1). It improved the
claim settlement and initial waiting period questions, and demoted the
cashless approval procedure below a provider definition. The rule preference
kept the operative cumulative bonus clause ahead of its definition.

The two empty results concerned restoring depleted cover (GRP09) and a
first-time buyer's cooling-off period (VAR03). Neither ranking method can
restore a clause missing from the candidate pool. These questions remain
held-out failures. The small samples and shared wording across fictional
products limit generalization to other insurers.

## Method and limits

- The two files of new questions have ten and four questions per product.
  Each request supplies its product code. Only the scorer receives the
  expected section. The tests check for exact normalized repeats in the
  repository's earlier JSON evaluations. Topics and paraphrases can overlap.
- The live experiment used Comprehend and Titan Text Embeddings V2 in
  ap-south-1, the existing 1,192 pgvector document embeddings with HNSW,
  and Amazon Rerank v1 in us-west-2. Scores compare the same up-to-20 prose
  chunks before and after reranking within each plan and version. The
  holdout reused the same query vector for both cosine cutoffs.
- Parallel requests initially hit AWS throttling. Completed results were
  retained and missing rankings resumed at 31-second intervals. All 69
  eligible comparisons have live rankings. Fallback order is never counted
  as a successful rerank. No latency or cost comparison is inferred.
- Development replay across cutoffs from 0.20 through 0.34 indicated that
  0.25 recovered most missing candidates while keeping the pool smaller
  than lower cutoffs. Only hosted document selection uses the revised
  cutoff. Direct retrieval retains 0.34. The second change prioritizes an
  operative clause over a top-ranked definition when their headings match
  within one source and the user did not ask for a definition.
- Separate HTTP smoke checks with hosted selection enabled
  and reranking disabled returned the expected section for five targeted
  development queries. Eight unsupported, ambiguous or unsafe controls
  produced no citations. These checks do not establish an overall
  abstention rate.

## Reproduction

Run `uv run python -m evals.paired cases` and
`uv run python -m evals.paired holdout` against the original local PDFs.
The saved JSON stores clause identifiers as section and part pairs. Each
row records the original hybrid order (`strict`), the candidate order under
test (`hybrid`), the model order (`raw`) and the evaluated order (`semantic`).
The development run predates rule preference. The holdout includes it.
The scorer checks the saved IDs and versions against the catalog and
rejects missing, duplicate or changed candidate sets.

For fresh paid runs, follow the [backend instructions](../README.md#paired-retrieval-evaluation).
