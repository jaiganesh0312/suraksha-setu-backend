# P2 Batch 3 — finding relevant clauses outside the shortlist

## Diagnosis

On an exact cosine replay with live Titan embeddings, none of the 15 target
sections appeared in the local lexical list. The following are ranks within
each verified plan and version, before fusion. The prior hosted threshold
was 0.25. Sections in this report are evaluation labels only.

| Plan | Section | Dense rank | Cosine |
| --- | --- | ---: | ---: |
| AAR01 | 3.11 | 8 | 0.1441 |
| AAR01 | 7.1 | 6 | 0.346 |
| AAR01 | 3.6 | 15 | 0.2322 |
| GBH05 | 8.2 | 9 | 0.2001 |
| KUT02 | 8.7 | 3 | 0.1805 |
| MAT04 | 3.11 | 10 | 0.1196 |
| MAT04 | 7.5 | 7 | 0.2241 |
| NAR08 | 6.2 | 6 | 0.3001 |
| PRM10 | 7.2 | 25 | 0.1691 |
| PRM10 | 8.4 | 3 | 0.2305 |
| SUP06 | 7.1 | 7 | 0.3396 |
| SUP06 | 8.2 | 3 | 0.2164 |
| SUP06 | 6.1 | 3 | 0.2241 |
| VAR03 | 3.11 | 10 | 0.2425 |
| VAR03 | 7.2 | 25 | 0.2154 |

Ten targets were below threshold within the nearest 20. Three cleared
threshold at ranks 6–7. Two fell outside the nearest 20 altogether.
Thirteen searches returned other clauses, so empty-search recovery did
not run. The other two found definitions on the original run.

The optional directory route presents the policy's own headings and short
previews to a model outside the database transaction. It can reach clauses
absent from both shortlists. Exact string lookup maps a suggestion to one
verified clause. Unknown suggestions are discarded independently and duplicates
are removed. The top hybrid hit remains in place. A failed expansion leaves
the ranking unchanged. No benefit names, section numbers or product-specific
rules were added to retrieval.

## Evaluation design

The 15 misses are development cases. Nova Lite and Nova Pro were tried on
these cases. The configured Pro route found all 15 in the top three on the
paired replay. One was already recovered by the baseline on that replay,
for 14 paired wins. None was first.

The separate 150-question set was written against the fictional contracts,
15 per plan. The tests check normalized prompt uniqueness and disjoint
plan/section pairs against all three earlier paired sets. Its SHA-256 is
`30ba2d874917a47073f6d19a7bf288cac0815c46bede854cded0fb3eb138914b`.
An initial run was interrupted by throttling. The same frozen questions were
used after fixing the handling of extraneous model headings observed on the
development cases. No question or label was changed based on results.

Each pair shares a redacted question, Titan v2 embedding, pgvector snapshot,
lexical results and any Nova Lite empty-search recovery. The second arm adds
the Bedrock Nova Pro directory step. Optional Amazon Rerank was disabled.
The evaluator compares section presence among prose candidates before the
final answer selector. A hit does not establish a correct customer answer.

## Frozen holdout results

| Cutoff | Batch 2 | With directory | Wins | Losses |
| --- | ---: | ---: | ---: | ---: |
| 1 | 106/150 | 106/150 | 0 | 0 |
| 3 | 123/150 | 147/150 | 24 | 0 |
| 5 | 126/150 | 147/150 | 21 | 0 |

Top-five recall increased from 84% to 98%. The paired two-sided sign test
on the 21 discordant questions gives p < 0.000001. Related policy templates
limit generalization. KUT02 had one exact-table route. Its unchanged hybrid
baseline is counted in both arms for this retrieval-only comparison. Excluding
it gives 125/149 versus 146/149. The three remaining misses are GBH05 and
SUP06 on the effect of room upgrades (§6.2) and MAT04 on the exception to
the moratorium (§8.7). They were left in the score without retuning.

The 149 successful additional Nova Pro calls used 372,824 input and 4,773
output tokens. Median successful call latency was 801 ms (95th percentile
1,092 ms), excluding throttle delays, other models and database time.
The experiment retried explicit unavailability. Production preserves the
previous ranking when directory inference is unavailable. Enabling this
route for every qualifying query has a cost and quota impact.

## Live chat safety check

The initial end-to-end run returned unrelated exclusion citations for two
unsupported requests. The final path preserves empty recovery results and
applies the stricter answer check to any change in ranked evidence. Neither
change alters the scored candidate lists, since all 165 baseline lists
were nonempty and the stricter check runs downstream.

On a separate live chat replay, nine unsupported questions produced abstentions
and one was refused. None returned citations. Of the 15 development questions,
12 replies cited the intended provision. MAT04 §3.11, PRM10 §7.2 and VAR03
§7.2 received abstentions. This is a citation check, not a review of every
answer or a guarantee of factual accuracy. The 150 fresh questions were
evaluated for retrieval only.
