"""Synthetic PDF ranking probes. Hosted embedding requires explicit opt-in."""

import argparse

from app.rag.embed import build_texts
from evals.challenge import cached_queries
from evals.pdf_transfer import evaluate, unit
from evals.questions import QUERY_CACHE

PROBES = {
    "Can I claim scans done before admission and how far back?": "Pre-hospitalisation",
    "Will follow-up bills after discharge be reimbursed and for how long?": "Post-hospitalisation",
    "How much is paid for emergency transport by road to hospital?": "Road Ambulance",
    "How long must I wait for cover for an illness diagnosed before joining?": "Pre-Existing Diseases",
    "What percentage of an approved hospital bill must I pay myself?": "Co-payment",
    "When does the waiting period end for a condition I already had?": "Pre-Existing Diseases",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-calls", type=int, default=0)
    args = parser.parse_args()
    build_texts(PROBES, QUERY_CACHE, args.max_calls)
    rows = [{"question": q} for q in PROBES]
    evaluate([(r["question"], unit(v)) for r, v in cached_queries(rows)], PROBES)
