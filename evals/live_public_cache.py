"""Exercise real hosted retrieval twice for each current plan, using a fresh Redis namespace."""

import argparse
import json
import os
import re
from time import monotonic, sleep
from uuid import uuid4

import httpx


def run(interval):
    os.environ["CHAT_CACHE_NAMESPACE"] = "live-" + uuid4().hex
    from fastapi.testclient import TestClient

    from app.api.chat import ChatService
    from app.api.chat_runtime import cache
    from app.db.customers import DATA
    from app.main import app
    from app.rag import documents
    from app.rag.chunk import policy_scope
    from app.rag.settings import settings

    if not (settings.documents_only and cache.redis and cache.redis.ping()):
        raise RuntimeError("Hosted document mode and Redis required")
    plans = [
        p
        for p in json.loads((DATA / "document_plans.json").read_text())
        if p["id"] in documents.catalog()
    ]
    if len(plans) != 10:
        raise RuntimeError("Expected ten active policy PDFs")
    errors = []
    with TestClient(app) as client, policy_scope(documents_only=True):
        service = ChatService()
        if not service.enabled:
            raise RuntimeError("Enable hosted chat first")
        previous = None
        for plan in plans:
            if previous is not None:
                sleep(max(0, previous + interval - monotonic()))
            previous = monotonic()
            code = plan["id"]
            sections = {
                c.section
                for c in documents.index(documents.catalog()[code]).chunks
                if c.heading == "Road Ambulance"
            }
            question = f"What is the road ambulance limit under {plan['name']}?"
            key = cache.key(
                question,
                ("hosted-v1", service.cache_profile, service.synthesis_model, None),
                documents.catalog().values(),
            )
            try:
                start = monotonic()
                first = client.post("/chat", json={"message": question})
                first.raise_for_status()
                result = first.json()
                valid = result["status"] == "answered" and any(
                    c["plan_id"] == code and c["section"] in sections
                    for c in result["citations"]
                )
                value = str(plan["ambulance"]) in re.findall(
                    r"\d+", result["answer"].replace(",", "")
                )
                if not valid or not value:
                    raise ValueError("unverified benefit or citation")
                ttl = cache.redis.ttl(key)
                if ttl <= 0:
                    raise ValueError("missing Redis entry")
                second = client.post("/chat", json={"message": question})
                second.raise_for_status()
                if second.json() != result or "redaction;" in second.headers.get(
                    "server-timing", ""
                ):
                    raise ValueError("repeat missed cache")
                print(code, "verified", round(monotonic() - start, 1), "s", flush=True)
            except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                errors.append(code)
                print(code, str(exc), flush=True)
            finally:
                cache.redis.delete(key)
    if errors:
        raise SystemExit("Failed: " + ", ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        required=True,
        help="Run paid Bedrock calls against the current development database",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=31,
        help="Minimum seconds between fresh queries to respect rerank throughput",
    )
    run(parser.parse_args().interval)
