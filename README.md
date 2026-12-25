# SurakshaSetu backend

FastAPI health check and policy ingestion for a fictional health insurance copilot.
From the repository root, use Python 3.12+ and uv.

```sh
uv sync --locked
uv run python -m app.rag.chunk
uv run python -m pytest -q
uv run fastapi dev app/main.py
```

GET /health returns `{"status":"ok"}`. Chunking and tests run offline once dependencies are installed.

## Policy ingestion

Only data/policies/*.md enters the chunker. Each nonempty numbered section keeps its original body, heading path, filename, plan, version and section number. For example, Setu Family v1.0 §4.5 carries the heading Benefits > Maternity. Empty §4 is a parent heading only.

The snapshot contains 42 chunks. Tests check that all 36 numbered evaluation targets exist. Retrieval recall@5 still requires ranking results for each question. Score the unsupported and security prompts separately.

## Fictional fixtures

The checked-in data is ready to use. Running scripts/generate_data.py writes a data/ directory relative to the current working directory and can overwrite fixtures. To regenerate separately from the repository root, run

```sh
root="$PWD"
scratch=$(mktemp -d)
(cd "$scratch" && "$root/.venv/bin/python" "$root/scripts/generate_data.py")
diff -qr data "$scratch/data"
```

Customer, policy, payment and claim rows can differ from the original snapshot after eligibility changes. Review differences before replacing any fixtures.
