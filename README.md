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

## Splitting long clauses

Use `load_chunks()` for the default 400 estimated tokens per embedding input, including the metadata prefix. Oversized sections overlap by 50 estimated body tokens. Cuts prefer paragraph breaks, then sentence endings, whitespace and finally local token boundaries. The local regex counts short alphanumeric groups, spaces and individual symbols. Verify limits against the chosen provider before embedding.

Use `load_chunks(config=None)` for the original heading-only baseline or pass `SplitConfig(max_tokens=300, overlap=30)` from app.rag.split to experiment. Each part has a one-based part number and a zero-based character offset within the stripped section body. Index by plan, version, section and part.

Filter primary retrieval by plan and version when known. Score the original top five before calling `expand_context(hits, corpus)`. This helper adds waiting periods, co-payment and exclusions for benefit questions, plus sum insured for room rent, from the matching plan and version only. The mapping assumes the supplied policy layout.

## Policy embeddings

Use the AWS CLI with the intended profile and region. The default command validates cached vectors and reports missing inputs without contacting AWS.

```sh
uv run python -m app.rag.embed
```

To authorize a paid run, append `--max-calls N` with the approved number of missing inputs. The command stops before invocation if the missing count exceeds N. Each distinct input is sent to Amazon Titan Text Embeddings V2 with 1024 dimensions and normalization enabled. Automatic CLI retries are disabled. Only policy embedding text is submitted.

Keep the ignored .embedding-cache/vectors.sqlite3 file between runs. Each successful response is committed separately. Join vectors.id to key(chunk.embedding_text) in app.rag.embed, which includes the model ID and request settings. A fresh checkout lacks this cache. Check the missing count before any rerun, especially after a timeout where AWS may have processed a request without returning a response.
