# Embedding service (sentence-transformers) in `velari_ai/services/`

## Context
Add a FastAPI service that serves sentence-transformers embeddings, built on the existing base in
`velari_core/integrations/fastapi/` (`Server`, `ServiceSettings`, `get_settings`, `raise_exception` +
`ApiException` subclasses, shared `/`, `/health`, `/system` routes). Model handling reuses
`velari_ai/integrations/stf/client.py::SentenceTransformerClient` (cache dir, normalized vectors,
token-count usage, `trust_remote_code=False`, returns `EmbeddingResult`).

Decided with the user:
- **Model policy:** a default model is loaded eagerly at startup (Option A). A request may name a
  different model, which is loaded lazily and cached (Option B), with explicit error handling.
- Files: `velari_ai/services/svc_embed.py` (server), `velari_ai/services/client.py` (typed client),
  `config/services/vector_services.yaml` (config), examples in `examples/services/` (currently an
  empty dir), tests under `tests/ai/services/`.
- Note: the user's "velari_core/services/" is really `velari_core/integrations/fastapi/` (confirmed).

## Files
**New**
- `config/services/vector_services.yaml` — same keys as `core_services.yaml` (`info`, `connection` port 8002,
  `cors`, `templates`) plus an `embedding:` block: `default_model` (`sentence-transformers/all-mpnet-base-v2`,
  matching the gateway adapter's `_DEFAULT_MODEL`) and `max_cached_models` (cap on lazily loaded models, e.g. 3).
- `packages/velari-ai/velari_ai/services/svc_embed.py` — no `__init__.py` (namespace pkg, per dev_guides).
  Mirrors `integrations/fastapi/services/core.py`: `_lifespan` loads the default model, `Server.from_yaml(...)`,
  `register_router`, `app = _server.app`, `__main__` runs the server. Contains:
  - `ModelPool` — default model pinned; extras in an LRU `OrderedDict` capped at `max_cached_models`;
    `threading.Lock` around load so concurrent requests don't double-load (sync endpoints run in a threadpool).
    Stored on `app.state.models`; accessed via a small `get_pool(request)` dependency (like `deps.get_settings`).
  - pydantic schemas (live in `velari_ai/services/schema/embeddings.py`, imported by `svc_embed.py`): `EmbedRequest{texts: List[str] (min_length=1), model: Optional[str]}`,
    `EmbedResponse{model, embeddings, usage{input_tokens,total_tokens}, latency_sec}`, `ModelsResponse`.
  - router: `POST /embed`, `GET /models` (default + currently loaded), plus the core router's `/`, `/health`, `/system`
    by also registering `velari_core...routers.route.router`.
- `packages/velari-ai/velari_ai/services/client.py` — `EmbeddingServiceClient` wrapping
  `velari_core.core.services.client.HttpClient`: `embed(texts, model=None) -> EmbeddingResult`
  (reuses `ai/types.py` dataclasses), raising a clear error on non-2xx (check how `HttpClient.post` surfaces errors first).
- `examples/services/start_services.py` (Typer launcher: `list`, `start <core|vector> [--host --port --set k=v]`) and
  `examples/services/embed_svc_cli.py` (Typer client: `embed`, `models`).
- `tests/ai/services/test_svc_embed.py`, `tests/ai/services/test_client.py`.

**Modified**
- `packages/velari-ai/pyproject.toml` — only if `uvicorn` isn't already resolved (`Server.run()` imports it lazily; `fastapi` comes via velari-core). Verify with `uv run python -c "import uvicorn"`.
- `README.md` directory-structure section — add `services/` and `vector_services.yaml`.

## Error handling (uses existing `ApiException` handlers → `{code, message}` JSON)
- Empty/invalid `texts` → 422 via pydantic (existing `validation_handler`).
- Requested model can't be resolved/downloaded (`OSError`/`ValueError` from `SentenceTransformer(...)`, e.g. repo not found) → `InvalidPayloadException` (400) naming the model; nothing cached on failure.
- Other load failure (OOM, corrupt cache) → `ServiceException` (503). Encode failure → `ServerException` (500).
- Default model failing at startup should fail fast (log + raise from lifespan).
- Safety: lazy loading uses the client's `trust_remote_code=False`; the cache cap bounds memory. An allowlist is intentionally out of scope (user chose open Option B) — flag as a follow-up risk: arbitrary hub ids trigger downloads.
- Logging via f-strings; Google-style docstrings with realistic `Examples:`; typing per dev_guides (`List`, `Dict`, return types on everything); `object` base on plain classes; import alignment per import_guides (relative imports inside the package).

## Tests (pytest built-ins only; fake `SentenceTransformerClient` via `monkeypatch`, as in `tests/ai/integrations/stf/test_client.py`; `with TestClient(app)` so lifespan runs)
- default model used when `model` omitted, response echoes it
- different model → lazily loaded once, reused on second call (parametrize not needed)
- unknown model → 400, not cached
- cache cap evicts oldest non-default model; default never evicted
- empty `texts` → 422
- client: `embed()` parses response into `EmbeddingResult` (fake transport/post)
One behavior per test; no docstrings on tests; module under test imported inside each test.

## Verification
1. `uv run pytest tests/ai/services -q`, then full `uv run pytest -q` (confirm only known pre-existing failures).
2. `make typecheck` (pyright), `make lint`/`make format`; `mcp__ide__getDiagnostics` if the IDE MCP connects, else say it was skipped.
3. Live run: `uv run python examples/services/start_services.py start vector`, then `curl` `/health`, `POST /embed` (default), `POST /embed` with `"model":"sentence-transformers/all-MiniLM-L6-v2"`, and a bogus model (expect 400); run the example client. Confirm docstring `Examples:` output matches.
4. Cleanup (agent_guides): stop the server; if the live run downloaded models into the shared HF cache (`read_cache_dir(app="huggingface/hub")`) that weren't there before, remove them; remove any scratch files.
