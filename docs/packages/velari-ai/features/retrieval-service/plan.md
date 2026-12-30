# Plan: working content indexer and retrieval service

**Status:** stage 1 is implemented; stage 2 is not started. Two stages, one PR each.

**Data stays private:** nothing under `data/` is committed. Tests build their own small CSVs, and `/stores/` stays ignored.

## Stage 1: make the indexer work (branch `retrieval-engine`)

- `retrieval_cli.py`: restore the commented-out chunking and indexing in `content-indexer`.
- Skip a dataset with no text and say why. Today that is `orders`, which has no `text_field`; order lookup is left to a structured tool later.
- A missing data file gives a one-line error naming the path, not a traceback.
- Move the vector store settings to `config/services/retrieval_services.yaml`, so indexer and service share one source.
- Include the other 4a files: usecase yaml, prompt template, `vectorstore.py`, `test_corpus.py`.
- Leave out `retrieval/state.py` and `responses.py`: nothing uses them yet.
- Verify: index `faq` twice with local data; the count stays at 20.

## Stage 2: retrieval service (new branch after stage 1 merges)

- `services/svc_retrieval.py` and `services/schema/retrieval.py`, built like the embedding service.
- `GET /collections` lists indexed collections; `POST /search` takes `collection`, `query` and `k`.
- Results carry text, metadata and distance (lower is closer). An unknown collection returns 404 and is not created.
- Read-only: indexing stays in the CLI, so requests cannot name server files.
- The encoder runs in the service process and must match the one used for indexing.
- `RetrievalServiceClient` in `services/client.py`, plus `examples/services/retrieval_svc_cli.py`.
- Add the service to `start_services.py` and allow `--set retrieval.*`.
- Tests in `tests/ai/services/`, using a temporary store and a fake encoder.

## Verify each stage

- `make lint`, `make typecheck`, `make test`, then a live run on an isolated copy.

## Known limits, not addressed here

- Record IDs are a hash of the text: identical rows merge, and edited rows leave the old record behind.
- No authentication, and `faq` answers are returned as metadata, so run it locally only.
