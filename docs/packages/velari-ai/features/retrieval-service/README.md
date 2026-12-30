# Retrieval service

Indexes the datasets listed in a usecase file into vector collections, and will serve search over them.

See [plan.md](plan.md) for the stages and decisions.

## Status

- **Indexer:** `content-indexer` indexes `faq` and skips `orders`, which has no `text_field`.
- **Service:** not built yet.

## Usage

Run from the repo root.

Index every dataset in a usecase:

```bash
uv run --extra agents python examples/ai/integrations/langchain/retrieval/retrieval_cli.py content-indexer -f config/usecases/cs/support.yaml
```

This indexes `faq` into `catalog-faq` and skips `orders` with a message.

Index one dataset with `-d`:

```bash
uv run --extra agents python examples/ai/integrations/langchain/retrieval/retrieval_cli.py content-indexer -f config/usecases/cs/support.yaml -d faq
```

Inspect a dataset's documents and token counts without indexing:

```bash
uv run --extra agents python examples/ai/integrations/langchain/retrieval/retrieval_cli.py content-analysis -f config/usecases/cs/support.yaml -d faq
```

Options for `content-indexer`:

- `-f`, `--file`: usecase file (required).
- `-d`, `--dataset`: one dataset by name; omit for all.
- `-r`, `--retrieval-config`: vector store and encoder settings; defaults to `config/services/retrieval_services.yaml`.

Rerunning with unchanged data does not duplicate records.

## Files

- `examples/ai/integrations/langchain/retrieval/retrieval_cli.py`: the CLI.
- `config/usecases/cs/support.yaml`: customer support datasets.
- `config/services/retrieval_services.yaml`: vector store and encoder settings.

## LangChain and LangGraph retrieval files

Paths are relative to `packages/velari-ai/velari_ai/`.

### Used by the indexer

- `integrations/langchain/loaders/loader.py`: reads files and web pages into documents.
- `integrations/langchain/loaders/corpus.py`: groups a dataset's documents and reports token counts.
- `integrations/langchain/loaders/metadata.py`: the metadata attached to each document.
- `integrations/langchain/chunking.py`: splits documents into chunks.
- `integrations/langchain/models/provider.py`: builds the embedding model.
- `integrations/langchain/store/vectorstore.py`: writes to and searches Chroma.

### Not used by the indexer

No LangGraph code performs retrieval yet.

- `integrations/langchain/langgraph/graph.py`: graph building, used by the agent code.
- `integrations/langchain/langgraph/nodes/types.py`: graph node base classes.
- `integrations/langchain/langgraph/nodes/routes.py`: routing between nodes; a retrieval graph appears only in its docstring example.
- `integrations/langchain/langgraph/nodes/tasks.py`: empty.

## The `ai/retrieval` folder

`packages/velari-ai/velari_ai/ai/retrieval/` holds retrieval definitions that don't depend on LangChain. `responses.py` and `state.py` are currently unused.

| File | Contents | Used by the indexer | In the indexer's PR |
|---|---|---|---|
| `types.py` | Search and chunking enums and settings: `RetrieverStrategy`, `ChunkingConfig`, `RetrievalConfig` and others | Yes | Already in `main` |
| `vectorstore.py` | `VectorStore`, the interface the Chroma store implements | Yes | Already in `main` |
| `responses.py` | **Unused.** `QueryRoute` and `QueryRewrite` output models; nothing calls them yet | No | No |
| `state.py` | **Unused.** Import lines only | No | No |

## Data

The customer support CSVs live under `data/cs/datasets/` and are kept local and private; supply your own copies.
Indexes are written under `stores/`. Git ignores both folders.
