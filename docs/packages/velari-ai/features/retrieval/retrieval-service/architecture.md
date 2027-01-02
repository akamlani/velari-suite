# Retrieval service architecture

The indexer exists (see [README.md](README.md) for its status). Everything about the service is proposed and not built. Stages are in [plan.md](plan.md).

## Overview

```mermaid
flowchart LR
    U[usecase yaml] --> I[indexer CLI]
    D[(data/ or web URLs)] --> I
    R[retrieval settings] --> I
    I --> S[(Chroma under stores/)]
    R -.-> V[retrieval service]
    S -.-> V
    C[RetrievalServiceClient] -.-> V
```

Solid lines exist today; dotted lines are proposed. The indexer is the only writer, and the service only reads.

## Indexing

For each dataset in a usecase file:

1. `AutoLoader` and `DocumentCorpus.load()` read it into documents with core metadata.
2. `DocumentCorpus.enrich()` adds page or table metadata.
3. `DocumentChunker.split_documents()` splits documents into chunks.
4. `ChromaVectorStorage.create_index()` embeds the chunks and upserts them.

Each dataset has one collection, named `<collection_prefix>-<dataset>`, using cosine distance.

A record's ID is a hash of its text. Reindexing unchanged data adds nothing; identical texts merge; an edited text leaves its old record behind.

## Settings

In `config/services/retrieval_services.yaml`, used by the indexer today and by the service once built.

- `persist_directory`: where Chroma writes.
- `collection_prefix`: start of each collection name.
- `encoder`: embedding provider and model. Indexing and search must use the same one.
- `index.batch_size`: passed to the store, which does not use it yet.

## Service (proposed)

Modules, following the embedding service:

- `velari_ai/services/svc_retrieval.py`: routes and startup.
- `velari_ai/services/schema/retrieval.py`: request and response models.
- `velari_ai/services/client.py`: `RetrievalServiceClient`.

Endpoints:

- `GET /collections`: names of the indexed collections.
- `POST /search`: `{collection, query, k}` in; `results` out, each with `text`, `metadata` and `distance` (lower is closer).

The encoder loads once at startup, in the service process.

### Errors

- Unknown collection: 404. The service checks before loading, because `ChromaVectorStorage.load()` creates a missing collection.
- Invalid request: 422.
- Encoder or store failure: 500, not an empty result.

## Security and privacy

- No authentication, so bind to localhost.
- Results include record metadata, which for table data holds the other columns.
- Source data and indexes are never committed.

## Open questions

- How should `orders` be served: a text field, or a structured lookup tool?
- Can the indexer and a running service safely share one Chroma directory? Test before relying on it.
