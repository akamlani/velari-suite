# Embedding analysis

Encoding text with `sentence-transformers`, then measuring, projecting and clustering the results. See [plan.md](plan.md) for the work in progress.

## Which notebook

Start with `encoding_flow.ipynb` for the pattern to reuse, since it uses the shared `SentenceTransformerClient`. `encoding.ipynb` is for exploring: it calls the model directly and adds merging, UMAP and clustering.

## Notebooks

| Notebook | Primary integrations | Category | Description | Dependencies |
|---|---|---|---|---|
| `examples/ai/retrieval/stf/encoding.ipynb` | <ul><li>sentence-transformers</li><li>scikit-learn</li><li>Plotly</li></ul> | Encoding and clustering | Encodes FAQ questions, compares objectives, merges models, plots them with UMAP and clusters them with HDBSCAN. | <ul><li>Downloaded model</li><li><code>data/cs/datasets/faq.csv</code> (local only, not in Git)</li><li><code>velari-ai-evals</code> for cluster scores</li></ul> |
| `examples/ai/retrieval/stf/encoding_flow.ipynb` | <ul><li>sentence-transformers</li></ul> | Encoding workflow | Counts tokens, sizes the texts and embeds the FAQ questions with the shared `SentenceTransformerClient`. | <ul><li>Downloaded model</li><li><code>data/cs/datasets/faq.csv</code> (local only, not in Git)</li></ul> |

Both also use `examples/imports_common.py`.

## Modules

| File | Provides |
|---|---|
| `packages/velari-ai/velari_ai/integrations/sklearn/partition.py` | `cross_val_scores`, `DataPartition`, `TargetKind` |
| `packages/velari-core/velari_core/core/transforms/transform.py` | `trsfrm_standardize` (z-score), alongside the existing transforms |

## Unused files

"Unused" means nothing else in the repository imports the file, apart from its tests.

| File | In Git | Description |
|---|---|---|
| `packages/velari-ai/velari_ai/integrations/sklearn/partition.py` | No | Data split summaries, ready for use. |
| `packages/velari-ai/velari_ai/integrations/arize/evaluation.py` | No | Draft Phoenix evaluators; left for a later phase. |

## Guides

- [Encoding text](encoding.md)
- [Projecting and clustering embeddings](clustering.md)
- [MLflow dataset tracking](../../../../../integrations/mlflow/datasets.md)
