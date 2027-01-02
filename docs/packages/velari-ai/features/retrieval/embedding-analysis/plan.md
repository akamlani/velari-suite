# Plan: embedding analysis (4c)

**Status:** in progress. One PR from branch `embedding-analysis`; the owner reviews and merges it.

## Files in the PR

- `packages/velari-ai/velari_ai/integrations/sklearn/partition.py` (new): cross-validation scores and data split summaries.
- `packages/velari-core/velari_core/core/transforms/transform.py` (changed): adds `trsfrm_standardize`.
- `tests/ai/integrations/sklearn/test_partition.py`, `tests/core/test_transform.py`, `tests/data/test_info.py` (new).
- `examples/ai/retrieval/stf/encoding.ipynb` (moved from `examples/ai/integrations/stf/`).
- `examples/ai/retrieval/stf/encoding_flow.ipynb` (new): token counts, text sizes and FAQ embeddings.
- `docs/integrations/mlflow/datasets.md` (new): record of the MLflow dataset work.
- `docs/packages/velari-ai/features/retrieval/embedding-analysis/` (new): this plan, the README and the encoding and clustering guides.
- `docs/packages/velari-ai-evals/grader.md` (changed): drops a reference to a removed file.

## Files left out

- `packages/velari-ai/velari_ai/integrations/arize/evaluation.py`: a draft; see the later phase.

## Dependencies

- `partition.py`: `numpy`, `pandas`, `scikit-learn`, all declared by `velari-ai`.
- `transform.py`: `numpy`.
- Notebooks: `velari-core`, `velari-data`, `velari-ai`, `velari-ai-evals`, `examples/imports_common.py`, a downloaded `sentence-transformers` model and the local `data/cs/datasets/faq.csv`.

## Steps

1. Notebooks (move done): moved to `examples/ai/retrieval/stf/` and doc paths updated.
2. Run both notebooks (done): no errors, fresh output saved so it shows on GitHub. The output includes rows of `faq.csv`, as `encoding.ipynb` on `main` already does.
3. Strip local folder paths from the saved warnings (done).
4. Review `partition.py`, `transform.py` and their tests (done): fixed three edge cases in `partition.py` and added tests.
5. Review the `docs/integrations/` files (done): the four `stf` files are replaced by the two guides.
6. Verify on a copy with only the PR's files: ruff, pyright, `ty`, tests; then commit, push and open the PR.

## Later phase: Arize evaluators

A separate PR. Finish `integrations/arize/evaluation.py`: give `EvaluationHarness` real configuration, remove commented-out code and the unused import, add type annotations and tests.

## Later phase: explain query alignment

Show why a query lands near a category and what would change it: cosine scores per category, which words pull the query away, and suggested edits. Measure on full vectors and use UMAP only to display. Changes `encoding.ipynb` only.

## Limits

- Nothing uses `partition.py` or `trsfrm_standardize` yet apart from their tests.
- The notebooks are not executed by CI.
