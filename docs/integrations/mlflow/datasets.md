# `velari_ai.integrations.mlflow.registry.DatasetRegistry` — Dataset Creation & Tracking Plan

Plan for managed evaluation datasets on MLflow (`mlflow.genai.datasets`, pinned `mlflow>=3.17`, resolved 3.17.2). Status: **implemented**: `DatasetRegistry` in `registry.py`, the `dataset` group in `registry_cli.py`, and the README section.

## Context

`integrations/mlflow/` has prompt and model registries (`registry.py`, `client.py`) but no way to create, evolve, and track evaluation datasets. Arize already has `DatasetRegistry` (`integrations/arize/registry.py`: `create/extend/get/list/to_dataframe/has`, DataFrame in with `input_keys`/`output_keys`). The two share one abstract contract, `DatasetRegistryInterface`, so their names line up.

Scope: managed evaluation datasets only. Run-level lineage (`mlflow.data.from_pandas` + `log_input`) is out of scope.

## Placement

`DatasetRegistry` goes in the existing `packages/velari-ai/velari_ai/integrations/mlflow/registry.py`, alongside `PromptRegistry` and `ArtifactRegistry`. Arize keeps its `DatasetRegistry` in `integrations/arize/registry.py`, so the MLflow registries stay co-located the same way. It takes a `Connector` (`connection.py`) like its siblings. No new module and no `__init__.py` (namespace package).

## MLflow constraints (verified against 3.17.2)

| Fact | Consequence |
|---|---|
| `get_dataset(version=...)` is Databricks-only; OSS raises `NotImplementedError` | Versioning needs our own snapshot mechanism |
| `merge_records` takes `list[dict]` or a DataFrame with an `inputs` column and optional `expectations`/`tags`; it upserts and does not bump a version | `extend` is the add-rows path (Arize's append is a special case) |
| Records are `{inputs, expectations, tags}` | `from_dataframe` maps `input_keys`/`output_keys` columns into this shape |
| `create_dataset` needs an experiment (explicit or inferred) | Default to the experiment `Connector` set from `project_name` |
| `genai.datasets` is global-state | Constructor calls `mlflow.set_tracking_uri(connector.url)`, as `PromptRegistry` does |

## Shared contract: `DatasetRegistryInterface`

Both `DatasetRegistry` classes (Arize and MLflow) subclass `velari_data.registry.DatasetRegistryInterface`, an abstract subclass of `Registry` declared beside it. `Registry` itself is unchanged, since prompt registries have nothing to extend. pyright checks overrides against it (`reportIncompatibleMethodOverride`), so signature drift is caught.

| Method | Declared signature | Notes |
|---|---|---|
| `create` | `(name, df_records, input_keys, output_keys=None, description=None, metadata_keys=None, **kwargs)` | Backends may loosen (MLflow makes `df_records`/`input_keys` optional) but not narrow |
| `extend` | `(dataset, df_records, input_keys, output_keys=None, metadata_keys=None, **kwargs)` | `dataset` is a name or the backend's dataset object |
| `get` | `(name)` | From `Registry`; Arize also takes `version_id` |
| `list` | `(**kwargs)` | From `Registry`; Arize returns summaries, MLflow full objects |
| `has`, `in`, `len`, iteration, `to_dataframe()` | | From `Registry`; `to_dataframe()` lists the datasets |

Shared names: `df_records` (the repo's `df_` prefix rule for DataFrames), `input_keys`, `output_keys`, `description`, `metadata_keys` (per-record metadata columns; MLflow stores them as each record's `tags`).

`extend` is deliberately neutral about overlapping rows: Phoenix **appends** (duplicates possible, new native version), MLflow **upserts** (no version). Each docstring says which.

## API: `DatasetRegistry(DatasetRegistryInterface)` (MLflow)

| Method | Wraps |
|---|---|
| `create(name, df_records=None, input_keys=None, output_keys=None, description=None, metadata_keys=None, dataset_tags=None, experiment_id=None, **kwargs)` | `create_dataset` + optional initial `merge_records`; `dataset_tags` set at creation; `**kwargs` go to `create_dataset` |
| `get(name)` | `get_dataset(name=...)`; returns an `EvaluationDataset` (latest). Records come from its `.to_df()` |
| `has(name)` | Inherited from `Registry` (try/except around `get`) |
| `extend(dataset, df_records, input_keys, output_keys=None, metadata_keys=None, dataset_tags=None)` | `get_dataset(...).merge_records`; `dataset_tags` upserts dataset tags via `set_dataset_tags`; backend-specific `**kwargs` (e.g. Phoenix's `split_key`) raise `TypeError` |
| `update(name, dataset_tags)` | Metadata-only change. One dict: values are set via `set_dataset_tags`, `None` values are removed via `delete_dataset_tag` (done by `update` itself, because MLflow 3.17.2's `set_dataset_tags` ignores `None` on the sqlite store despite its docs) |
| `delete(name, record_ids=None, dataset_tags=None)` | No extras: `delete_dataset`; `record_ids`: `delete_records`; `dataset_tags` (a list of keys): `delete_dataset_tag` |
| `to_dataframe()` | Lists the datasets as a DataFrame, same meaning as Arize's, built from `list()` |
| `from_dataframe(...)` (static) | DataFrame to `[{inputs, expectations, tags}]` |
| `list(**kwargs)` | `search_datasets` (`filter_string`, `max_results`, ...) |
| `snapshot(name, label)` / `list_snapshots(name)` / `load_snapshot(name, label)` | Versioning, below |

There are no standalone `set_tag`/`delete_tag` methods. Dataset tags are controlled only through `create`, `extend`, `update` and `delete`; `snapshot()` writes its own snapshot tags internally.

## Comparison with Arize `DatasetRegistry`

| | Arize/Phoenix | MLflow |
|---|---|---|
| Shared | `create`, `extend`, `get`, `list`, `has`, `to_dataframe()` listing; `df_records`, `input_keys`, `output_keys`, `description`, `metadata_keys` | same |
| Extend semantics | Append; new native version | Upsert; no version |
| Versions | Native and immutable (`get(name, version_id=)`, `get_dataset_versions`) | Emulated with snapshots on open-source MLflow; read via `load_snapshot`, which returns a DataFrame |
| Dataset tags | None | `dataset_tags` |
| Update / delete | None (the Phoenix client has no delete) | `update`; `delete` of a dataset, records, or tags |
| Backend-specific options | `split_key`, `example_id_key`, ... via `**kwargs` | `experiment_id`, `dataset_tags`; `extend` rejects unknown options |
| Built from | Phoenix `Client` | `Connector` |

Remaining gaps, which come from the backends and are not papered over: no `get(name, version_id=)` on MLflow, different constructor inputs, and `list()` returns summaries on Arize but full objects on MLflow.

## Versioning (OSS-compatible)

- `snapshot(name, label)` records `digest`, record count, and `created_at` as dataset tags (`snapshot.<label>.digest`, `.count`, `.created_at`), and logs the full `to_df()` as a JSON table artifact (`mlflow.log_table`, no pyarrow dependency) in a run tagged `velari.dataset=<name>`, `velari.snapshot=<label>`. `load_snapshot` reads it back.
- Snapshots are explicit only; there is no `auto_snapshot` option. Reusing a label moves it to the latest snapshot.
- `load_snapshot` reads through `MlflowClient().load_table(experiment_id, ...)`, because the top-level `mlflow.load_table` searches the active experiment rather than the run's.
- Not implemented: delegating to native `list_versions()` / `get_dataset(version=)` on Databricks (untestable here; add when a Databricks target exists).
- Names are configurable through `DatasetOptions`, passed as `DatasetRegistry(connector, options=...)`: `tag_namespace` (default `velari`, giving `velari.description`, `velari.dataset`, `velari.snapshot`), `snapshot_prefix` (default `snapshot.`) and `snapshot_file` (default `snapshot.json`). Defaults are unchanged if you pass nothing.

## Metadata

Two levels, named so they can't be confused:

- **`dataset_tags`**: a dict of tags on the dataset as a whole (`{"owner": "support-team"}`). Controlled via `create`/`extend`/`update`/`delete`, searchable with `list(filter_string="tags.owner = 'support-team'")`. `description` is stored as the `velari.description` dataset tag.
- **`metadata_keys`**: a list of DataFrame columns whose values become per-record metadata (stored as each record's `tags`), so each row can differ. Shared name with Arize. Accepted by `create`, `extend` and `from_dataframe`; not searchable at the dataset level.

## Files

| Path | Change |
|---|---|
| `packages/velari-ai/velari_ai/integrations/mlflow/registry.py` | Add `DatasetRegistry` |
| `tests/ai/integrations/mlflow/test_registry.py` | Add dataset tests in a `TestDatasetRegistry` class (the file then covers distinct classes, per `test_guides.md`; whether to regroup the existing prompt tests is a separate call): `from_dataframe` mapping, tag handling in create/extend/update/delete, create with/without records, extend, get, snapshot round-trip and missing label (these use a real sqlite-backed tracking store under `tmp_path`). Follows `test_registry.py` patterns (`importorskip`, recorder factory, `_FakeConnector`, parametrize, no docstrings) |
| `examples/ai/integrations/mlflow/registry_cli.py` | Add `dataset` Typer group (`create/get/list/extend/update/delete/snapshot/list-snapshots/load-snapshot`; `--tag` on create/extend/update, `--remove-tag` on update, no separate tag commands; whole-dataset `delete` asks for confirmation unless `--yes`), reusing the `DatasetService` class and `Filesystem.parse` to read `--file` |
| `examples/ai/integrations/mlflow/README.md` | Document the `dataset` commands |

Conventions: `dev_guides.md`, `doc_guides.md`, `import_guides.md` (relative imports, `Registry` base, full typing, f-string logging, Google docstrings with realistic `Examples:`).

## Out of scope

Run-lineage helper (possible later thin layer), changes to the Arize registry, a shared registry protocol.

## Verification

1. `uv run pytest tests/ai/integrations/mlflow -q`, then `make test`, `make typecheck`, `make lint`.
2. Live against a local server (`scripts/ai/start_mlflow.sh`): `dataset create` → `extend` → `update` → `snapshot` → `get` → `list`; confirm docstring `Examples:` match.
3. Remove test datasets, runs, sqlite files, and processes afterwards.
