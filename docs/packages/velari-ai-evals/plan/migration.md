# Migration to `velari-ai-evals`

Moves every metric, statistic, profiler, scorer, grader and evaluator into a new `velari-ai-evals` package (import name `velari_evals`). Inventory: [grader.md](../grader.md). Type consolidation that follows the move: [consolidation.md](consolidation.md).

## Decisions

| Topic | Decision |
|---|---|
| Scope | Everything related to scoring moves, including `Score` and `ScoreSummary`, plus `velari_core/core/statistics/` and `velari_core/core/perf/` |
| Old import paths | No shims; every importer (packages, tests, examples, notebooks, docstrings, docs) is updated to the new path in the same step |
| Branch | Stay on the current branch, renamed to `deepagents-and-velari-evals` (step 0) |
| Names | Distribution `velari-ai-evals`, import package `velari_evals` |
| Layout | `metrics/`, `schemas/`, `evaluators/graders/` |
| `Failure` and `ReasonCode` | Move to `velari-ai-evals` (step 9), so `Score` stays self-contained |
| Optional extra | `observability` (Phoenix, OpenTelemetry). `statsmodels` is a main dependency |
| Duplicates | Merged into one implementation per concept, without changing any public signature, type annotation, docstring format or return value (see [Duplication](#duplication)) |

## Target layout

```
packages/velari-ai-evals/
  pyproject.toml              # depends on velari-core; extra `observability` (arize-phoenix*, opentelemetry-api)
  README.md
  velari_evals/
    __init__.py               # bootstrap only: __version__, logger
    metrics/
      statistics.py           # from velari_core/core/statistics/stats.py
      profiler.py             # profile_time, from velari_core/core/perf/profiler.py (profile_system and profile_memory stay in velari-core)
      utils.py                # flat_scores (new)
      scoring.py              # from velari_ai/ai/evals/scoring.py
      distribution.py         # from velari_ai/ai/evals/distribution.py
      heuristics.py           # from velari_ai/ai/evals/heuristics.py
    integrations/
      sklearn/
        metrics/
          scoring.py          # cosine_similarity_matrix, scorer_cluster (from velari_ai/integrations/sklearn/scoring.py)
    schemas/
      score.py                # Score, ScoreSummary, Failure, ReasonCode (from velari-harness)
      cluster.py              # ScorerClusterResult (new)
      grades.py               # ContextRelevanceGrade, AnswerCorrectnessGrade, Verdict
      types.py                # EvalTraceInfo, EvalTraceMetrics (from velari_ai/ai/evals/types.py)
    evaluators/
      graders/
        phoenix.py            # from velari_ai/integrations/arize/evaluation.py
tests/evals/                  # mirrors velari_evals/
```

Dependency direction after the move: `velari-ai-evals -> velari-core`; `velari-ai -> velari-ai-evals`; `velari-harness -> velari-ai-evals`. `velari-ai-evals` never imports `velari-ai` or `velari-harness`, and `velari-core` never imports `velari-ai-evals`.

## Steps

Each step is one small change, verified before the next starts. Verification for every step: `uv sync --all-extras --active`, the moved tests, the full `make test`, `make typecheck` on the touched files, and a repo-wide grep (`.py`, `.ipynb`, `.md`) that finds no old path. A move copies the file as-is: signatures, type annotations, alignment, docstrings and comments are unchanged; only import lines change.

| # | Step | Files touched | Done when |
|---|---|---|---|
| 0 | Rename the branch `deepagents-langchain` to `deepagents-and-velari-evals` | git only | Done |
| 1 | Create the empty package and register it in the workspace and pyright/ty paths | `packages/velari-ai-evals/*`, root `pyproject.toml`, `uv.lock` | Done: `import velari_evals` prints `0.1.0` |
| 2 | Docs for the new package: AGENTS.md package list, Key Files row and import-name exception; README directory tree | `AGENTS.md`, `README.md` | Done |
| 3 | Move `core/statistics/stats.py` to `metrics/statistics.py`; declare `scipy`; move its test to `tests/evals/metrics/test_statistics.py`; update `velari-harness` `result.py`, `evals.ipynb` and the harness docs; `velari-harness` depends on `velari-ai-evals` | statistics module, test, harness result, notebook, docs, 2 `pyproject.toml` | Done: tests pass. Also typed `iqr`, `mad`, `ci_low`, `ci_high`, `spread` and `percentile` to return `float`; `ci_low`/`ci_high` take `confidence`; `calc_cosine_similarity*` moved to `metrics/scoring.py` |
| 4 | Move `profile_time` from `core/perf/profiler.py` to `metrics/profiler.py`; declare `psutil` in `velari-core`; move its test; update the anthropic, openai and stf clients; `velari-ai` depends on `velari-ai-evals` | profiler, test, 3 clients | Done for `profile_time`. `profile_system` and `profile_memory` stay in `velari-core/core/perf/profiler.py`, because `velari-core`'s FastAPI `/system` route calls them and core must not import evals. Moving them is still an open decision |
| 5 | Move `ai/evals/scoring.py` and `distribution.py` to `metrics/`; declare `editdistance`; move their tests to `tests/evals/metrics/` | 2 modules, 2 tests | Tests pass at the new path |
| 6 | Move `ai/evals/heuristics.py` to `metrics/heuristics.py` (carries its uncommitted changes); update `harness_cli.py`, `skills_cli.py` | 1 module, 2 examples | Both CLIs import; tests pass |
| 7 | Move `ai/evals/types.py` to `schemas/types.py`; delete the empty `velari_ai/ai/evals/` and `tests/ai/evals/` | 1 module | No `ai.evals` path remains |
| 8 | Move `integrations/sklearn/scoring.py` to `integrations/sklearn/metrics/scoring.py`; declare `scikit-learn`; move its test; rename `metric_cosine_sim` to `cosine_similarity_matrix` and `scorer_clustering` to `scorer_cluster`; add `ScorerClusterResult` in `schemas/cluster.py`; add `flat_scores` in `metrics/utils.py`; update `encoding.ipynb` and the HDBSCAN doc | module, schema, test, notebook, doc | Done: tests pass; notebook imports resolve |
| 9 | Move `Score`, `Failure` and `ReasonCode` to `schemas/score.py`; `Failure.of` reads `reason_code` from the exception instead of importing `TrialError`; update harness `record.py`, `harness.py`, `runner.py`, `errors.py`, tests, 2 example CLIs | harness schemas and execution, tests, examples | Done: harness tests and `harness_cli.py` pass |
| 10 | Move `ScoreSummary` to `schemas/score.py`; update `result.py` and its tests | harness result, tests | Done: `test_result.py` passes |
| 11 | Move the grade models to `schemas/grades.py`, one at a time: `DocumentRelevanceGrade` (was `DocumentGrade`), `AnswerCorrectnessGrade` (was `AnswerGrade`), `ContextRelevanceGrade` (was `ResponseRelevanceGrade`, with `reasoning` flattened to `str`, `is_relevant` renamed `relevant`); `ResponseReasoning` stays in `velari-ai`; update the `LLMStructuredTaskNode` docstring | 3 grade models, 1 docstring | Done: each imports from the new path; none has a runtime caller |
| 12 | Move `integrations/arize/evaluation.py` (untracked) to `evaluators/graders/phoenix.py`; move the `evals` extra from `velari-ai` to `velari-ai-evals` as `observability` | 1 module, 2 `pyproject.toml` | Skipped for now: `evaluation.py` and the `evals` extra stay in `velari-ai`. When done, the module imports with the extra installed |
| 13 | Update docs: `grader.md` paths, harness glossary, `architecture.md`, `reward-functions.md`, the README tree entries for `velari-core` and `velari-ai` | docs | Done, except the `EvaluationHarness` path (Phoenix skipped) and the historical increment text in the harness [core plan](../../velari-harness/features/core/plan.md) |
| 14 | Final sweep: grep for every old module path and symbol across `packages`, `tests`, `examples`, `projects`, `docs`, `config`; full test suite and typecheck | none expected | Zero hits; suite green except known pre-existing failures |

After step 14, the duplication steps (D1–D5) run, then [consolidation.md](consolidation.md), then the grader improvements.

## Duplication

Found while reviewing `velari-core`, `velari-ai` and the untracked files. Each fix is its own small step after the move, so the move steps only change import paths. The rules for every fix:

- **Pin behaviour first.** Before merging, add characterization tests that record the current outputs of every implementation involved, including edge cases (zero vectors, 1D vs 2D inputs, shapes, `float` vs `ndarray` returns). The merge is done only when those tests pass unchanged.
- **Keep every public signature.** A merged function keeps its name, parameter names, type annotations (`Union[List[float], np.ndarray]`, `Optional[Any]` and so on), return type and Google-style docstring. Callers do not change unless the function is removed.
- **One implementation, thin wrappers.** The survivor holds the logic; other public names that must stay become one-line calls to it, with their original annotations and docstrings.
- **Remove only what nothing uses.** A duplicate is deleted only when a repo-wide grep (`.py`, `.ipynb`, `.md`) shows no caller; otherwise it stays as a wrapper.
- **Real differences are decisions, not fixes.** Where two implementations return different values for the same input, the step stops and asks which behaviour wins.

| # | Duplicate | Where (after the move) | Differences to preserve or decide |
|---|---|---|---|
| D1 | Cosine similarity, four implementations: `calc_cosine_similarity` and `calc_cosine_similarity_matrix`, `cosine_similarity` (scipy `cdist`), `cosine_similarity_matrix` (sklearn) | `metrics/scoring.py`, `integrations/sklearn/metrics/scoring.py` | Decided: keep all four, since their contracts differ (zero vector gives `0.0` or `nan`; dot product against true cosine; scalar against always a matrix with ND flattening), and a shared kernel would change `provider.py`'s zero-vector result. The lambdas became typed `def`s, and the unused `_from_matrix` was removed. Done |
| D2 | Cosine distance: `cosine_distance` (scipy) and `1 - cosine_similarity_matrix` callers | `metrics/scoring.py` | Resolved: no `1 - cosine_similarity_matrix` callers exist, and `cosine_similarity` is already `1.0 - cosine_distance(a, b)`. Done |
| D3 | Exact match: `exact_match(output, expected)` in heuristics and `correctness(output, expected, **_)` in the Phoenix grader | `metrics/heuristics.py`, `integrations/arize/evaluation.py` | Parked until the Phoenix move (step 12). They differ: `exact_match` strips whitespace and returns `bool`; `correctness` does not strip and returns a `{"name", "score"}` dict. Delegating changes scores on stray whitespace; decide then, or keep both |
| D4 | Confidence interval: `calc_confidence_interval`, `ci_low` and `ci_high`, all using the normal (z) critical value | `metrics/statistics.py` | Kept deliberately: each is one line, and `ci_low`/`ci_high` must skip NaN and not raise, which `calc_confidence_interval` does not. An earlier note said the t-distribution; it is z in all three. The existing test checks they agree |
| D5 | Score summary: `ScoreSummary` (mean, stderr, counts) and `calc_column_stats` (mean, sem, counts and more) | `schemas/score.py`, `metrics/statistics.py` | Resolved: `Result.summary` builds `ScoreSummary` from `calc_column_stats`, and no second computation of mean or stderr exists. Done |

Not duplicates: `cross_entropy`/`perplexity` (from log-probabilities) and `cross_entropy_dist`/`perplexity_dist` (from distributions) take different inputs; `distribution.py` already points to the other in its docstrings.

## Grader improvements

Fixes and gaps found while building the inventory. Each is its own small step, after the duplication fixes and the consolidation, so a moved file changes only its import paths in the migration.

| # | Improvement | Where (after the move) | Why |
|---|---|---|---|
| G1 | Done: `AnswerCorrectnessGrade.correct` is a `bool`, and `DocumentRelevanceGrade` was merged into `ContextRelevanceGrade`. Originally: make the `str` verdicts `bool` (or `Literal["yes", "no"]`), resolving their `TBD` comments | `schemas/grades.py` | A free-form `str` verdict can't be checked or aggregated |
| G2 | Use one reasoning field across the grade models: `ContextRelevanceGrade` uses a `ResponseReasoning` object, the others use `str` | `schemas/grades.py` | One shape maps cleanly to `Score.explanation` |
| G3 | Fix `EvaluationHarness.evaluate`: it is annotated `-> ExperimentEvaluation` but returns a dict; return a `Score` instead | `evaluators/graders/phoenix.py` | The wrong return type and the dict keep it out of `Harness(scorers=...)` |
| G4 | Remove the hard-coded judge model (`gpt-4o-mini`, `openai`) and the empty `__init__`; take the model and `choices` from config or arguments | `evaluators/graders/phoenix.py` | Today the judge can't be changed without editing code |
| G5 | `evaluate` reads only `results[0]`; handle zero results or several results | `evaluators/graders/phoenix.py` | An empty result raises `IndexError`; extra results are dropped silently |
| G6 | Record the judge's identity (model, prompt or rubric version) on each score | `schemas/score.py`, `schemas/grades.py` | Done: typed `JudgeInfo(model, provider, prompt, parameters, seed)` on `Score.judge`, passed through `to_score(judge=...)` on every grade. It repeats part of velari-ai's `ModelConfig` because evals cannot import velari-ai; a caller converts at the boundary. `01-scores.csv` tracks the same fact as `judge_model` |
| G7 | When a judge call fails or is rate-limited, return `Score(value=None, failure=...)`, never 0 | every LLM grader | Matches the "invalid is not zero" rule in `reward-functions.md` |
| G8 | Give the heuristics the scorer signature `fn(output, reference)`: `wordiness(expected, output)` has the order reversed, and the keyword checks and `in_bounds` take extra arguments; add type hints and docstrings | `metrics/heuristics.py` | They can then be passed to the harness directly, or through a small `functools.partial` |
| G9 | Add types and docstrings to `correctness` and `tool_call_accuracy` | `evaluators/graders/phoenix.py` | Repo conventions (the duplicate with `exact_match` is D3) |
| G10 | Promote the rubric grader from `deep_agent.ipynb` (`Criteria` with pass/fail per item, `Grader` with `verdict` and `explanation`) into the `Verdict` enum and a `Score` | `schemas/grades.py` | Done: `RubricCriterion` and `RubricReviewGrade` with `to_score()` (value is the fraction passed, no criteria gives 0.0 and says so), placed in `grades.py` and not `evaluators/graders/rubric.py`, since this package does not call the model; the notebook prototypes were removed; `test_grades.py` passes |
| G11 | Validate each grader against known-good, known-bad and do-nothing examples (expected scores near 1, near 0, near 0) | `tests/evals/evaluators/` | The reward validation checks in `reward-functions.md`; they catch false positives and false negatives |
| G12 | Document the score scale: `Score.value` is 0–1; graders on 0–100 (such as `01-scores.csv`) convert at the boundary | `schemas/score.py` docstring, `grader.md` | Prevents mixing scales in `ScoreSummary` |

## Open questions

- **`profile_system` and the core FastAPI health route.** `velari_core/integrations/fastapi/routers/route.py` imports `profile_system`. If the whole profiler moves, `velari-core` would import `velari-ai-evals`, which depends on `velari-core`: a cycle. Options: (a) keep `profile_system` (host CPU, memory and disk info, not a measurement of outputs) in `velari-core`, and move `profile_time` and `profile_memory`; (b) move all three, and move the health route's system section out of `velari-core`. (a) is the default; decide before step 4.
- **Where `profiler.py` lives in the new package.** `metrics/profiler.py` is proposed; `metrics/perf/profiler.py` would mirror the old path if you expect more performance modules.
- **Review `compliance.py` later (flagged).** `packages/velari-ai/velari_ai/infra/gateway/llm/middleware/compliance.py` has a large uncommitted rewrite from before this migration (about 490 changed lines), outside its scope. Two things to check: `PolicyMiddleware` has no `labels` attribute, which `examples/ai/gateway/api/gateway_cli.py` used (now `policy.constraints["label"]`); and its policy vocabulary (`PolicyRule`, `Enforcement`) sits next to the new `PolicyCompliance` label enum in `velari_evals/schemas/grades.py`, so the two should be compared for overlap.

## Not moving

Harness `TrialRecord`/`Outcome`/`Result`, Arize `connection`/`trace`/`registry`, the `mlflow` integration, `sklearn/partition.py`, the `Router`, and the rest of `velari-core` (I/O, config, experiment, transforms, services, utils, FastAPI and pydantic integrations). The notebook `Grader`/`Criteria` prototypes were removed and rebuilt as `RubricReviewGrade`/`RubricCriterion` in `schemas/grades.py` (G10).
