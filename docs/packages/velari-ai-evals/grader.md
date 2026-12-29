# Scorer, Grader and Verdict Reference (grader.md)

Where the repository defines or uses a scorer, a grader or a verdict, and what each one holds. All paths are relative to the repository root. "Scorer", "grader" and "verifier" name the same role (the code that judges an output); `reward-functions.md` in the harness docs records HUD's "grader", Harbor's "verifier" and our "scorer" as equivalents. Code uses **scorer** in the harness and **grade** in the retrieval models.

## Summary

| Name | Kind | Status | Location |
|---|---|---|---|
| `Score` | Pydantic model (a scorer's verdict) | Implemented | `packages/velari-ai-evals/velari_evals/schemas/score.py` |
| `ScoreSummary` | Pydantic model (per-scorer mean, stderr, counts) | Implemented | `packages/velari-ai-evals/velari_evals/schemas/score.py` |
| `TrialRecord.scores` | field: `Dict[str, Score]` | Implemented | `packages/velari-harness/velari_harness/core/schemas/response/record.py` |
| `Result.summary` | field: scorer name to `ScoreSummary` | Implemented | `packages/velari-harness/velari_harness/core/schemas/response/result.py` |
| Scorer (callable) | `fn(output, reference) -> float \| bool \| Score` | Implemented | `packages/velari-harness/velari_harness/core/execution/harness.py` |
| `ContextRelevanceGrade`, `AnswerCorrectnessGrade` | Pydantic models (LLM grades) | Implemented | `packages/velari-ai-evals/velari_evals/schemas/grades.py` |
| `grade_context` | prompt task that produces `ContextRelevanceGrade` | Implemented | `config/prompts/templates/analysis.yaml` |
| `scorer_cluster` | function returning a `ScorerClusterResult` (grouped metrics) | Implemented | `packages/velari-ai-evals/velari_evals/integrations/sklearn/metrics/scoring.py` |
| `EvaluationHarness` | Phoenix LLM-judge wrapper | Implemented, untracked file | `packages/velari-ai/velari_ai/integrations/arize/evaluation.py` |
| `RubricReviewGrade`, `RubricCriterion` | Pydantic models (a whole-draft review: per-item pass/fail plus an overall `Verdict`), with `to_score()` | Implemented | `packages/velari-ai-evals/velari_evals/schemas/grades.py` |
| `01-scores.csv` | judge score table (`experiment_id, variant_id, example_id, score, judge_model, seed`) | Example data, untracked | `examples/ai/evals/data/01-scores.csv` |
| `World.state()`, `EpisodeResult.final_state` | snapshots a scorer reads | Implemented, untracked | `packages/velari-harness/velari_harness/simulation/core/` |
| Heuristic checks | plain functions returning bool, int or Counter | Implemented | `packages/velari-ai-evals/velari_evals/metrics/heuristics.py` |
| `Verdict` (`SUFFICIENT`, `NEEDS_REVISION`) | StrEnum, a `Score.label` value | Defined, no caller yet | `packages/velari-ai-evals/velari_evals/schemas/grades.py` |
| `verdict` graph state field | the planned state field that holds a `Verdict` | Planned (specs only) | `templates/specs/plans/reflection.md`, `actor_critic.md` |

## Harness

### `Score`
`packages/velari-ai-evals/velari_evals/schemas/score.py`, class `Score(BaseModel)`. One scorer's verdict on one output.

| Field | Type | Meaning |
|---|---|---|
| `value` | `Optional[float]` | How good the output is. `None` when the scorer could not judge; this is not a zero. |
| `passed` | `Optional[bool]` | Whether it met the scorer's threshold, if it has one. |
| `label` | `Optional[str]` | Short name for the verdict, such as `match`. |
| `explanation` | `Optional[str]` | Why it got this verdict, such as an LLM judge's reasoning. |
| `failure` | `Optional[Failure]` | Why the scorer could not judge, set when it raised. |
| `judge` | `Optional[JudgeInfo]` | Which LLM judge scored it: `model`, plus optional `provider`, `prompt` (prompt or rubric version), `parameters` and `seed`. `None` for heuristic scorers. Set by each grade's `to_score(judge=...)`. |
| `metadata` | `Dict[str, Any]` | Anything else, such as the scorer's version or per-part metrics. |

### Scorer callable
`harness.py`, `Harness.__init__` and `Harness.for_task`. A scorer is `fn(output, reference)` returning a number, a bool or a `Score`, passed as `scorers=[...]`.

- Keyed by `__name__`; two scorers with the same name raise `ValueError`.
- Every example needs a `reference` when scorers are given, or `ValueError`.
- `Harness._scores` wraps a plain return in `Score(value=float(returned), passed=returned if bool)`.
- A scorer that raises becomes `Score(failure=Failure.of(exc))` with no value, never a zero.
- A failed trial is not scored.

### Where scores are stored and summarised
- `TrialRecord.scores: Dict[str, Score]` (`record.py`): one `Score` per scorer name; empty when the trial failed.
- `ScoreSummary(mean, stderr, n, invalid)` (`velari_evals/schemas/score.py`): `mean` and `stderr` are `None` when there are no values or fewer than two; `n` counts scores with a value; `invalid` counts scorers that could not judge.
- `Result.summary` (`result.py`): each scorer's `ScoreSummary`, sorted by scorer name.

### Related attributes
- `Example.reference` (`packages/velari-harness/velari_harness/core/schemas/dataset.py`): the expected value a scorer compares with; the candidate never sees it.
- `EpisodeResult.final_state` (`packages/velari-harness/velari_harness/simulation/core/episode.py`, untracked) and `World.state()` (`.../simulation/core/world.py`, untracked): snapshots a scorer reads in simulation runs.
- `Failure` and `ReasonCode` (`velari_evals/schemas/score.py`): the error and reason code carried by `Score.failure`.

### Tests
`tests/harness/core/execution/test_harness.py` (`test_for_task_with_scorers_scores_each_successful_trial`) and `tests/harness/core/schemas/response/test_result.py` (`test_result_summary_has_mean_and_counts_per_scorer_and_is_in_the_json`).

## Retrieval grading (LLM graders)

### `ContextRelevanceGrade`
`packages/velari-ai-evals/velari_evals/schemas/grades.py`. Whether one retrieved candidate helps answer the query.

| Field | Type | Meaning |
|---|---|---|
| `reasoning` | `str` | Why the context is or is not relevant. |
| `relevant` | `bool` | True if the context would help answer the query. |

Produced by the `grade_context` task in `config/prompts/templates/analysis.yaml`. The `LLMStructuredTaskNode` docstring in `packages/velari-ai/velari_ai/integrations/langchain/langgraph/nodes/types.py` shows the wiring (`response_schema=ContextRelevanceGrade`, `output_field="grade"`).

### `AnswerCorrectnessGrade`
`packages/velari-ai-evals/velari_evals/schemas/grades.py`. No caller in the repo.

| Field | Type | Meaning |
|---|---|---|
| `reasoning` | `str` | Why the answer is or is not correct. |
| `correct` | `bool` | True if the answer is correct; False if it is wrong or unsupported. |

A document-relevance grade (`DocumentRelevanceGrade`) was merged into `ContextRelevanceGrade`: both ask whether a retrieved text helps answer the query.

### `Verdict`
`packages/velari-ai-evals/velari_evals/schemas/grades.py`, a `StrEnum` with `SUFFICIENT` and `NEEDS_REVISION` (string values `sufficient` and `needs_revision`), meant for `Score.label`. `RubricReviewGrade.verdict` uses it, so the old notebook literal `"needs revision"` (with a space) is gone.

### `PolicyCompliance`
`packages/velari-ai-evals/velari_evals/schemas/grades.py`, a `StrEnum` with `COMPLIANT` and `NONCOMPLIANT` (string values `compliant` and `noncompliant`), meant for `Score.label` when a judge checks a result against a policy. No caller yet.

### Routing on a grade
`packages/velari-ai/velari_ai/integrations/langchain/langgraph/nodes/routes.py`: the `Router` docstring has a `GradeContextNode` example that returns a `verdict` of `"RELEVANT"` or `"IRRELEVANT"` into a routing field. It is an example, not a type.

## Notebook prototypes and example data (untracked)

- **Rubric review (G10, done):** the notebook's `Criteria` and `Grader` prototypes were removed from `deep_agent.ipynb` and rebuilt in `schemas/grades.py` as `RubricCriterion(name, reasoning, passed)` and `RubricReviewGrade(reasoning, criteria, verdict: Verdict)`. The rubric they were written for was Completeness, Clarity, Depth and Vague Words. `to_score()` sets `value` to the fraction of items passed, `passed` to `verdict == sufficient`, and `label` to the verdict, and records each item's result under `metadata["criteria"]`. With no criteria, `value` is 0.0 and the explanation says so.
- **`examples/ai/evals/`**: `data/01-scores.csv` (2,541 rows: `experiment_id`, `variant_id`, `example_id`, `score`, `judge_model`, `seed`), `01-variants.csv` (`variant_id, description, is_baseline, true_mean, true_sd`), `01-dataset.xlsx`, and `evals.ipynb`, which loads the scores. `judge_model` is the only judge identity recorded, and `score` is on a 0-100 scale, unlike `Score.value`.

## Other scorers and judges

- **`scorer_cluster(y, yhat)`** (`packages/velari-ai-evals/velari_evals/integrations/sklearn/metrics/scoring.py`): agreement between known categories and clusters. Returns a dict of dicts keyed by group (`pairwise`, `information`, `entropy`, `matching`, `outliers`) then metric (`adjusted_rand`, `v_measure`, `purity`, `noise_fraction`, and others).
- **`flat_scores(scores)`** (`packages/velari-ai-evals/velari_evals/metrics/utils.py`): flattens any dataclass, pydantic model or nested mapping to `(group, ..., metric)` keys for a DataFrame.
- **`EvaluationHarness`** (`packages/velari-ai/velari_ai/integrations/arize/evaluation.py`): `classification_eval` builds a Phoenix `ClassificationEvaluator` with `choices={"correct": 1.0, "incorrect": 0.0}`; `evaluate` returns `{"score", "label", "explanation"}`, which mirrors `Score`. Also in this file: `correctness` (returns `{"name", "score"}`) and `tool_call_accuracy` (a code evaluator returning a bool or `None`).
- **Heuristics** (`packages/velari-ai-evals/velari_evals/metrics/heuristics.py`): `contains_keywords`, `not_contains_keywords`, `count_keywords`, `text_distribution`, `contains_link`, `exact_match`, `wordiness`, `in_bounds`. Plain functions; the bool-returning ones fit the harness scorer contract once the argument order is `(output, reference)`.
- **`grade_N` columns** (`packages/velari-ai/velari_ai/integrations/sklearn/partition.py`, line 93): counts per ranking grade in a partition; not a judge.

## Planned

- **Verdict enum and state** (`templates/specs/plans/reflection.md`, `actor_critic.md`): a two-member `StrEnum` `SUFFICIENT` / `NEEDS_REVISION` in graph state alongside `critique`, `iterations` and `exhausted`. The structured output uses `sufficient: bool` and the node converts it to the enum. No Python implementation was found.
- **`ExampleView`** (harness glossary, plan docs): planned wrapper so a candidate never sees `target` or `grader_files`.

## Documentation

- `docs/packages/velari-harness/glossary.md` (Score, Scorer, Example, ExampleView rows)
- `docs/packages/velari-harness/reward-functions.md` (grader, verifier and scorer terminology, validation checks, `Score.value=None` for ungradeable runs)
- `docs/packages/velari-harness/architecture/architecture.md` (record schema overview)
- `docs/packages/velari-harness/plan/stage-2-base-framework.md` (`grader_files`, hidden references)
- `docs/integrations/stf/hdbscan-clustering.md` ("hard verdict" in cluster assignment; prose only)
