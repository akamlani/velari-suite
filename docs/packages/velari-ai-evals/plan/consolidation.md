# Consolidating Scorer, Grader and Verdict Types

Plan based on [grader.md](../grader.md). The repository has one harness verdict type (`Score`) and several grade types that overlap it. This plan proposes folding them into one shape. Nothing here is built; each step needs approval first.

## Problem

| Concept | Today | Overlap with `Score` |
|---|---|---|
| Harness verdict | `Score(value, passed, label, explanation, failure, metadata)` | the reference shape |
| Retrieval grades | `ContextRelevanceGrade(reasoning, relevant)` and `AnswerCorrectnessGrade(reasoning, correct)`, both `bool` (done); `DocumentRelevanceGrade` was merged into `ContextRelevanceGrade` | `reasoning` is `explanation`; the bool or yes/no is `passed` |
| Rubric verdict | `RubricReviewGrade(reasoning, criteria, verdict)`, `RubricCriterion(name, reasoning, passed)` in `schemas/grades.py` (promoted from the notebook prototype) | `verdict` is `label`; `verdict == sufficient` is `passed`; the fraction of items passed is `value` |
| Phoenix judge | `EvaluationHarness.evaluate` returns `{score, label, explanation}` | the same three fields as `Score` |
| Judge scores in data | `01-scores.csv` (`score` 0-100, `judge_model`) | different scale; judge identity is `metadata` |
| Planned verdict | `SUFFICIENT` / `NEEDS_REVISION` StrEnum in `reflection.md`, `actor_critic.md` | a `label` with two values |

Inconsistencies: the same "reasoning" field has three names (`reasoning`, `explanation`, and `reasoning` as a `ResponseReasoning` object); the pass signal is a bool, a `"yes"/"no"` string, or a `Literal`; two files (`responses.py`, `evaluation.py`) are untracked; `DocumentRelevanceGrade` and `AnswerCorrectnessGrade` carry a `TBD` for `Literal`.

## Proposal

1. **Keep `Score` as the single result shape.** Do not add a second verdict type.
2. **Add one `Verdict` StrEnum** (done, in `schemas/grades.py`, values `sufficient` and `needs_revision`) with the two planned members `SUFFICIENT` and `NEEDS_REVISION`, used as a `Score.label` value, so the graph specs and `RubricReviewGrade` agree.
3. **Treat LLM grade models as structured-output schemas that convert to `Score`.** Keep `ContextRelevanceGrade` and its siblings (they are what the model returns), and add a `to_score()` conversion: `reasoning` to `explanation`, the bool to `passed`, a label to `label`. Do not merge them into `Score`, which also carries `failure` and `metadata` that a model must not fill in.
4. **Normalise the sibling grades.** Done: `DocumentRelevanceGrade` merged into `ContextRelevanceGrade`, and `AnswerCorrectnessGrade.correct` is a `bool`. Still open: make their `reasoning` match `ContextRelevanceGrade`'s, resolving the `TBD`.
5. **Adapt the Phoenix judge.** Have `EvaluationHarness.evaluate` return a `Score` (`value`, `label`, `explanation`) instead of a dict, so it plugs into `Harness.for_task(scorers=...)`.
6. **Promote the notebook `Grader`/`Criteria`.** Done (G10): rebuilt as `RubricReviewGrade` and `RubricCriterion` in `schemas/grades.py`, with `to_score()`.
7. **Document the score scale.** Decide whether `Score.value` is 0-1 and record the 0-100 `01-scores.csv` convention as a conversion, not a second scale.

## Where things would live

Open question. The harness owns `Score`; `velari-ai` owns the grade models, and `velari-harness` depends on `velari-core` and `velari-ai`. A shared `Verdict` enum and `to_score()` helpers fit in `velari-ai` (so the harness can import them), but `Score` itself is in `velari-harness`. Options: (a) put `to_score()` in the harness as an adapter; (b) move `Score` down to `velari-core`. Option (a) is smaller and is the default unless you prefer (b).

## Order of work

| Step | Change | Check |
|---|---|---|
| 1 | Commit or decide on the two untracked files (`responses.py`, `evaluation.py`) | grader.md paths stay valid |
| 2 | Add `Verdict` enum | one test: members and string values |
| 3 | Normalise `DocumentRelevanceGrade` / `AnswerCorrectnessGrade` types | existing tests and a live grade call |
| 4 | Add `to_score()` for the three grade models | test each maps to the expected `Score` |
| 5 | Make `EvaluationHarness.evaluate` return `Score` | run it with a scorer in `Harness.for_task` |
| 6 | Update grader.md, the glossary and `reward-functions.md` | grep for old names |

## Risks

- Changing `DocumentRelevanceGrade.relevant` from `str` to `bool` breaks any prompt or caller that expects `"yes"`/`"no"`; grep notebooks and prompts first.
- `Score.value` is `None` for "could not judge"; a grade model has no such state, so `to_score()` must not turn a missing value into 0.
- `01-scores.csv` rows are on a 0-100 scale; do not feed them to the harness summary without conversion.

## Out of scope

Reward functions (`reward-functions.md`), simulation scoring, and clustering metrics (`scorer_clustering`) stay as they are; they are metrics, not verdicts.
