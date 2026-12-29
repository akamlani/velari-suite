# velari-ai-evals

Metrics, scorers and graders for the Velari suite (`velari_evals`). Depends only on `velari-core`.

> **Status: scaffold.** The package installs and imports (`velari_evals.__version__`). Modules move in from `velari-ai` and `velari-harness` step by step; see the [migration plan](../../docs/packages/velari-ai-evals/plan/migration.md).

## Layout (planned)

| Path | Holds |
|---|---|
| `metrics/` | Distances, distributions, heuristics, clustering scores |
| `schemas/` | `Score`, `ScoreSummary`, grade models |
| `evaluators/graders/` | LLM and rubric graders |

Inventory of current scorers and graders: [grader.md](../../docs/packages/velari-ai-evals/grader.md).
