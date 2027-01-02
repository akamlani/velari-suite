# velari-harness

Harnesses for the Velari suite (`velari_harness`). A harness measures a candidate (an agent, a model or a function) on a task: it runs each example, scores the outputs and returns a result that can be compared and repeated. Depends on `velari-core`, `velari-data` and `velari-ai-evals`; `velari-ai` is declared but not yet imported.

## Status

| Part | State |
|---|---|
| `core/`: `Task`, `Dataset`, `Candidate`, `Runner`, `Harness`, `Result`, skills | Built |
| `simulation/core/`: `World`, `run_episode` | Built; not yet run by the harness |
| Evaluation, data science, applied harnesses and observability | Planned |

See the [documentation](../../docs/packages/velari-harness/README.md) and the [roadmap](../../docs/packages/velari-harness/roadmap.md).

## Usage

```python
from velari_evals.metrics.heuristics import exact_match
from velari_harness.core.execution.harness import Harness
from velari_harness.core.protocols.candidate import CallableCandidate
from velari_harness.core.schemas.dataset import Dataset, Example, Task

dataset = Dataset("tickets", [Example("Card was charged twice", "high"), Example("How do I change my avatar?", "low")])
candidate = CallableCandidate(lambda text: "high" if "charged" in text else "low")

result = Harness.for_task(Task("ticket-priority", dataset), candidate, scorers=[exact_match]).run()
result.summary["exact_match"].mean  # 1.0
```

More in the [core](../../examples/ai/harness/core/README.md) and [skills](../../examples/ai/harness/skills/README.md) examples.

## Install

This package is a member of the `velari-suite` `uv` workspace. From the repository root:

```bash
uv sync --all-extras
```

No optional extras are defined yet.

## Develop

From the repository root:

```bash
uv run pytest tests/harness      # tests
make lint                        # ruff
make typecheck                   # pyright
make -C packages/velari-harness info
```

Tests live under the root `tests/harness/`, not next to the source. Coding conventions are in `.claude/rules/guidelines/python/`.
