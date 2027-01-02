# Simulation

Runs an agent against a simulated world, one action at a time, so a scorer can check what the agent changed. See [architecture.md](architecture.md) for components and flow, [plan.md](plan.md) for the work in progress and [simulation.md](../../plan/simulation.md) for the design.

## Glossary Terms

### Participants and setup

| Term | Examples | Description |
|---|---|---|
| **World** | A booking desk | The simulated environment the agent acts on. It holds state, reacts to actions and says when the episode ends. |
| **Policy** | A rebooking agent | The agent under test, seen one step at a time: it takes an observation and returns an action. |
| **TrialContext** | `TrialContext(seed=0, workdir=Path("/tmp/trial-0"))` | The per-trial facilities from the harness core; an episode uses its seed and working directory. |

### Within a step

| Term | Examples | Description |
|---|---|---|
| **Action** | A reply, a search query such as `search SFO-JFK` | What the agent does in one step. |
| **Observation** | `Open seats: Flight 318` | What the world shows the agent: first from `reset()`, then after each action. |
| **State** | `{"flight": "Flight 318"}` | A snapshot of the world, read with `state()` by a scorer. The agent does not receive it. |
| **Step** | `rebook Flight 318` and the world's reply | One action and the world's reply to it (`StepResult`). |
| **StepRecord** | `StepRecord(action="rebook Flight 318", observation="Rebooked on Flight 318")` | The saved form of a step: the action and the observation that followed. |

### Across an episode

| Term | Examples | Description |
|---|---|---|
| **Episode** | Rebooking one cancelled flight | One full play of a world, from `reset()` until it ends. |
| **Trajectory** | Search for seats, then rebook | The episode's step records, in order. |
| **Termination** | `TERMINATED`, `TRUNCATED` | Why an episode ended. `TERMINATED`: the world ended it, whether or not the task succeeded. `TRUNCATED`: an outside limit cut it short such as reaching `max_steps`. |

Harness-wide terms such as Trial, Candidate and Scorer are in the [harness glossary](../../glossary.md).

## Modules

Below, `core/` means `packages/velari-harness/velari_harness/simulation/core/`.

| File | Provides | Description |
|---|---|---|
| `core/world.py` | <ul><li><code>World</code></li><li><code>StepResult</code></li><li><code>Termination</code></li><li><code>Policy</code></li></ul> | The interface a simulated world implements, and the agent's one-step signature. |
| `core/episode.py` | <ul><li><code>run_episode</code></li><li><code>StepRecord</code></li><li><code>EpisodeResult</code></li></ul> | Plays one episode and records every step, the states before and after, and how it ended. |

## Usage

A rebooking desk: a flight was cancelled, and the agent searches for seats and rebooks.

```python
from pathlib import Path
from velari_harness.core.protocols.candidate import TrialContext
from velari_harness.simulation.core.episode import run_episode
from velari_harness.simulation.core.world import StepResult, World


class RebookingDesk(World):
    def reset(self, input, *, seed, workdir):
        self._flight = None
        return f"Booking {input}: Flight 212 was cancelled"

    def step(self, action):
        if action.startswith("rebook "):
            self._flight = action.removeprefix("rebook ")
        return StepResult(observation="Open seats: Flight 318", terminated=self._flight is not None)

    def state(self):
        return {"flight": self._flight}

    def close(self):
        self._flight = None


policy = lambda observation: "rebook Flight 318" if "Open seats" in observation else "search SFO-JFK"
result = run_episode(RebookingDesk(), policy, "PNR-7Q3K", TrialContext(seed=0, workdir=Path("/tmp/trial-0")))
result.num_steps, result.final_state    # (2, {'flight': 'Flight 318'})
```

## Current limits

- Steps are not recorded as events through `ctx.emit`.
- Episodes do not yet run under the harness `Runner`.

## Applicability of `examples/ai/simulator/`

We assume these two files are not examples of this feature, and leave them out of its PR. They are local, uncommitted drafts.

| File | What it holds | Why it does not apply |
|---|---|---|
| `abtesting.py` | An `ABTestDesign` class with its methods commented out. | Sizes an A/B test; it has no world, policy or episode. |
| `simulator.py` | Types for planning and logging experiment runs, and an `LLMRunner` that returns no metrics. | Runs a configuration over parameters and replicates; nothing holds state that an agent changes. |

The assumptions behind this:

- Here, "simulation" means a `World` that a `Policy` acts on step by step, not a sweep of experiment runs.
- Neither file imports `velari_harness.simulation`.
- A runnable example of this feature is planned for `examples/ai/harness/simulation/` (step 18f in [simulation.md](../../plan/simulation.md)).
- The drafts may suit a separate experiment-design feature; that is not decided.

## Unused files

Nothing outside the tests imports either module yet.
