# Plan: simulation core (PR 5)

**Status:** in progress. One PR from branch `simulation-core`; the owner reviews and merges it.

The full design of the simulation layer is in [simulation.md](../../plan/simulation.md). This PR covers its build step 18a.

## Files in the PR

- `packages/velari-harness/velari_harness/simulation/core/world.py` (new): `World`, `StepResult`, `Termination`, `Policy`.
- `packages/velari-harness/velari_harness/simulation/core/episode.py` (new): `run_episode`, `StepRecord`, `EpisodeResult`.
- `tests/harness/simulation/core/test_world.py`, `test_episode.py` (new).
- `docs/packages/velari-harness/plan/simulation.md` (changed): the design.
- `docs/packages/velari-harness/features/simulation/` (new): this plan, the README and the architecture spec.

## Files left out

- `examples/ai/simulator/abtesting.py`, `simulator.py`: unfinished outlines that do not use the simulation package (see the [README](README.md#applicability-of-examplesaisimulator)).

## Dependencies

- `TrialContext` from `velari_harness/core/protocols/candidate.py`, already on `main`.
- Standard library only; no new packages.

## Steps

0. Plan and README (done).
1. List the files and dependencies and check them on a copy from `main` (done): ruff, pyright, `ty` and tests passed.
2. `episode.py`: call `close()` even when a step raises, and add `max_steps` so an episode can end as `TRUNCATED`; add tests (done).
3. Review `world.py` and the existing tests (done).
4. Update `simulation.md` and the feature docs to match the code (done).
5. Decide on the examples (done: left out).
6. Verify on a copy with only the PR's files, then commit, push and open the PR.

## Later phases

Build steps 18b to 18g in [simulation.md](../../plan/simulation.md): `SimulatedCandidate`, the stateful and party archetypes, the LLM user, a runnable example and the remaining docs.

## Limits

- `run_episode` does not yet emit events through `ctx.emit`, which the design describes; left to a later phase.
- Nothing outside the tests uses the package yet.
