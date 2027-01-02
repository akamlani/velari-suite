# Simulation layer (`velari_harness/simulation/`)

Part of [../../roadmap.md](../../roadmap.md). Requires stage 2 up to increment 17 (`TrialContext`, implemented; see the [build order](../core/plan.md#build-order)). Status: step 18a built; the rest planned. Goal: a base layer on top of the core where a candidate acts on a simulated world instead of answering one fixed input, with worlds that are deterministic or LLM-based and that both run offline.

## What simulation means here

A **world** holds state that a candidate changes by acting; it says when the episode ends; and a scorer checks its final state. The references simulate different things with this shape:

| Kind of world | Example | What reacts |
|---|---|---|
| Static | HUD ops-diagnostics cookbook: seeded log files the agent reads | Nothing; the grade reads the answer |
| Stateful | tau²: a database changed by tool calls. HUD coding cookbook: a repository graded by hidden tests | State that the agent's actions change |
| Reactive | tau², MLflow `ConversationSimulator`, Coval: an LLM plays the user | A second party answers back |
| Continuous | HUD robot cookbook: a physics simulator stepped at a control rate | Time advances in ticks |
| Multi-party | Concordia, OASIS, PettingZoo, OpenSpiel: several agents or simulated people act in one world | Every party; one `step(action)` takes a single party's action, so this needs a different shape |
| Replay | Raindrop Simulate: recorded production events replayed against a changed agent, with its services simulated and stateful | The services; user turns come from the recording |
| Learned | Qwen-AgentWorld: a trained language world model predicts the observation for each action | A model; it has no ground-truth state, only the transcript |

Inspect and Harbor provision a real sandbox, which is isolation, not simulation. lm-evaluation-harness, HELM and MLE-bench have no simulation. Simile simulates people, not an agent's world, so it is out of scope. The per-framework comparison is in [framework-comparison.xlsx](../../framework-comparison.xlsx), and the sources are in the [research references](../../roadmap.md#research-references). The full taxonomy of worlds and purposes is on the Taxonomy sheet of [framework-comparison.xlsx](../../framework-comparison.xlsx).

The base runner does not change: none of the references puts the loop in its runner. The shared base is dataset, candidate, scorer and repeats, which the core already has.

### Archetypes and how they combine

The references fall into eight archetypes. This is a synthesis of the research, not a taxonomy any one framework uses; the per-framework classification it draws on is on the Taxonomy sheet of [framework-comparison.xlsx](../../framework-comparison.xlsx).

| Archetype | What it is | Seen in | Grading usually reads | Fits `World` as built |
|---|---|---|---|---|
| No world | Input in, output out | HELM, classic evals, our `Runner` | The output against a reference | Not needed: the `Candidate` path |
| Provisioned real world | A real sandbox with real tools, files and services | Harbor, Terminal-Bench, APEX-SWE, OpenWorldEngineer, HUD, verifiers runtimes | Tests or a verifier on the final workspace | Partly: `state()` is a workspace reference, and the agent usually drives |
| Simulated stateful app world | Coded fake services with a database | tau-bench and tau², AppWorld, ToolSandbox, Archipelago, Raindrop's services | Final state against expected state, plus information checks | Yes: the target case |
| Simulated party | A scripted or LLM user or counterpart | tau² user simulation, verifiers `user-sim`, Coval, MLflow | The conversation and the resulting state | Yes: the target case |
| Multi-party or social | Several agents or people in one world | Concordia, OASIS, PettingZoo, OpenSpiel | Per-party returns, behavior metrics, or none | No: needs one action per party |
| Continuous physical or control | Time passes; numeric observations | Gymnasium, dm_control, Isaac Lab, robosuite, CARLA, Habitat | A return from a reward function | Not directly: needs timed steps |
| Learned world | A model predicts the environment's response | Qwen-AgentWorld; LLM-simulated tools in Simia and VULCAN | A judge on fidelity, or a trajectory scorer | Yes, but `state()` is only the transcript |
| Replay world | Recorded events replayed against a changed agent | Raindrop Simulate; AgentWorldBench | A paired comparison with the recording | Yes: actions come from the recording |

A ninth item is not a world: **control flow across agents**, which is verifiers v1's "Environment" (best-of-n, an agent plus a judge, an agent plus a simulated user). It composes worlds and agents.

Archetypes combine along independent axes:

| Axis | Values seen |
|---|---|
| Who drives the loop | The harness calls `step` (Gymnasium, DSGym), or the agent runs its own loop and calls the world's tools (HUD, Archipelago, Raindrop, OpenWorld-harness, verifiers harnesses) |
| Time | Turn-based, event-driven, continuous |
| Who plays the other parties | Nobody, a script, an LLM, a recording, a trained model |
| What grading reads | The output, final state against initial, tests, a rubric with a judge, a return |
| Where the world runs | In process, a local subprocess, Docker, a remote sandbox |
| Purpose | RL training, evaluation, data generation, behavior research, monitoring, change-impact testing |
| Fidelity | Exact (real systems), coded approximations, learned approximations; only Raindrop and Qwen-AgentWorld measure it |

For example, tau² is a stateful app world plus a simulated party, driven by the harness and graded on state; Raindrop is a replay world over simulated services, driven by the agent; Archipelago is a real sandbox with simulated apps, driven by the agent and graded on snapshots.

The base layer covers the middle: turn-based, one agent, a world the harness steps (stateful, party, learned and replay worlds). The edges are open questions below, not oversights: multi-party, continuous time, and agent-driven or sandboxed worlds.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Placement | A separate `velari_harness/simulation/` package that depends on `core/` only | The core stays free of the loop and the world concept; static harnesses never use them |
| Sequencing | Increment 17 (`TrialContext`) first, then this layer as increment 18 | A world cannot be seeded until the candidate receives its seed, and a trajectory needs events on the record |
| First slice | A seeded, state-graded world (stateful archetype) and a scripted user (party archetype), both runnable offline; the LLM-played user follows | Proves one base abstraction over two archetypes, and runs in CI |
| Scorers (assumed, not yet confirmed) | `fn(output, reference)` stays; the final world state is returned inside the output | Keeps "the scorer only scores" and the existing contract; tau² and HUD also grade from the final state (a side-effects check needs both states; see [reward functions](reward-functions.md)) |
| Step cap | Reaching it is a recorded termination, not a failure | The scorer decides what an unfinished episode means |
| Layers | Three layers under `simulation/`: `core/` (the loop contract), `applied/` (helpers several archetypes share) and `archetypes/<name>/` (one kind of world each); dependencies run one way, archetypes to applied to core to `velari_harness/core/` | The base stays free of any one domain; a chat, a database and a replay can each be added without touching it |
| Applied layer timing | Defined now, built on demand: a helper is added to `applied/` when the first archetype needs it, and moved or shared when a second does | Avoids guessing the shape of helpers that nothing uses yet; the repo extracts shared code on real reuse |
| Names | `StepRecord` for one recorded (action, observation) pair; `Turn` is kept only in the party archetype, for a message with a role | `Turn` suggests a conversation, so the base uses a neutral word |

## Design

Built today: `core/world.py` and `core/episode.py`. Not built: `core/candidate.py`, `applied/`, `archetypes/`, and recording steps through `ctx.emit`.

```
simulation/
├── core/                    # layer 1: the loop contract; knows nothing about users, rewards, databases or models
│   ├── world.py             # World protocol, StepResult, Termination, Policy
│   ├── episode.py           # StepRecord, EpisodeResult, run_episode()
│   └── candidate.py         # SimulatedCandidate: a core Candidate that runs one episode per example
├── applied/                 # layer 2: helpers several archetypes share, added when first needed
└── archetypes/              # layer 3: one folder per kind of world
    ├── stateful/            # a seeded world whose state the agent changes, graded from its final state
    └── party/               # a simulated user or counterpart
        ├── dialogue.py      # Turn: one message with a role
        ├── users.py         # ScriptedUser (no model); the UserModel protocol
        └── llm_user.py      # LLMUser and a gateway-backed UserModel (the only file importing velari_ai)
```

Subfolders have no `__init__.py`, and imports inside the package are relative.

| Layer | Holds | May know about | Must not mention |
|---|---|---|---|
| 1. `core/` | The loop contract and its records | Actions, observations, state, termination, the trial context | Users, messages, personas, rewards, databases, MCP, LLMs |
| 2. `applied/` | Helpers several archetypes share: state snapshots and diffs, reward combiners (gate, weighted sum, capped penalty, normalization), state-based scorers, record and replay of trajectories, an agent-driven driver (a world exposed as tools), world-fidelity checks | Rewards, state comparison, drivers, recording | Any one domain |
| 3. `archetypes/` | The simulated party, the stateful app world, and later replay, learned, sandbox, multi-party and continuous worlds | Its own domain | Other archetypes |

The `applied/` list is the set of candidates the research found, not a commitment: each item is built when an archetype needs it.

- **`World`** (core): `reset(input, *, seed, workdir)` builds the world from the example's input and the trial seed and returns what the agent sees first. `step(action)` returns a `StepResult(observation, terminated, info)`. `state()` returns a snapshot for graders, and `close()` always runs. A static world terminates on its first step, a conversation returns the user's reply, and a physics world would advance a tick.
- **`Policy`** (core): a callable from observation to action. It is the thing under test.
- **`run_episode`** (core): `run_episode(world, policy, input, ctx, max_steps)` resets, then acts and steps until `terminated` or `max_steps`. Each step is a `StepRecord(action, observation)` and is emitted as an event through `ctx.emit`. It returns `EpisodeResult(initial_observation, initial_state, final_state, trajectory, termination)`, with `num_steps` as a property; `initial_state` lets a scorer compute what the episode changed, for a side-effects check (see [reward functions](reward-functions.md)). Reaching `max_steps` is `TRUNCATED`, not a failure, and an exception propagates after `close()` has run.
- **`Termination`** (core): two coarse values, `TERMINATED` (the world ended the episode) and `TRUNCATED` (an outside stop cut it short). Generic code, such as `run_episode` and any scorer that only asks whether the episode finished, depends on these two alone. Finer reasons belong to the layers above (see the open question on termination types).
- **`SimulatedCandidate(make_world, make_policy, max_steps)`** (core): a core `Candidate` that runs one episode per example, using its trial seed and working directory, and returns an `Output` whose value is the `EpisodeResult`. `Runner` and `Harness` are unchanged. The candidate never sees `Example.reference`, so the expected end state stays hidden, as with tau² and HUD.
- **Stateful archetype**: a seeded world (for example, incident files) whose state the agent's actions change and whose `state()` a scorer reads. It is the first archetype built, because it needs no model and exercises the first `applied/` helper (a state diff).
- **Party archetype**: `Turn(role, content)` records one message. `ScriptedUser` follows a script (replies by turn, or by seed among scripted variants) and stops on a marker; it uses no model, so the same seed gives the same trajectory. `LLMUser` plays the user from a goal and an optional persona and rules (the split MLflow and Coval use), and sees only the conversation, never the tool calls (as in tau-bench). It depends on a small `UserModel` protocol (`reply(history) -> str`), so offline runs and tests inject a scripted or recorded responder; `llm_user.py` adds a `UserModel` backed by `LLMGateway.chat`. LLM output is only best-effort deterministic, even with a fixed seed.
- **Offline**: the stateful world and `ScriptedUser` need nothing. The LLM user runs offline through an injected responder, and the example has an `offline` switch (on by default) and a live mode.

## Use cases built on top of this package

Applied harnesses can sit on top of this layer. Raindrop's change-impact replay is an example: examples taken from production traces, a world built from those traces, the new agent version as the candidate, and a paired comparison with the production run as the baseline. It needs worlds built from traces, a loader from events, a baseline comparison (stage 3) and a measure of world fidelity. None of these changes this layer's interface; the loop can be driven by the harness (`run_episode`) or by the agent itself, which calls the world's tools (see the open question on who drives the loop in the [environment note](../core/environment.md)).

## Build order

| Step | Adds | Status |
|---|---|---|
| 17 | `TrialContext`: the seed, a per-trial working directory and `emit` events on the `TrialRecord` (the prerequisite; built in [stage 2](../core/plan.md#build-order)) | Implemented |
| 18a | `core/world.py` and `core/episode.py`: `World`, `StepResult`, `Termination`, `Policy`, `StepRecord`, `EpisodeResult`, `run_episode`, tested with a small in-test world | Implemented (steps are not yet emitted as events) |
| 18b | `core/candidate.py`: `SimulatedCandidate` under the real `Runner` and `Harness` | Planned |
| 18c | `archetypes/stateful/`: a seeded incident-files world graded from its final state; the first `applied/` helper (a state diff) is written here, when it is needed; decide here whether the stateful archetype needs a reason finer than `Termination` (see the open question on termination types) | Planned |
| 18d | `archetypes/party/`: `dialogue.py` and `users.py` (`Turn`, `ScriptedUser`, `UserModel`) | Planned |
| 18e | `archetypes/party/llm_user.py`: `LLMUser` with a scripted responder and a fake gateway | Planned |
| 18f | The example `examples/ai/harness/simulation/`: the stateful world and the scripted user, then the LLM user offline, with a README | Planned |
| 18g | Docs: glossary rows (World, StepRecord, Termination, the three layers, and Scenario as an informal term), a stage 2 section, and the rename sweep in the other docs (`done` to `terminated`, `DONE` and `MAX_STEPS` to `TERMINATED` and `TRUNCATED`) | Planned |

## Not in this layer

Repeated trials and `pass^k` reliability (`Environment.seed_for` already takes a trial number), concurrency, container sandboxes, physics or robot bridges, a live model as the default, a change to the scorer signature, and a record store.

## Open questions

- **Scorer contract:** confirm it stays `fn(output, reference)`. If scorers should see the trajectory directly, that is a core change to settle before 18b.
- **Shape of increment 17:** built as this layer assumed: a seed, `emit` and a working directory, passed explicitly as `ctx` (a temporary directory by default, kept under a root).
- **`reset` input:** passing only the example's input keeps the reference out of the world; revisit if a world needs more.
- **LLM determinism:** an LLM user can differ between runs even with a fixed seed; repeats are the later answer.
- **Timed steps:** once [stage 7](../observability/plan.md) adds `ctx.span`, a world step can be a timed, nested event; until then a step is a point event.
- **World fidelity:** Raindrop reports a faithfulness measure for its simulated World, and we have none. How well a world reproduces reality is not part of this layer, but it belongs in the evaluation layer. Qwen-AgentWorld's benchmark shows a method: replay recorded real actions into the world and score each predicted observation against the real one with a judge, so a world can be evaluated as a candidate.
- **Worlds without ground-truth state:** a world that is itself a language model (such as Qwen-AgentWorld) has no state of its own, so `state()` returns the transcript and state-based grading is unavailable; a judge or a trajectory scorer is needed.
- **Agent-driven worlds speak MCP:** Archipelago, HUD and OpenEnv all give the agent the world through MCP tools, so an agent-driven candidate would likely expose a `World` as an MCP server that any MCP agent can attach to; not built here.
- **Large states:** Archipelago snapshots a whole file tree before and after, and OpenWorld-harness submits work as Git commits. For a file-based world, `state()` could return a reference to a copy in the trial's directory instead of an in-memory value; to decide when such a world is built.
- **Wall-clock budgets:** OpenWorld-harness paces the agent against a time budget and keeps the hard timeout above it so the final submit can finish. A time limit is an outside stop like `max_steps`, so it would be `TRUNCATED`; where its limit lives is open.
- **Where a world runs:** verifiers offers subprocess, Docker and remote-sandbox runtimes and refuses tasks that need an image or a network policy in the local one; a world that needs isolation or services would need the same choice, which is not built here.
- **Agent-driven worlds:** `SimulatedCandidate` covers a harness-driven loop. A candidate whose agent runs its own loop against the world's tools is an `applied/` piece, not built here.
- **Where a helper lives:** a helper that only one archetype uses stays in that archetype until a second needs it, then moves to `applied/`; the first candidate is the state diff.
- **Termination types beyond the two:** the applied and archetype layers will want finer reasons than `TERMINATED` and `TRUNCATED`: a user who gave up or asked for a human (party), an invalid action or a goal reached (stateful), a wall-clock timeout or an exhausted budget (applied), a policy gate tripped. Python does not allow it by inheritance: an enum that already has members cannot be subclassed (`TypeError: cannot extend`). Options: (a) keep `Termination` as the coarse value and add an optional `reason: str` on `StepResult` and `EpisodeResult`, which each layer fills from its own `StrEnum` (a `StrEnum` member is a plain `str`), with every reason mapping to one coarse value so generic code still works; (b) widen `Termination` itself as archetypes appear, which couples the core to every domain; (c) carry the reason only in `StepResult.info`, which needs no change but is untyped and easy to miss. Leaning (a): it is additive, keeps the core domain-free, and lets each layer own its vocabulary. Decide at 18c, when the first archetype needs one, and note that an exception or a failed grader is not a termination: it is a trial failure, recorded elsewhere.
- **The `velari_ai` import** in `llm_user.py` is the one coupling. If it becomes a problem, the file moves to the evaluation layer (stage 3).
