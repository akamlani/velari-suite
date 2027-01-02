# Simulation architecture

What is built today in `velari_harness/simulation/core/`. Parts marked **planned** are designed in [simulation.md](../../plan/simulation.md) and not built. Terms are defined in the [README](README.md#glossary-terms).

## Components

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    W["Your World"]
    P["Your Policy<br/>(the agent)"]
    H["TrialContext<br/>from the harness core"]
    C["world.py<br/>World, StepResult<br/>Termination, Policy"]
    R["episode.py<br/>run_episode()"]
    E["episode.py<br/>StepRecord<br/>EpisodeResult"]
    S["Scorer"]

    W -. implements .-> C
    W --> R
    P --> R
    H --> R
    R --> E
    E -. read by .-> S

    classDef yours stroke-dasharray: 5 5
    class W,P yours
```

Dashed boxes are what you provide. Dependencies run one way: `simulation/core` imports from `velari_harness/core`, never the reverse. No scorer is connected to the episode result yet.

## Relationships

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
classDiagram
    class World {
        <<interface>>
        +reset(input, seed, workdir) Any
        +step(action) StepResult
        +state() Any
        +close() None
    }
    class StepResult {
        +observation Any
        +terminated bool
        +info Dict
    }
    class StepRecord {
        +action Any
        +observation Any
    }
    class EpisodeResult {
        +initial_observation Any
        +initial_state Any
        +final_state Any
        +trajectory Tuple
        +termination Termination
        +num_steps int
    }
    class Termination {
        <<enumeration>>
        TERMINATED
        TRUNCATED
    }
    class TrialContext {
        +seed int
        +workdir Path
    }

    World ..> StepResult : returns
    EpisodeResult "1" *-- "many" StepRecord : trajectory
    EpisodeResult --> Termination
    TrialContext ..> World : seed and workdir
```

`Policy` is a plain callable from observation to action, so any function or object with `__call__` fits. `TrialContext` has more fields than the two an episode uses.

## User flow

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    A["Write a World<br/>reset, step, state"] --> B["Choose the agent<br/>as a Policy"]
    B --> C["Create a TrialContext<br/>seed and working directory"]
    C --> D["Call run_episode()"]
    D --> E["Read the EpisodeResult"]
    E --> F["Compare initial_state<br/>with final_state"]
```

## One episode

```mermaid
sequenceDiagram
    participant U as Caller
    participant R as run_episode
    participant W as World
    participant P as Policy

    U->>R: world, policy, input, ctx, max_steps
    R->>W: reset(input, seed, workdir)
    W-->>R: first observation
    R->>W: state()
    W-->>R: initial state
    loop until terminated or max_steps is reached
        R->>P: observation
        P-->>R: action
        R->>W: step(action)
        W-->>R: StepResult
        Note over R: save a StepRecord
    end
    R->>W: state()
    W-->>R: final state
    R->>W: close()
    R-->>U: EpisodeResult
```

The policy sees only observations. State goes into the result for a scorer and is never passed to the agent.

## Gaps and planned parts

| Item | Status |
|---|---|
| Events through `ctx.emit` | Planned |
| `SimulatedCandidate`, to run episodes under the harness `Runner` | Planned |
| Stateful and party archetypes, including an LLM user | Planned |
