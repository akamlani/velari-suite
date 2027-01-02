# Stage 2: Core kernel (`velari_harness/core/`)

Part of [../../roadmap.md](../../roadmap.md). Requires stage 1. Goal: the harness-agnostic layer (L0) that every category builds on. Nothing in `core/` knows about LLMs, agents, scikit-learn or data science.

## What the kernel does

A [harness](../../glossary.md#harness-vocabulary) executes a Task against a Candidate, under an Environment, for N trials; it records every trial and reduces the records to a Result, reproducibly. The terms are defined in the [glossary](../../glossary.md); the sources are in the research references of [../../roadmap.md](../../roadmap.md#research-references).

```
Task (examples + scorers) ─┐
Candidate (system under test) ─┼─> Runner ─> TrialRecord x (examples x trials) ─> Result (table, summary, save/load)
Environment (seed, limits) ─┘
```

## Build order

Stage 2 is built in small increments, each with its own tests, instead of all at once. The [glossary](../../glossary.md#component-glossary) describes the finished kernel; this section says what exists today.

| Increment | Adds | Status |
|---|---|---|
| 1 | `Harness` (setup, execute, teardown lifecycle, `from_config`), `HarnessConfig` (`name`), a minimal `Result` (pydantic response schema), `Status` | Implemented |
| 2 | `Candidate` protocol and `CallableCandidate`, with generic input and output | Implemented |
| 3 | `Runner` (sequential, one trial per input), `TrialRecord`, `Status` | Implemented |
| 4 | `Task` (name, inputs, version) | Implemented |
| 5 | `Environment` (base seed, derived trial seeds) | Implemented |
| 6 | `TaskHarness`: a ready-made harness that wires `Harness`, `Runner`, `Task` and `Candidate` | Implemented |
| 7 | Hardening: validated frozen `HarnessConfig`, `teardown` in a `finally`, `TaskResult` with trial counts | Implemented |
| 8 | Scorers as plain functions `fn(output, reference)`; optional `references` on `Task`; `TrialRecord.scores`; `TaskHarness` scores each successful trial; `TaskResult.scores` (mean per scorer) | Implemented |
| 9 | Simplification: `Harness` becomes the container (`run()` chains run, score, package); the extension base, `TaskHarness`, harness hooks and the run-level status are removed; `Runner` only runs; one `Result` | Implemented |
| 10 | `Case` (input and optional reference); `Task(name, cases)` replaces `inputs` and `references`; `TrialRecord` keeps its `case`; the Runner runs cases and `Harness.score` reads `record.case.reference` | Implemented |
| 11 | `Output` (value, usage, artifacts): a candidate may return one or a plain value; `Outcome.output` is an `Output`; the Harness scores the plain value; `Result.usage` totals usage | Implemented |
| 12 | Structured `Score` (value, passed, label, explanation, failure, metadata); `Case` renamed `Example` and moved into `record.py` (`Task.examples`, `TrialRecord.example`); a scorer may return a number, a bool or a `Score` | Implemented |
| 13 | `Dataset`: ordered, immutable examples with uids (a content hash when none is given) and a `fingerprint`; `Example` (now with `uid`), `Dataset` and `Task` live in `schemas/dataset.py`, and `request/task.py` is removed; `Task(name, dataset, version)` | Implemented |
| 14 | `Environment` wired in: the `Harness` takes one (default `Environment()`), the `Runner` derives each trial's seed from it and `TrialRecord.seed` records it; the candidate gets the seed through `TrialContext` since increment 17 | Implemented |
| 15 | `Result.summary` replaces `Result.scores`: per scorer a `ScoreSummary(mean, stderr, n, invalid)`; the run spec is deferred until the record store needs it | Implemented |
| 16 | Skills layer: `Skill` and `SkillValidator` (the open Agent Skills rules), `SkillRegistry` (a table of skills on the new generic `RecordRegistry`, which reuses `velari_data`'s `Registry`), `catalog_text` for prompts; a skill-trigger example; the harness examples split into `core/` and `skills/` | Implemented |
| 17 | `TrialContext(seed, workdir)` with `emit(name, data)`: the derived seed reaches the candidate, a trial working directory exists, events land on `TrialRecord.events`; the candidate lifecycle becomes `setup(ctx)`, `run(input, ctx)`, `teardown(ctx)`; the skills example emits `skill_triggered` | Implemented |
| 18 | Simulation base layer (`simulation/`): `World`, `run_episode`, `SimulatedCandidate`, a scripted and an LLM-played user; see [../simulation/design.md](../simulation/design.md) | Part built: `World` and `run_episode`; the rest planned |
| 19 onward | Not yet planned: metrics and reducers, store and `rescore`, limits and error policies, repeated trials, `ExampleView`, `Sandbox`. Added one increment at a time, each re-planned when the previous one is done | |

### Increment 1: Harness and its config

> **Superseded in increment 9:** the `execute()`/`setup()`/`teardown()` hooks and `from_config` described here no longer exist. `Harness` is now a concrete container; see increment 9.

Files under `velari_harness/core/`:

| File | Contents |
|---|---|
| `schemas/types.py` | `Status`: `SUCCESS`, `ERROR` |
| `execution/config.py` | `HarnessConfig(name)`; `HarnessConfig.from_config(cfg, defaults, **overrides)` with precedence overrides, then `cfg`, then `defaults`; an empty `name` raises `ValueError`; unknown fields raise `TypeError` |
| `schemas/response/result.py` | `Result(name, outcome)`: a pydantic model, so it serialises to and from JSON; `outcome` is an `Outcome` (see increment 3), which rejects a negative duration |
| `execution/harness.py` | `Harness`: `from_config(cfg, **overrides)` (name defaults to the class name), hooks `setup()`, abstract `execute()`, `teardown()`, and `run() -> Result` |

Behavior:
- `run()` calls `setup`, `execute`, then `teardown`. It never raises: a failure in any hook becomes an `ERROR` result with `ExceptionType: message`, the first failure wins, and `teardown` always runs.
- A category harness adds settings by defining a frozen `HarnessConfig` subclass and passing an instance to its constructor (`from_config` builds only a plain `HarnessConfig`). `self.config` is typed as the base `HarnessConfig`, so a subclass narrows it with `isinstance` for now; making `Harness` generic over its config is left until a second harness needs it.
- The core does not seed global RNG state, and a harness has no seed of its own: the one seed belongs to the `Environment` (increment 5). `HarnessConfig` and `Result` do not carry one.
- `Harness` does not yet hold a task, candidate or scorers, and there is no tracking or output directory. Those arrive in later increments.

Tests: `tests/harness/core/execution/test_config.py`, `tests/harness/core/execution/test_harness.py` and `tests/harness/core/schemas/response/test_result.py` (20 tests with the package smoke tests). `pydantic>=2.9` is declared in the package's `pyproject.toml`.

### Increment 2: Candidate

> **Changed in increment 17:** the lifecycle methods now take a `TrialContext`: `setup(ctx)`, `run(input, ctx)`, `teardown(ctx)`.

A [Candidate](../../glossary.md#component-glossary) is the thing a harness runs and measures: anything that takes an input and returns an output.

| File | Contents |
|---|---|
| `protocols/candidate.py` | `Candidate` (a `typing.Protocol`): `setup()` and `teardown()` that do nothing by default, and an abstract `run(input) -> output`. `CallableCandidate(fn)` wraps any function |

Behavior:
- **Lifecycle belongs to the caller.** The caller runs `setup()`, then `run()`, then `teardown()`, and must call `teardown()` even when `run()` raised. Nothing enforces that yet because there is no runner.
- **`run()` does not catch anything.** An exception propagates to the caller, which decides what it means. Classifying errors is the planned `ErrorPolicy`.
- **A candidate implements only `run()`.** Subclass `Candidate` and the other two hooks are inherited. (The default hooks have an explicit `return None` body so that `ty`, the IDE checker, does not treat them as abstract.) An object with all three methods also satisfies the protocol without subclassing. A subclass without `run()` cannot be instantiated.
- **Generic input and output.** Both are `Any` until `Case` and `Output` exist.
- **`Harness` is unchanged.** It does not hold a candidate. How a harness holds one (composition) next to today's subclass-and-`execute()` extension point is Q1 in the architecture spec, to be decided when the task and runner are planned. Until then a harness subclass can create a candidate itself and call it from its hooks.

Not in this increment: `CaseView`, `TrialContext`, `Sandbox`, adapters for agents, gateways or model drivers (stages 3 and 4).

Tests: `tests/harness/core/protocols/test_candidate.py` (5 test functions, 7 cases: one test is parametrized over three callables). The docstrings show an applied example (a `velari_ai` agent wrapped as a candidate); it is illustrative and not executed.

### Increment 3: Runner

A [Runner](../../glossary.md#component-glossary) runs a candidate over inputs and records how each trial went.

| File | Contents |
|---|---|
| `schemas/types.py` | `Status` is used for trials too (one enum for runs and trials); `ReasonCode` (by cause: `INVALID_INPUT`, `NOT_FOUND`, `PERMISSION_DENIED`, `TIMEOUT`, `UNAVAILABLE`, `UNEXPECTED`) in `Outcome.failure` (`Failure(error, reason_code)`), which is `None` on success. The Runner classifies the exception type (`Failure.REASON_RULES`); a candidate can raise `TrialError(reason_code, message)` (`core/errors.py`) to declare its own |
| `schemas/response/record.py` | `Outcome` (pydantic, generic in its `output`): `output`, `failure` and `duration_sec`, with `status` derived (`SUCCESS` when there is no failure); `Failure(error, reason_code)` with the exception-to-reason-code rules; `TrialRecord(index, input, outcome, scores)` |
| `execution/runner.py` | `Runner().run(candidate, inputs) -> List[TrialRecord]` |

Behavior:
- **One trial per input, in order, one after another.** Each trial runs the candidate's `setup`, `run` and `teardown`, so the lifecycle runs once per input.
- **Failures are data.** An `Exception` in a trial becomes an `ERROR` record with `ExceptionType: message`, and the run carries on with the next input. The first failure in a trial wins. A `teardown` failure after a successful `run` makes the record `ERROR` but keeps the output.
- **`teardown` always runs**, including for `KeyboardInterrupt` and `SystemExit`: the Runner uses `try/finally`, so a `BaseException` runs `teardown` and then propagates out of `run()`. Records of earlier trials are lost in that case. (`Harness.run()` does not do this; see D2 in the architecture spec.)
- **The Runner is stateless** and takes no configuration yet. It is a class so that limits and an error policy have somewhere to attach later.
- **The result is a list of records**, not a `Result`: the name `Result` is taken by the run outcome from increment 1 (Q2 in the architecture spec), and aggregation does not exist yet.
- **`Harness` is unchanged** and does not call the Runner. How they connect is open (Q7).

Not in this increment: cases and datasets (inputs are plain values), `Task`, scorers, repeated trials and per-trial seeds, `Environment`, limits and `ErrorPolicy`, artifacts, `score=False`, concurrency, a result store.

Tests: `tests/harness/core/execution/test_runner.py` (8) and `tests/harness/core/schemas/response/test_record.py` (2). The docstrings show an applied example (an agent candidate over support questions); it is illustrative and not executed.

### Increment 4: Task

A [Task](../../glossary.md#component-glossary) is what is measured: a named, versioned set of inputs, with no mention of who is measured.

| File | Contents |
|---|---|
| `schemas/request/task.py` | `Task(name, inputs, version="1")`: a frozen dataclass; an empty `name` raises `ValueError`; `inputs` is stored as a tuple |

Behavior:
- **Candidate-agnostic.** A task never names a candidate, so one task is run against several (a baseline and a variant) through the same inputs. This is the point of separating `Task` from `Candidate`.
- **Immutable.** The dataclass is frozen and `inputs` is copied into a tuple, so changing the list you passed in later does not change the task. The immutability is shallow: the input values themselves are not copied.
- **Plain inputs for now.** `inputs` stands in for the dataset of cases. It will be replaced by a dataset when `Case` and `Dataset` exist.
- **Not connected to the Runner.** `Runner.run(candidate, task.inputs)` is how they are used together today; whether the Runner takes a `Task` directly is open (Q8).

Not in this increment: `Case` and `Dataset`, scorers, preparation steps, repeated trials, the missing-score policy, a dataset fingerprint.

Tests: `tests/harness/core/schemas/request/test_task.py` (5). The docstring shows the baseline-versus-variant example (run) and an applied agent-evaluation task (illustrative).

### Increment 5: Environment

An [Environment](../../glossary.md#component-glossary) holds the conditions of a run that must not vary between runs. For now that is the base seed. What an environment is, how the layers use it and how it grows are in the [environment note](environment.md).

| File | Contents |
|---|---|
| `schemas/request/environment.py` | `Environment(seed=42)`: a frozen dataclass; a `seed` that is not an `int` (or is a `bool`) raises `TypeError`; `seed_for(key, trial=0) -> int` derives a trial seed |

Behavior:
- **Derived, repeatable seeds.** `seed_for` hashes `"{seed}:{key}:{trial}"` with SHA-256 and returns a value in `[0, 2**32)`. The same arguments give the same seed in any process (Python's `hash()` varies between processes, so it is not used); a different base seed, key or trial gives a different seed. The range suits NumPy and scikit-learn.
- **The core applies no seed.** Nothing seeds or reads global random state; `seed_for` only returns a number for a candidate to use.
- **`key` is the input's position today** and becomes the case id once `Case` exists. It is converted with `str`, so `1` and `"1"` give the same seed.
- **Immutable**, like `Task`.
- **Connected in increment 14:** the `Harness` holds an `Environment` and the Runner records each trial's seed. It is the only place a seed lives: `HarnessConfig` and `Result` no longer carry one.

Not in this increment: the artifacts directory, limits, `ErrorPolicy` and `RetryPolicy`, fail-fast and error-ratio settings, a lazy `Experiment`, `from_config`.

Tests: `tests/harness/core/schemas/request/test_environment.py` (13 cases). The docstring shows the derived seeds (run) and an applied example of seeding a model driver per fold (illustrative).

### Increment 6: TaskHarness

> **Superseded in increment 9:** `TaskHarness` was merged into `Harness`, which now holds the task, candidate and scorers.

A **TaskHarness** wires the pieces: it holds a `Task` and a `Candidate` and runs them through the `Runner`. It is a subclass of `Harness`, so the `Harness` base is unchanged.

| File | Contents |
|---|---|
| `execution/harness.py` (beside `Harness`) | `TaskHarness(config, task, candidate)`; `TaskHarness.for_task(task, candidate, cfg=None, **overrides)`; `execute()` returns `Runner().run(candidate, task.inputs)`; read-only `task` and `candidate` |

Behavior:
- **`run()` returns a `Result` whose `outcome.output` is the list of `TrialRecord`**, one per task input, in order.
- **Status.** `SUCCESS` when the run completes, even if some trials failed. A failing input is in its record as `ERROR`; later inputs still run. (A decision recorded in the architecture spec; an error count on the `Result` is a possible follow-up.)
- **Named after its task** by default (`for_task` defaults `name` to `task.name`); a `name` override wins.
- **Two lifecycles.** The harness's own `setup()` and `teardown()` (inherited no-ops, for subclasses) wrap the whole run; the candidate's `setup`, `run` and `teardown` run once per input inside the Runner.
- **`for_task`, not `from_config`.** The inherited `from_config(cfg, **overrides)` cannot supply a task and a candidate, and adding required arguments to it would break the base signature, so `TaskHarness` has its own constructor method. Calling the inherited `from_config` on it raises `TypeError`.

**Harness or TaskHarness?** `Harness` is the extension base: you subclass it and write `execute()`. `TaskHarness` is the ready-made harness for the usual case, measuring a candidate on a task. The table in the [glossary](../../glossary.md#harness-vocabulary) says which to use. The two names are a known source of confusion; renaming the base to `BaseHarness` was deferred.

Not in this increment: `Environment` (not read yet), scorers (added in increment 8), repeated trials, an error count or summary, concurrency, building a task and candidate from config.

Tests: `tests/harness/core/execution/test_harness.py`, in the `TestTaskHarness` class (7). The docstring shows a task and candidate run for real, and an applied agent example (illustrative).

### Increment 8: Scorers

A trial record said whether the candidate ran, not whether its output was good. A scorer is deliberately just a function, with no new classes or types.

| Change | Where |
|---|---|
| A scorer is a plain function `fn(output, reference)` returning a number (a `bool` counts as 1.0 or 0.0); its `__name__` is the key in `scores`. The argument order matches `velari_evals.metrics`, so `exact_match` and `edit_distance` work unchanged. No built-in scorers | `execution/runner.py` |
| `Task(..., references=())`: the expected value per input, stored as a tuple, same length as `inputs` (`ValueError` otherwise); empty means none. A stopgap until `Case` and `Dataset` | `schemas/request/task.py` |
| `TrialRecord.scores: Dict[str, Optional[float]]`, keyed by scorer name; a scorer that raises gives `None`, not a zero | `schemas/response/record.py` |
| `Runner.run(candidate, inputs, scorers=(), references=())` scores each `SUCCESS` trial after its teardown; a failed trial gets no scores; duplicate scorer names, scorers without references and a length mismatch raise `ValueError` | `execution/runner.py` |
| `TaskHarness.for_task(task, candidate, cfg=None, scorers=())`; scorers on a task without references raise `ValueError` at construction | `execution/harness.py` |
| `TaskResult.scores`: the mean per scorer over its non-`None` values (also in the JSON); became `Result.summary` in increment 15 | `schemas/response/result.py` |

Tests: new cases in `test_task.py`, `test_runner.py`, `test_harness.py` and `test_result.py`. The example scores a CSV of customers against an `expected_email` column.

Not in this increment: a `Scorer` protocol and a `Score` object (a `passed` threshold, label, `valid` flag and `error` text), metrics and reducers beyond the mean, `Case` and `Dataset`, `rescore` and `score=False`, the missing-score policy, repeated trials, judge scorers.

### Increment 7: Hardening

> **Superseded in increment 9:** D2 and the `TaskResult` class are moot: the harness has no hooks, and one `Result` replaced `TaskResult`.

No new core component. It closes the defects D1 to D3 recorded in the architecture spec and two gaps found with `TaskHarness`.

| Change | Where |
|---|---|
| **D1.** `HarnessConfig` checks its name at construction: a non-`str` raises `TypeError`, an empty one `ValueError`, before any hook runs | `execution/config.py` |
| **D2.** `Harness.run()` calls `teardown` in a `finally`, so it also runs for `KeyboardInterrupt` and `SystemExit`, which then propagate (as the Runner already did). Resolves Q4 | `execution/harness.py` |
| **D3.** `HarnessConfig` is a frozen dataclass; a config subclass must also be `@dataclass(frozen=True)`. Resolves Q3 | `execution/config.py` |
| **Error count and JSON round trip.** `TaskResult(Result)` types `outcome` as `Outcome[List[TrialRecord]]` and adds `trials` (a count per `Status`) (also in the JSON), so the records survive a round trip and a run whose every trial failed is visible | `schemas/response/result.py` |
| **One `Outcome` and one `Failure`.** `Result` and `TrialRecord` each hold an `outcome: Outcome` (`output`, `failure`, `duration_sec`, derived `status`), instead of each declaring those fields, so a record cannot have a reason without an error or a status that disagrees. `Outcome` is generic in its `output`, so `TaskResult` types it as `Outcome[List[TrialRecord]]`. `Failure.of(exc)` holds the exception-to-reason-code rules. `Task.references` is `()` when absent (no `Optional`), and the Runner pairs inputs with references through a strict `zip` | `schemas/response/record.py`, `execution/runner.py`, `schemas/request/task.py` |
| **`TaskResult` is built directly.** `TaskHarness.run()` converts the base result with `TaskResult.model_validate(..., from_attributes=True)`; there is no `config_cls` or `result_cls` indirection on `Harness` | `execution/harness.py` |

Tests: 11 new cases across `test_config.py`, `test_harness.py` (classes `TestHarness` and `TestTaskHarness`) and `test_result.py`; the one existing config-subclass test became a frozen dataclass.

A breaking change worth knowing: any `@dataclass` subclass of `HarnessConfig` must now be frozen.

### Increment 9: Harness as the container

The harness and the Runner each wrapped a setup, work, teardown lifecycle, `execute()` existed only so a base class could guarantee that wrapper, and scoring was hidden in the Runner. This increment gives each piece one job.

| Change | Where |
|---|---|
| `Harness` is one concrete class holding a task, a candidate and scorers. `run()` chains three steps: `Runner().run(candidate, inputs)`, `score(records)`, then `Result(name, records, duration_sec)`. `score()` is public, so records can be scored again | `execution/harness.py` |
| `Runner.run(candidate, inputs)` only runs the trials; the scorers and references arguments moved to the harness | `execution/runner.py` |
| One `Result(name, records, duration_sec)` with computed `trials` (a count per status) and `scores`; `TaskResult` and the run-level `outcome` are gone. `Outcome` is no longer generic | `schemas/response/result.py`, `record.py` |
| `Failure(error, reason_code)` replaced the three loose failure fields; the `Step` enum is gone | `schemas/response/record.py`, `schemas/types.py` |
| Removed: the `Harness` ABC, `execute()`, harness-level `setup()`/`teardown()`, `Harness.from_config`, `TaskHarness` | `execution/harness.py` |

Tests: `test_harness.py` is one `TestHarness` class (the scoring cases moved here from `test_runner.py`); `test_result.py` and `test_record.py` follow the new shapes.

A breaking change worth knowing: a run has no `status` or `failure` of its own. Failed trials are data in their records, and anything else (a `KeyboardInterrupt`, a bad argument) raises.

### Increment 17: TrialContext

A candidate was a black box: `run(input) -> output`. The Runner derived a seed for each trial and recorded it, but never told the candidate, and a candidate could not collect files or record what happened inside. `TrialContext` hands a candidate those per-trial facilities.

| Change | Where |
|---|---|
| `Event(name, data, elapsed_sec)`: something a candidate recorded during a trial; `elapsed_sec` counts from the start of the trial and cannot be negative | `schemas/response/record.py` |
| `TrialRecord.events: List[Event]`: what the candidate emitted, in order, also when the trial failed | `schemas/response/record.py` |
| `TrialContext(seed, workdir)` with `emit(name, data=None)`, which copies `data` when it is called, and a read-only `events` that returns independent copies | `protocols/candidate.py` |
| `Candidate.setup(ctx)`, `run(input, ctx)`, `teardown(ctx)`: the context is the last parameter; `CallableCandidate(fn)` ignores it and still calls `fn(input)` | `protocols/candidate.py` |
| The Runner derives the trial's seed once, makes a working directory, passes one `TrialContext` to all three calls and copies its events onto the record. `Runner(environment, workdir=None)`: without a root each trial gets a temporary directory removed when it ends, even if it raised; with a root, `<root>/<index>` is kept | `execution/runner.py` |
| `CustomerValidator` takes the new signatures; `SkillTrigger` emits `skill_triggered` and the example prints the number of such events | `examples/ai/harness/core/`, `examples/ai/harness/skills/` |

Tests: `test_runner.py` (the candidate receives the seed recorded on its record, one context reaches `setup`, `run` and `teardown`, the working directory exists during a trial and is removed after it with and without a failure, each trial gets its own directory, a root keeps each trial's files under its index, events are recorded in order also when the trial fails), `test_candidate.py` (events keep order with non-decreasing offsets, `events` returns a copy; the existing tests use a `ctx` fixture), `test_record.py` (a negative offset raises, a record with events round-trips through JSON).

Decisions: the context is passed explicitly to each method, as the glossary specified, so nothing is stored on the candidate and trials could later run concurrently; `run` takes `input` for now and `ExampleView` replaces it in its own increment; the temporary directory is the default so a run leaves no files behind; a failure to create a kept root stops the run instead of being a trial failure, since it is the environment's problem and not the candidate's; there is no `sandbox` field until `Sandbox` exists.

Not in this increment: `ExampleView`, `Sandbox`, a lazy working directory (every trial makes one, even if unused), concurrent trials, checking that event data is JSON-serializable, and event durations, nesting and exporters to Phoenix or MLflow (see [stage 7](../observability/plan.md)).

A breaking change worth knowing: every `Candidate` subclass changes to `setup(self, ctx)`, `run(self, input, ctx)`, `teardown(self, ctx)`; `CallableCandidate(fn)` is unaffected.

### Increment 16: Skills

The core needed to load, validate and describe skills without knowing how an agent uses them. The design is in the "Skills" note under "Design rules"; this is what was built, in small steps, each checked against the real skills (43 across the repository and `~/.claude/skills`).

| Change | Where |
|---|---|
| `Skill(name, description, path, license, compatibility, allowed_tools, metadata)`, frozen; `Skill.from_dir` reads the frontmatter (the first YAML document); `instructions()` and `resources()` read the body and the bundled files on demand | `schemas/skill.py` |
| `SkillValidator`: the name rules as `skills-ref` applies them (at most 64 characters, lowercase, letters, digits and hyphens, no leading, trailing or double hyphen), a folder named after the skill, a description of 1 to 1,024 characters, `compatibility` of at most 500, string fields and a string-to-string `metadata`; plus two Anthropic platform rules (no `anthropic` or `claude` in a name, no XML tags in a description). The limits are class constants | `schemas/skill.py` |
| `RecordRegistry(Registry)`: named records in a DataFrame, with `get`, `list(**filters)`, `to_dataframe` and `to_xml(columns, root, row, names)`; nothing about skills in it | `velari_data/registry.py` |
| `SkillRegistry(*roots)`: a `RecordRegistry` of the skills under folders (any depth, hidden folders skipped, strict), with the columns `name`, `description`, `path`, `location`, `license`, `compatibility`, `allowed_tools` and one `meta.<key>` per metadata key; `get` returns a `Skill`; `catalog_text(names)` renders name, category, tags and description | `schemas/skill.py` |
| `velari-harness` declares `velari-data` and `pyyaml` | `packages/velari-harness/pyproject.toml` |
| The harness examples are split into `core/` and `skills/`, each with its data, config and README; `skills_cli.py` runs a skill-trigger evaluation with a keyword `SkillTrigger` and `SkillScorer.skill_match` | `examples/ai/harness/`, `examples/_conf/harness/` |

Tests: `test_skill.py` (27 tests, 42 cases) and 17 `RecordRegistry` tests in `tests/data/test_registry.py` (22 cases); the 12 existing registry tests pass unchanged. The example scores 22 of 27 requests (accuracy 0.81, standard error 0.08).

Decisions: reuse `velari_data`'s `Registry` instead of a new harness `Registry[T]`, with the generic table class kept generic and the concrete one in `skill.py`; skills belong to the candidate; loading is strict; the platform rules are kept and unknown frontmatter fields are ignored; category and tags come from a skill's `metadata` and nothing is derived from plugin manifests; the scorer only scores.

Reference implementations used: the Agent Skills [specification](https://agentskills.io/specification) and the source of its `skills-ref` library (the rules were copied, not the code: it is for demonstration only), the [integration guide](https://agentskills.io/integrate-skills) for the catalog format, and, as ideas, `zerodep`'s keyword and BM25 selectors and `agentskills-core`.

Differences from the integration guide, on purpose, and open choices: an empty catalog is `''` and every value is escaped, including the path; loading is strict, where the guide recommends warning and loading anyway on cosmetic problems; a duplicate name raises, where the guide recommends a precedence rule (project over user) with a warning; there are no scan bounds, no fallback for malformed YAML, and no trust gating of project skills.

Not in this increment: the candidate triggering skills with `TrialContext` events, the Stage 3 agent adapter, precedence between folders, lenient loading, and a keyword or BM25 pre-selection of skills.

A breaking change worth knowing: none; the skills layer is new.

### Increment 15: Result summary

`Result.scores` gave only the mean per scorer, which hid how many scores it rested on, how uncertain it was and how many scorers could not judge. `Result.summary` replaces it.

| Change | Where |
|---|---|
| `ScoreSummary(mean, stderr, n, invalid)`: `n` counts the scores that have a value, `invalid` those that have none (the scorer raised); a failed trial is never scored, so it is in neither count | `schemas/response/result.py` |
| `Result.summary: Dict[str, ScoreSummary]`, sorted by scorer name, replaces `Result.scores`; `mean` is `None` with no valid score, and `stderr` (the sample standard deviation over `sqrt(n)`) is `None` below two; computed by the shared `calc_column_stats` | `schemas/response/result.py` |
| `calc_column_stats(df_values, column, by=None, stats=())`: a DataFrame with one row per group and one column per statistic function, named after it. Always computed: count, mean, std, sem, min, median, max, ci_low (95%) and ci_high; `stats` adds more (pandas' var, skew and kurt, and this module's n_na, spread, iqr, mad, `percentile(q)` and `pct_at(value)`). Callers pick the columns they need; `Result.summary` uses it | `velari_evals/metrics/statistics.py` |
| The example's scores table shows mean, stderr, n and invalid | `examples/ai/harness/core/` |

Tests: `test_result.py` (mean and counts in the JSON and a round trip, the standard error, no standard error below two valid scores, no mean when every score is invalid) and `test_harness.py` read `result.summary`; `tests/evals/metrics/test_statistics.py` has 10 new tests for `calc_column_stats` (16 cases), checked against the standard library, pandas and the notebook's old code. The example's 0.17 standard error was checked by hand.

Decisions: `summary` replaces `scores` instead of sitting beside it, so there is one place for scorer results; the statistics are one shared function in `velari_core`, because the notebook and the harness computed the same ones separately; the run spec (task, dataset fingerprint, candidate, base seed) is deferred, since nothing reads it until results are saved or compared.

Not in this increment: the run spec, metrics and reducers (pass@k, grouped summaries), and a standard error for repeated trials of one example (the formula assumes independent trials, which holds with one trial per example).

A breaking change worth knowing: `result.scores[name]` is `result.summary[name].mean`.

Notebook note: `examples/ai/evals/evals.ipynb` computes the same statistics by hand; moving its cells 3, 4 and 6 onto `calc_column_stats` is a later step (the `examples/ai/evals/` folder is untracked and its cells are not part of this change). The interval there is computed from rounded values, so it differs by 0.01 in two places from the unrounded one here (B_cot `ci_high` 79.87, C_fewshot `ci_low` 77.24).

### Increment 14: Environment wired in

`Environment` existed but nothing read it, so no trial had a derived seed and a record could not say which one it ran under. Now the harness holds an environment and the runner records each trial's seed.

| Change | Where |
|---|---|
| `Runner(environment=None)` keeps `environment or Environment()` and, per trial, records `seed_for(example.uid)` (the example's index when it has no uid) | `execution/runner.py` |
| `TrialRecord.seed: int`: the derived seed of the trial | `schemas/response/record.py` |
| `Harness(..., environment=None)` and `for_task(..., environment=None)`; read-only `environment` property; `run()` passes it to the `Runner` | `execution/harness.py` |
| The example sets seed 42 (also as NumPy's seed), passes an `Environment` to the harness and shows each trial's seed | `examples/ai/harness/core/` |

Tests: `test_runner.py` (seed equals `seed_for(uid)`; same environment, same seeds; a different base seed changes them; the index fallback; the default is seed 42), `test_harness.py` (the harness's environment reaches every record), and the two hand-built `TrialRecord`s gain a `seed`.

Decisions: the `Harness` holds the environment (not the `Task`, which says what is measured, and not `HarnessConfig`, which must not carry a second seed); the seed is recorded but not handed to the candidate, which waited for `TrialContext` (done in increment 17); the `Result` reports no base seed until the run spec exists.

Not in this increment: handing the seed to a candidate (done in increment 17), limits, `ErrorPolicy` and `RetryPolicy`, repeated trials (the trial number stays 0), and a base seed on the `Result`.

A breaking change worth knowing: `TrialRecord` requires `seed`, so a record built by hand needs one.

### Increment 13: Dataset

A run could not say which data it used, and an example had no uid, so a trial was known only by its index. A `Dataset` gives the examples stable uids and the collection a `fingerprint`.

| Change | Where |
|---|---|
| `Dataset(name, examples)`: an immutable ordered collection; an example with no `uid` gets a hash of its input and reference; an empty name, no examples or duplicate uids raise `ValueError`; `fingerprint` hashes every uid, input and reference in order | `schemas/dataset.py` |
| `Example` gains an optional `uid` (last, so `Example(input, reference)` still works) | `schemas/dataset.py` |
| `Example` and `Task` move into `schemas/dataset.py`; `schemas/request/task.py` is removed; `Task(name, dataset, version)` takes a `Dataset` | `schemas/dataset.py` |
| `record.py`, `runner.py` and `harness.py` import them from there; `Harness` runs `task.dataset` | `execution/`, `schemas/response/record.py` |

Tests: `test_dataset.py` (uids, validation, fingerprint, `Task`; the old `test_task.py` moved into it). The harness test helper gives its examples explicit uids, since two identical inputs without uids now raise. The example builds a `Dataset` from the CSV with the `id` column as each uid and prints the fingerprint in its third table.

Not in this increment: filtering and slicing, loaders such as `from_frame`, storing the fingerprint in the `Result` (it needs the run spec), and `ExampleView`.

A breaking change worth knowing: `Task(name, examples)` is `Task(name, Dataset(name, examples))`, and `Example` and `Task` are imported from `velari_harness.core.schemas.dataset`.

### Increment 12: Score and Example

A score was a bare `float`, so a scorer had nowhere to say why or to attach more. A `Score` gives it a structure that can grow. In the same increment `Case` became `Example` (the word Inspect AI, HELM, Phoenix and LangSmith use for one record) and moved into `record.py`.

| Change | Where |
|---|---|
| `Score(value, passed, label, explanation, failure, metadata)`: `value` is `None` when the scorer could not judge (not a zero); `explanation` is a placeholder for an LLM judge's reasoning; `failure` is a `Failure` set when the scorer raised; `metadata` is open | `schemas/response/record.py` |
| `TrialRecord.scores: Dict[str, Score]`; a scorer may return a number, a bool or a `Score`, and `Harness._scores` wraps a plain return and gives a raising scorer `Score(failure=Failure.of(exc))` | `schemas/response/record.py`, `execution/harness.py` |
| `Case` is now `Example`, defined in `record.py`; `schemas/request/case.py` is removed | `schemas/response/record.py` |
| `Task(name, examples, version)`, `Runner.run(candidate, examples)`, `TrialRecord.example` | `schemas/request/task.py`, `execution/runner.py`, `schemas/response/record.py` |

Tests: `test_harness.py` (a returned `Score` is kept with its explanation and metadata, a bool sets `passed`, a raising scorer gives a `Score` with its failure), `test_record.py` (a score with metadata round-trips through JSON), and the existing tests follow the new names. The example's `email_match` returns a `Score` with a label and metadata.

Not in this increment: a result summary with standard error and counts of valid and invalid scores, and scorers that receive the whole `Output` or the example's input.

A breaking change worth knowing: `record.scores[name]` is a `Score`, so the number is `.value`; `Case`, `cases` and `record.case` are `Example`, `examples` and `record.example`.

### Increment 11: Output

A candidate could only return a bare value, so there was nowhere to report how it was produced. An `Output` carries the value with its usage and files.

| Change | Where |
|---|---|
| `Output(value, usage, artifacts)`: a pydantic model a candidate may return; plain returns still work | `schemas/response/record.py` |
| `Outcome.output` is an `Optional[Output]` (`None` for a failed trial); the Runner keeps a returned `Output` and wraps a plain return | `schemas/response/record.py`, `execution/runner.py` |
| `Harness.score` passes scorers the plain value (`output.value`), so scorer functions are unchanged | `execution/harness.py` |
| `Result.usage`: a computed total of each usage key across the trials (to revisit: nothing reads it yet) | `schemas/response/result.py` |

Tests: new runner tests (a returned `Output` is kept, a plain return is wrapped) and a `Result.usage` test.

Not in this increment: validating the value against a schema, converting non-JSON outputs for saving, structured scores and a result summary; artifacts are recorded, not copied.

A breaking change worth knowing: `record.outcome.output` is now an `Output`, so the value is `record.outcome.output.value`.

### Increment 10: Case

> **Renamed in increment 12, moved in 13:** `Case` is now `Example`, and `Example` and `Task` live in `schemas/dataset.py`; the files `schemas/request/case.py` and `schemas/request/task.py` are gone.

A task kept `inputs` and `references` as two sequences that had to match by position, so a length check lived in `Task` and a strict `zip` in `Harness.score`. A case carries both.

| Change | Where |
|---|---|
| `Case(input, reference=None)`: a frozen dataclass; the candidate sees only `input` | `schemas/request/case.py` |
| `Task(name, cases, version)`: `inputs` and `references` and their length check are gone | `schemas/request/task.py` |
| `Runner.run(candidate, cases)` passes only `case.input` to the candidate and puts the case on the record | `execution/runner.py` |
| `TrialRecord.case` replaces `TrialRecord.input`, so the reference travels with the record | `schemas/response/record.py` |
| `Harness.score` reads `record.case.reference` (no zip, no task lookup); with scorers, every case must have a reference | `execution/harness.py` |

Tests: `test_task.py`, `test_runner.py`, `test_harness.py`, `test_result.py` and `test_record.py` follow the new shapes; one new test checks the candidate never receives a reference, one that a case missing its reference is rejected when scorers are given.

Not in this increment: case ids, files, metadata, a `Dataset`.

A breaking change worth knowing: `Task(name, inputs, references)` is now `Task(name, [Case(input, reference), ...])`, and `record.input` is `record.case.input`.

## Modules

The tree below is the planned kernel. Not built yet: `protocols/sandbox.py`, `protocols/scorer.py`, `results/`, `execution/limits.py`, `execution/sandbox.py` and `registry/`.

One folder per concern, matching how the rest of the repo is organised (`velari_ai/ai/{agents,evals,schemas,...}`). Subfolders have no `__init__.py`; import from the defining module.

```
velari_harness/core/
├── errors.py         # TrialError: raised by a candidate to declare why its trial failed
├── schemas/          # plain data, no behavior
│   ├── types.py          # StrEnums: Status (SUCCESS, ERROR; TIMEOUT planned); ReasonCode moved to velari_evals/schemas/score.py
│   ├── dataset.py        # Example, Dataset, Task (increments 4, 10, 13); ExampleView planned
│   ├── skill.py          # Skill, SkillValidator, SkillRegistry (increment 16)
│   ├── request/          # what a run is run under
│   │   └── environment.py    # Environment: seed, limits, failure policy, lazy Experiment (increment 5: seed)
│   └── response/         # what a run produces
│       ├── result.py         # Result: what one run returned (increment 1)
│       ├── record.py         # TrialRecord (increment 3), Output (11), Event (17); Score (12) and Failure moved to velari_evals/schemas/score.py
│       ├── output.py         # Output: value, artifacts, usage, latency (today in record.py; may split out later)
│       └── score.py          # Score: value, passed, valid, error (superseded: Score lives in velari_evals/schemas/score.py)
├── protocols/        # extension points that users and later layers implement
│   ├── candidate.py        # Candidate protocol, TrialContext, CallableCandidate
│   ├── sandbox.py        # Sandbox protocol
│   └── scorer.py         # Scorer protocol
├── results/          # behavior over results; added when it exists (not yet created)
│   ├── metrics.py        # Metric and trial reducers
│   └── store.py          # save()/load()
├── execution/        # running things, and the config that builds them
│   ├── config.py         # HarnessConfig (increment 1)
│   ├── limits.py         # time limit, error budget, ErrorPolicy, RetryPolicy
│   ├── sandbox.py        # LocalSandbox: per-trial working directory
│   ├── runner.py         # Runner: runs a candidate over examples, one TrialRecord per example
│   └── harness.py        # Harness: the container (Task + Candidate + scorers) that chains run, score and package
└── registry/         # naming and construction
    ├── registry.py       # reused from velari_data.registry (Registry, RecordRegistry); not defined here
    ├── registries.py     # the named instances: tasks, candidates, scorers, harnesses
    └── build.py          # from_config(cfg, **overrides), lazy runtime import
```

### Component definitions

The definition, core example, applied example and status of each component (Example, Candidate, Scorer, Task, Environment, Runner, Harness and the rest) are in the [glossary](../../glossary.md#component-glossary). This document covers how they are built: the folders, the build order, the design rules and the tests.

### Sources

Where each idea comes from, and what the detailed read of each added:

- **Inspect AI**: `Task`, `Sample`, the solver and scorer split, the model chosen at run time, limits, a re-readable eval log, per-sample cleanup that runs even after an exception (`Candidate.teardown`).
- **lm-evaluation-harness**: declarative named tasks, a pluggable model interface, `--predict_only` (run without scoring, `score=False`).
- **openai/evals**: the completion-function candidate, a fresh solver per sample, per-sample seeded RNG, append-only events. Its index-based sample ids change when a dataset changes (content-hash ids here), and the base class has no per-sample error guard (the error policy here).
- **HELM**: task x candidate x metric runs, request states that hold everything a metric needs (re-scoring from records). Its README says it is in maintenance mode since June 2026, so it is a design reference only.
- **MLflow GenAI evaluation**: dataset, predict function, scorers, traces, and scorer errors stored as errors rather than scores (`Score.valid`).
- **Harbor**: separate agent, environment, verifier and dataset; the trial lifecycle with teardown always; per-exception error policy (retry, graded, reward valid); `regrade` on recorded artifacts; a verifier that does not see the agent's filesystem (the Sandbox seam and scorers that never touch it).
- **MLE-bench, DSBench**: hidden test labels held by the grader, a prepare step that splits public data, file submissions as output, 3+ seeds reported as mean +/- SEM.
- **AIDE ML**: an agent is a candidate that iterates internally, with a journal and token receipts (events and usage on the record).
- **DSAgentBench**: output files collected after the run and then scored deterministically; the continuous score kept apart from the pass threshold; the limits used are recorded.
- `ModelDriver.from_config` in `velari_ai`: the config build pattern.

### Dependency direction

One way, left to right, so there are no import cycles:

`schemas` <- `protocols` <- `results` <- `execution` <- `registry`

A folder imports only from folders to its left. Imports across folders are relative (`from ..schemas.dataset import Example`).

- `Harness` lives in `execution/` with its `HarnessConfig`: `Harness.run()` calls the `Runner`, which produces results, so it comes after `schemas`, `protocols` and `results`.
- There is no `definition/` folder. `Environment` sits alone in `schemas/request/` (the conditions a run is run under, next to `dataset.py`, which holds what it is given), and `HarnessConfig` sits beside `Harness` in `execution/` (a config belongs to what it configures).
- `Output` and `Score` are data, so they sit in `schemas/`; `protocols/` only describes behavior.
- `protocols/` is its own folder because it is the public contract for stages 3 and 4 and for third parties. Later layers implement `protocols/` and import `schemas/`; they do not reach into `execution/` internals.

## Design rules

- **Candidate is separate from Task.** The same task runs against several candidates. That is how baselines and variants are compared (the `variant_id` in `01-variants.csv`). The Task never imports or names a candidate.
- **Everything observable is recorded per trial**: output, usage, latency, seed, status, error, events. `Result.rescore()` recomputes scores from the records without calling the candidate again, so a new scorer never costs another run.
- **Determinism is explicit.** The environment hands each trial a seed derived from `(env.seed, case id, trial)`. The core never seeds or reads global RNG state.
- **Failures are data.** A trial that raises becomes a record with its status and the error text, classified by the error policy. `fail_fast` stops the run on the first error; `max_error_ratio` stops it when too many trials failed. The `Result.status` says which, so a partial run is never mistaken for a full one.
- **Limits are checked by the runner**, not trusted to the candidate: a wall-clock limit per trial and a total error budget. Token limits arrive with the evaluation category, which knows what usage looks like.
- **Steps prepare examples, they are not the harness.** `Task.steps` is the one place the pipeline idea (Kedro, ZenML) appears: ordered functions that turn raw data into cases. They run once, before any trial.
- **Tracking is lazy and opt-in.** `Experiment()` seeds Python's `random` and NumPy's global RNG with seed 42 and reads `.env`, and `Experiment.create(name, tags)` creates the output directory. The environment builds one only when tracking is enabled, so a default run touches neither.
- **`from_config` mirrors `ModelDriver.from_config`** (`velari_ai/integrations/sklearn/driver.py`): `from_config(cls, cfg: Optional[DictConfig], **overrides) -> Self`, where `None` means defaults and explicit overrides win. It calls `ConfigOmegaConf().resolve()` first. A missing Hydra file yields `None` from `read_hydra`, which the build path turns into a `ValueError`, as `Experiment.create` does.
- **Registry** is the existing `velari_data.registry.Registry`, reused rather than redefined as a harness `Registry[T]`. It is a contract (`get` and `list`) with `has`, `in`, `len`, iteration and `to_dataframe()`; the harness adds `RecordRegistry` (named records as a table) in `velari-data` and `SkillRegistry` in `schemas/skill.py`. `_AdapterRegistry` in `velari_ai` stays separate: it is private and built around provider and model resolution.
- **The candidate never sees the reference.** The runner passes a `ExampleView`; `target` and `grader_files` reach only the scorer. This is what makes hidden-label tasks (MLE-bench, DSBench) possible.
- **Artifacts are collected, then scored.** After `run`, the runner copies the candidate's declared artifacts into the trial directory. Scorers read those copies and never touch the live sandbox, so scoring can happen later, elsewhere, or again.
- **Invalid is not zero.** A score that could not be computed is marked invalid and excluded from metrics; the Task says whether a missing or invalid trial counts as `exclude` or `zero`. A pass threshold is kept apart from the continuous value.
- **Errors are classified, not just caught.** The `ErrorPolicy` decides per exception type whether to retry, whether the trial is scored and whether its score is valid. `Status` distinguishes `OK`, `ERROR` and `TIMEOUT`.
- **A result says what produced it.** The spec holds the resolved config, the task version, the dataset fingerprint, the candidate name and the limits actually applied. Example ids are content hashes unless given.
- **Teardown always runs.** `Candidate.teardown` and the sandbox `stop` run after a failed `run`, so a failed trial cannot leave state behind.
- **Runtimes that need an extra are imported lazily** by the registry, with an error naming the extra (stage 1 convention). The kernel itself needs none.

### Skills

A skill (see **Skill** in the [glossary](../../glossary.md#component-glossary)) is a directory with a `SKILL.md`, loaded in three levels: name and description always, the body when the skill is triggered, bundled files as needed. The description is the only trigger signal.

- **The core loads, the candidate triggers.** The core gets a `Skill` type that parses and validates the frontmatter and a catalog on `RecordRegistry` (increment 16), plus name-and-description text a candidate's prompt can include. Which skill is used, and when, is decided inside the candidate; the harness only observes it, through a `skill_triggered` event from `TrialContext` (planned, increment 17).
- **Skills belong to the candidate.** Whether an agent has a skill is what you vary ("with and without", or one skill against another), so it is part of how a candidate is built, not of the `Environment` (held fixed) or the `Task` (what is measured).
- **Skill-trigger evaluation runs on the core as it is** (`examples/ai/harness/skills/`): an `Example` whose `input` is a request and whose `reference` is the expected skill name (or `None`), a candidate that returns the skill it would trigger from the descriptions, and `exact_match` as the scorer.
- **Security.** The core parses a skill and never runs its scripts. Scripts run only inside a `Sandbox`, and skills from outside the repository are untrusted.
- **Stage 3, not core:** an agent adapter that exposes the catalog to an agent, trigger scorers (did the expected skill fire; precision and recall), and an LLM judge that uses a skill as its rubric.
- **Sources:** Anthropic's [Agent Skills overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview), the [specification](https://agentskills.io/specification) and [integration guide](https://agentskills.io/integrate-skills) (all read 2026-11-17), the `skills-ref` source, and this repository's skill template, `_build/agent-skills/templates/skill-name/SKILL.md`.

## Deliberately not in stage 2

The detailed read of the references turned up more than stage 2 should carry. These are deferred, not rejected:

| Finding | Source | Lands in |
|---|---|---|
| Run groups (`Job`: datasets x candidates x attempts) and a `ResultSet` for comparing variants | Harbor, HELM, MLE-bench | stage 2b or stage 3 |
| Incremental, append-only store and resume of an interrupted run | Harbor, `oaievalset` | stage 2b |
| Mergeable statistics and grouped summaries (per split, micro or macro) | HELM, lm-eval, MLE-bench | stage 2b |
| Paired comparison with confidence intervals and tests | MLflow `compare_evaluations` (experimental) | stage 3 |
| Concurrent trials (a thread pool) and async | Harbor (4 trials), openai/evals (10 threads) | stage 3 |
| Trajectory interchange format | Harbor ATIF | stage 3 |
| LLM-judge pinning and validation against human labels | AIDE, DSAgentBench, openai/evals, MLflow | stage 3 |
| Container and cloud sandboxes, GPU and network policy, secret stripping | MLE-bench, Harbor | stage 6 (L3) |
| Observation modality for computer-use agents | DSAgentBench | after stage 3 |
| Agent adapter that exposes a skill catalog, and trigger scorers (did the expected skill fire) | Anthropic Agent Skills | stage 3 |
| Running a skill's bundled scripts | Anthropic Agent Skills (security notes) | with the `Sandbox`; container isolation in stage 6 (L3) |

## Style

- Core schemas are pydantic models in the style of the `velari_ai` schemas: aligned fields with `Field(description=...)`. `HarnessConfig` is a dataclass because it is an OmegaConf config. Other dataclasses use `field()` and aligned annotations (`dev_guides.md`). Enums are `StrEnum` with `auto()` and right-aligned `=` columns across the file.
- Plain classes inherit from `object`. `Candidate` and `Scorer` are `typing.Protocol`s (a meaningful base, so exempt); `Registry` and `RecordRegistry` come from `velari_data` (an abstract base, so exempt).
- `from __future__ import annotations` is the first line of any file whose classmethods return their own class or `Self`.
- Imports follow the aligned-column and relative-import rules in `import_guides.md`. No `TYPE_CHECKING`.
- Google-style docstrings with a realistic `Examples:` that shows the setup flow (build a task, a candidate, run, read the summary). Vary scenarios across modules.

## Before writing code

Read `velari_core/core/experiment.py` (`Experiment`, `ConfigOmegaConf`), `velari_ai/integrations/sklearn/driver.py` (`ModelDriver.from_config`), `velari_core/core/io/partition/hydra.py` (`read_hydra`), and the shape of `examples/ai/evals/data/01-scores.csv`. Settle the open questions in plan.md (sync vs async, dataclasses vs pydantic, `core/` vs `base/`, duplicate registration) before the first file.

## Tests (`tests/harness/core/`)

High-signal only, per `test_guides.md`. Small local fakes, no `unittest.mock`. Test files mirror the source folders: `tests/harness/core/{schemas,protocols,results,execution,registry}/test_<module>.py` (`schemas/request/` and `schemas/response/` have their own subfolders; `test_dataset.py` sits directly in `schemas/`). Pytest runs with `--import-mode=importlib`, so repeated basenames such as `test_registry.py` do not collide.

- The runner scores every case x trial, in order, and each trial gets its own derived seed.
- A candidate that raises produces an error record, not an exception; `fail_fast` stops on the first error and `max_error_ratio` stops the run, with the status saying so.
- One `Task` run against two fake candidates gives two independent results.
- `Result.to_frame()` returns one row per scored trial with the `01-scores.csv` columns that apply; `summary()` reduces trials per scorer.
- `rescore()` with a different scorer gives new scores and the candidate's call count does not change.
- `save()` then `load()` round-trips inside `tmp_path`, and nothing is written elsewhere.
- With tracking off, no `Experiment` is built and no directory is created.
- Registry: tested in `velari-data` (`tests/data/test_registry.py`); the skill registry is tested in `tests/harness/core/schemas/test_skill.py`.
- Config build: an OmegaConf config produces the expected harness, and `None` uses defaults.
- A candidate cannot read `target` or `grader_files`: the `ExampleView` it receives has neither.
- A file the candidate declares as an artifact is present in the trial directory when the scorer runs.
- An invalid score is left out of `summary()`; with the `zero` policy it counts as 0.
- A `TimeoutError` is recorded as `TIMEOUT` and a retryable error is retried per policy, while a plain error is recorded once as `ERROR`.
- `teardown` runs after a `run` that raises.
- `score=False` yields records without scores; `rescore` fills them in and the candidate's call count does not change.
- Changing one example input changes `Dataset.fingerprint`; the same examples in the same order give the same fingerprint.

## Verification

- Targeted tests, then the full suite, with only pre-existing failures.
- Run a toy harness for real (a fake candidate, two scorers, three trials) and compare the printed summary to the docstring `Examples:`.
- Typecheck and lint clean; `core/` imports nothing from `velari_ai` or scikit-learn (grep).
- Remove any scratch output created during verification.

## Exit criteria

A toy harness defined entirely in a test runs from an OmegaConf config through the registry and returns a `Result` whose table and summary match the documented shape, with trials recorded, re-scorable, and no files written outside `tmp_path`. A fake candidate cannot see hidden labels, produces an artifact that a scorer grades, and a failed trial is classified and does not leave state behind.
