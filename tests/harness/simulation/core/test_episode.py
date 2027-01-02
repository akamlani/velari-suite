"""Tests for velari_harness.simulation.core.episode."""
import dataclasses

import pytest


class TestStepRecord:
    def test_is_immutable(self):
        from velari_harness.simulation.core.episode import StepRecord

        record = StepRecord(action="search SFO-JFK 2026-12-03", observation="Open seats: Flight 318")
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(record, "action", "something else")


class TestEpisodeResult:
    def test_num_steps_counts_trajectory_records(self):
        from velari_harness.simulation.core.episode import EpisodeResult, StepRecord
        from velari_harness.simulation.core.world import Termination

        result = EpisodeResult(
            initial_observation="Booking PNR-7Q3K was cancelled",
            initial_state={"status": "cancelled"},
            final_state={"status": "confirmed"},
            trajectory=(
                StepRecord(action="search SFO-JFK 2026-12-03", observation="Open seats: Flight 318"),
                StepRecord(action="rebook Flight 318", observation="Rebooked on Flight 318"),
            ),
            termination=Termination.TERMINATED,
        )
        assert result.num_steps == 2


class TestRunEpisode:
    @pytest.fixture
    def countdown(self):
        from velari_harness.simulation.core.world import StepResult, World

        class Countdown(World):  # ends once the agent has acted twice
            def reset(self, input, *, seed, workdir):
                self._acts = []
                return f"start {input}"

            def step(self, action):
                self._acts.append(action)
                return StepResult(observation=f"saw {action}", terminated=len(self._acts) == 2)

            def state(self):
                return list(self._acts)

        return Countdown()

    def test_runs_until_world_terminates(self, countdown, tmp_path):
        from velari_harness.core.protocols.candidate import TrialContext
        from velari_harness.simulation.core.episode import run_episode
        from velari_harness.simulation.core.world import Termination

        result = run_episode(countdown, lambda observation: "go", "A", TrialContext(seed=1, workdir=tmp_path))
        assert (result.num_steps, result.termination) == (2, Termination.TERMINATED)

    def test_policy_receives_each_observation_in_turn(self, countdown, tmp_path):
        from velari_harness.core.protocols.candidate import TrialContext
        from velari_harness.simulation.core.episode import run_episode

        seen = []
        run_episode(countdown, lambda observation: seen.append(observation) or "go", "A", TrialContext(seed=1, workdir=tmp_path))
        assert seen == ["start A", "saw go"]

    def test_result_holds_initial_and_final_state(self, countdown, tmp_path):
        from velari_harness.core.protocols.candidate import TrialContext
        from velari_harness.simulation.core.episode import run_episode

        result = run_episode(countdown, lambda observation: "go", "A", TrialContext(seed=1, workdir=tmp_path))
        assert (result.initial_observation, result.initial_state, result.final_state) == ("start A", [], ["go", "go"])

    def test_step_limit_truncates_episode(self, countdown, tmp_path):
        from velari_harness.core.protocols.candidate import TrialContext
        from velari_harness.simulation.core.episode import run_episode
        from velari_harness.simulation.core.world import Termination

        result = run_episode(countdown, lambda observation: "go", "A", TrialContext(seed=1, workdir=tmp_path), max_steps=1)
        assert (result.num_steps, result.termination) == (1, Termination.TRUNCATED)

    def test_closes_world_when_policy_raises(self, countdown, tmp_path, monkeypatch):
        from velari_harness.core.protocols.candidate import TrialContext
        from velari_harness.simulation.core.episode import run_episode

        closed = []
        monkeypatch.setattr(countdown, "close", lambda: closed.append(True))
        with pytest.raises(ZeroDivisionError):
            run_episode(countdown, lambda observation: 1 / 0, "A", TrialContext(seed=1, workdir=tmp_path))
        assert closed == [True]

    def test_reset_receives_trial_seed_and_workdir(self, countdown, tmp_path, monkeypatch):
        from velari_harness.core.protocols.candidate import TrialContext
        from velari_harness.simulation.core.episode import run_episode

        received = {}
        reset = countdown.reset
        monkeypatch.setattr(countdown, "reset", lambda input, **kwargs: received.update(kwargs) or reset(input, **kwargs))
        run_episode(countdown, lambda observation: "go", "A", TrialContext(seed=7, workdir=tmp_path))
        assert received == {"seed": 7, "workdir": tmp_path}

    def test_world_ending_on_last_allowed_step_is_terminated(self, countdown, tmp_path, monkeypatch):
        from velari_harness.core.protocols.candidate import TrialContext
        from velari_harness.simulation.core.episode import run_episode
        from velari_harness.simulation.core.world import Termination

        closed = []
        monkeypatch.setattr(countdown, "close", lambda: closed.append(True))
        result = run_episode(countdown, lambda observation: "go", "A", TrialContext(seed=1, workdir=tmp_path), max_steps=2)
        assert (result.termination, closed) == (Termination.TERMINATED, [True])

    def test_step_limit_below_one_raises_valueerror(self, countdown, tmp_path):
        from velari_harness.core.protocols.candidate import TrialContext
        from velari_harness.simulation.core.episode import run_episode

        with pytest.raises(ValueError):
            run_episode(countdown, lambda observation: "go", "A", TrialContext(seed=1, workdir=tmp_path), max_steps=0)

