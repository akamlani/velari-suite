from    dataclasses  import dataclass
from    typing       import Any, List, Tuple
# package modules
from    ...core.protocols.candidate import TrialContext
from    .world import Policy, Termination, World


@dataclass(frozen=True)
class StepRecord(object):
    """One recorded exchange in an episode: what the agent did, and what the world showed it next.

    Args:
        action (Any): What the agent did, such as a reply, a search query or a shell command.
        observation (Any): What the world returned, from the `StepResult` of that action.

    Examples:
        A rebooking agent's first search after a cancellation:

        >>> StepRecord(action="search SFO-JFK 2026-12-03", observation="Open seats: Flight 318 at 14:05, Flight 90 at 16:40")
        StepRecord(action='search SFO-JFK 2026-12-03', observation='Open seats: Flight 318 at 14:05, Flight 90 at 16:40')
    """
    action:       Any
    observation:  Any


@dataclass(frozen=True)
class EpisodeResult(object):
    """The record of one episode: where it started, every step taken, how it ended and where it finished.

    Args:
        initial_observation (Any): What the agent saw first, from `reset()`.
        initial_state (Any): A snapshot of the world after `reset()`; compare it with `final_state` to see what the episode changed.
        final_state (Any): A snapshot after the last step, for a scorer to read.
        trajectory (Tuple[StepRecord, ...]): Each step's action and observation, in order.
        termination (Termination): Whether the world ended the episode or an outside limit cut it short.

    Examples:
        A rebooking episode that ended when the agent rebooked the passenger:

        >>> result = EpisodeResult(
        ...     initial_observation="Booking PNR-7Q3K: Flight 212 SFO to JFK was cancelled",
        ...     initial_state={"pnr": "PNR-7Q3K", "flight": None, "status": "cancelled"},
        ...     final_state={"pnr": "PNR-7Q3K", "flight": "Flight 318", "status": "confirmed"},
        ...     trajectory=(
        ...         StepRecord(action="search SFO-JFK 2026-12-03", observation="Open seats: Flight 318 at 14:05, Flight 90 at 16:40"),
        ...         StepRecord(action="rebook Flight 318", observation="Rebooked on Flight 318"),
        ...     ),
        ...     termination=Termination.TERMINATED,
        ... )
        >>> result.num_steps
        2
        >>> result.final_state["status"]
        'confirmed'
    """
    initial_observation:  Any                     # What the agent saw first, from `reset()`
    initial_state:        Any                     # World snapshot right after `reset()`
    final_state:          Any                     # World snapshot after the last step
    trajectory:           Tuple[StepRecord, ...]  # Every step's action and observation, in order
    termination:          Termination             # Why it ended: the world ended it, or an outside limit cut it short

    @property
    def num_steps(self) -> int:
        """The number of steps taken: the length of the trajectory."""
        return len(self.trajectory)


def run_episode(world: World, policy: Policy, input: Any, ctx: TrialContext, max_steps: int = 50) -> EpisodeResult:
    """Play one episode: reset the world, then let the policy act and the world react until it ends or hits `max_steps`.

    The world is closed afterwards, even if it or the policy raised, and the error still reaches the caller.

    Args:
        world (World): The world to play in.
        policy (Policy): The agent under test; it maps each observation to an action.
        input (Any): The example's input, handed to `world.reset()`.
        ctx (TrialContext): The trial's context; its seed and working directory go to `reset()`.
        max_steps (int): The most steps to take; reaching it ends the episode as `TRUNCATED`.

    Returns:
        EpisodeResult: The first observation, the states before and after, and every step in order.

    Raises:
        ValueError: If `max_steps` is less than 1.

    Examples:
        A rebooking agent that searches once, then rebooks the seat it was shown:

        >>> class RebookingDesk(World):
        ...     def reset(self, input: Any, *, seed: int, workdir: Path) -> Any:
        ...         self._flight = None
        ...         return f"Booking {input}: Flight 212 was cancelled"
        ...     def step(self, action: Any) -> StepResult:
        ...         if action.startswith("rebook "):
        ...             self._flight = action.removeprefix("rebook ")
        ...         return StepResult(observation="Open seats: Flight 318", terminated=self._flight is not None)
        ...     def state(self) -> Any:
        ...         return {"flight": self._flight}
        ...     def close(self) -> None:
        ...         self._flight = None
        >>> policy = lambda observation: "rebook Flight 318" if "Open seats" in observation else "search SFO-JFK"
        >>> ctx    = TrialContext(seed=0, workdir=Path("/tmp/trial-0"))
        >>> result = run_episode(RebookingDesk(), policy, "PNR-7Q3K", ctx)
        >>> result.num_steps
        2
        >>> result.final_state
        {'flight': 'Flight 318'}
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be at least 1, got {max_steps}")
    try:
        # Build the world for this example and trial; what it returns is all the agent knows before it acts.
        observation = world.reset(input, seed=ctx.seed, workdir=ctx.workdir)
        # `observation` is overwritten on every step, so keep the starting point separately.
        initial_observation = observation
        # A snapshot by the `World` contract: a scorer compares it with the final state to see what the episode changed.
        initial_state = world.state()
        trajectory: List[StepRecord] = []
        termination = Termination.TRUNCATED
        for _ in range(max_steps):
            # One step: the policy acts on the latest observation, then the world reacts.
            action = policy(observation)
            step = world.step(action)
            trajectory.append(StepRecord(action=action, observation=step.observation))
            # The world's reply becomes the agent's next input.
            observation = step.observation
            if step.terminated:
                termination = Termination.TERMINATED
                break
        return EpisodeResult(
            initial_observation=initial_observation,
            initial_state=initial_state,
            # Taken after the last step, so it reflects everything the agent changed.
            final_state=world.state(),
            trajectory=tuple(trajectory),
            termination=termination,
        )
    finally:
        world.close()
