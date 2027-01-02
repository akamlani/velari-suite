from    abc          import abstractmethod
from    dataclasses  import dataclass, field
from    enum         import StrEnum, auto
from    pathlib      import Path
from    typing       import Any, Callable, Dict, Protocol


class Termination(StrEnum):
    """Why an episode ended: the world ended it, or an outside stop such as the step limit cut it short.

    A truncated episode is recorded, not raised: a scorer decides what an unfinished episode means.
    The names follow Gymnasium's `terminated` (the task's own end) and `truncated` (an outside stop).

    Examples:
        A rebooking run that hit its step limit before the passenger was rebooked is recorded as truncated, not as a failure:

        >>> Termination.TRUNCATED
        <Termination.TRUNCATED: 'truncated'>
    """
    TERMINATED  = auto()   # the world ended the episode, whether the task succeeded or not
    TRUNCATED   = auto()   # an outside stop, such as `max_steps`, cut the episode before the world ended it


@dataclass(frozen=True)
class StepResult(object):
    """What the world returns after one step: what the agent sees next, and whether the world ended the episode.

    Args:
        observation (Any): What the agent sees next, such as the seats a search found.
        terminated (bool): Whether the world's own rules ended the episode (the task finished or failed); an outside limit is not this.
        info (Dict[str, Any]): Extra diagnostics that are not part of what the agent sees; empty by default.

    Examples:
        A rebooking agent searches for seats after a cancellation and the world does not end the episode:

        >>> StepResult(observation="Open seats: Flight 318 at 14:05, Flight 90 at 16:40", terminated=False)
        StepResult(observation='Open seats: Flight 318 at 14:05, Flight 90 at 16:40', terminated=False, info={})
    """
    observation:  Any
    terminated:   bool
    info:         Dict[str, Any]  = field(default_factory=dict)


class World(Protocol):
    """A simulated world: it builds itself from an example's input, reacts to what an agent does, and says when it has ended the episode.

    The caller owns the order: `reset()` once, then `step()` until a result is `terminated` or the caller stops it, then `close()`, even after an error.
    That includes an error inside `reset()`, so `close()` must cope with a world that was only partly built.
    `step()` is not called again once a result is `terminated`. A world never sees the example's reference, so the expected answer cannot leak into it.
    `state()` returns a snapshot: changing it must not change the world, and later steps must not change it.

    Examples:
        A rebooking desk: a flight was cancelled, the agent searches for seats and rebooks; `state()` returns a copy, so later steps cannot change it:

        >>> class RebookingDesk(World):
        ...     def reset(self, input: Any, *, seed: int, workdir: Path) -> Any:
        ...         self._booking = {"pnr": input, "flight": None, "status": "cancelled"}
        ...         return f"Booking {input}: Flight 212 SFO to JFK was cancelled"
        ...     def step(self, action: Any) -> StepResult:
        ...         if str(action).startswith("rebook "):
        ...             self._booking.update(flight=str(action).removeprefix("rebook "), status="confirmed")
        ...             return StepResult(observation=f"Rebooked on {self._booking['flight']}", terminated=True)
        ...         return StepResult(observation="Open seats: Flight 318 at 14:05, Flight 90 at 16:40", terminated=False)
        ...     def state(self) -> Any:
        ...         return dict(self._booking)
        ...     def close(self) -> None:
        ...         self._booking = None
        >>> world = RebookingDesk()
        >>> world.reset("PNR-7Q3K", seed=0, workdir=Path("/tmp/trial-0"))
        'Booking PNR-7Q3K: Flight 212 SFO to JFK was cancelled'
        >>> world.step("search SFO-JFK 2026-12-03").observation
        'Open seats: Flight 318 at 14:05, Flight 90 at 16:40'
        >>> world.step("rebook Flight 318").terminated
        True
        >>> world.state()
        {'pnr': 'PNR-7Q3K', 'flight': 'Flight 318', 'status': 'confirmed'}
        >>> world.close()
    """
    @abstractmethod
    def reset(self, input: Any, *, seed: int, workdir: Path) -> Any:
        """Build the world for one trial from the example's input and the trial's seed; return what the agent sees first."""

    @abstractmethod
    def step(self, action: Any) -> StepResult:
        """Apply one action by the agent and return what happens next."""

    @abstractmethod
    def state(self) -> Any:
        """Return a snapshot of the world's current state, for a scorer to read."""

    def close(self) -> None:
        """Release what `reset()` acquired (files, connections), even if it failed partway; the default does nothing."""
        return None


# A policy is the agent under test, seen one step at a time: given what it currently sees (the world's last observation),
# it returns what it does next (an action). For example, a rebooking agent maps the seats a search found to the flight it books.
# Any function, bound method or callable object fits; an agent that needs earlier observations keeps its own memory between calls.
Policy = Callable[[Any], Any]
