from __future__ import annotations
import time
from    typing       import Any, Dict, List, Optional
from    pydantic     import BaseModel, Field, computed_field
# velari-evals
from    velari_evals.schemas.score import Failure, Score
# package modules
from    ..dataset    import Example
from    ..types      import Status


class Output(BaseModel):
    """What a candidate returns when it has more to report than a value: the value, and how it was produced.

    Args:
        value (Any): What the candidate produced for the example.
        usage (Dict[str, float]): Counts and costs of producing it, such as tokens or seconds.
        artifacts (Dict[str, str]): Files it wrote, by name to path; recorded, not copied.

    Examples:
        An agent candidate that reports its token usage with the answer:

        >>> Output(value="enterprise", usage={"input_tokens": 812, "output_tokens": 96})
    """
    value:      Any # what the candidate returned
    usage:      Dict[str, float]  = Field(default_factory=dict)
    artifacts:  Dict[str, str]    = Field(default_factory=dict)


class Outcome(BaseModel):
    """How one trial ended: its `output`, or the `failure` of its first failing step, and how long it took.

    `output` is `None` when the work did not complete; a failed teardown still keeps it.
    """
    output:       Optional[Output]   = None
    failure:      Optional[Failure]  = None
    duration_sec: float              = Field(ge=0)

    @computed_field
    @property
    def status(self) -> Status:
        """`SUCCESS`, or `ERROR` when setup, the work or teardown raised."""
        return Status.SUCCESS if self.failure is None else Status.ERROR


class Event(BaseModel):
    """Something a candidate recorded while a trial ran: what happened, its details and when.

    Args:
        name (str): What happened, such as `skill_triggered` or `tool_called`.
        data (Dict[str, Any]): Its details; keep to values that serialize to JSON.
        elapsed_sec (float): Seconds from the start of the trial.
        time (float): When it happened, in seconds since the epoch; defaults to now.

    Examples:
        A support-routing candidate noting which rule decided a ticket:

        >>> Event(name="rule_matched", data={"rule": "refund"}, elapsed_sec=0.004)
    """
    name:         str
    data:         Dict[str, Any]  = Field(default_factory=dict)
    elapsed_sec:  float           = Field(ge=0)
    time:         float           = Field(default_factory=time.time)


class TrialRecord(BaseModel):
    """One trial: the example and its position, how it ended (`outcome`), the `seed` derived for it, and its `scores`.

    `scores` holds each scorer's `Score` by name (its `failure` is set when it raised), and is empty when the trial failed.
    `events` holds what the candidate emitted during the trial, in order.
    """
    index:    int
    example:  Example
    outcome:  Outcome
    seed:     int
    scores:   Dict[str, Score]            = Field(default_factory=dict)
    events:   List[Event]                 = Field(default_factory=list)
