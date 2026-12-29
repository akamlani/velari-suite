from __future__ import annotations
from    enum         import StrEnum, auto
from    http         import HTTPStatus
from    typing       import Any, ClassVar, Dict, Optional, Type
from    pydantic     import BaseModel, Field


class ReasonCode(StrEnum):
    """Why a trial ended in `ERROR`, by cause and not by use case; see `Failure.REASON_RULES` for the mapping from exceptions."""
    INVALID_INPUT      = auto()
    NOT_FOUND          = auto()
    PERMISSION_DENIED  = auto()
    RATE_LIMITED       = auto()
    RETRIES_EXHAUSTED  = auto()
    TIMEOUT            = auto()
    UNAVAILABLE        = auto()
    UNEXPECTED         = auto()


class Failure(BaseModel):
    """The first failure in a piece of work: the `ExceptionType: message` text, and why it failed."""
    # exception type to reason code, first match wins, so the OSError subclasses come before OSError
    REASON_RULES: ClassVar[Dict[Type[Exception], ReasonCode]] = {
        TimeoutError:       ReasonCode.TIMEOUT,
        PermissionError:    ReasonCode.PERMISSION_DENIED,
        LookupError:        ReasonCode.NOT_FOUND,
        FileNotFoundError:  ReasonCode.NOT_FOUND,
        ConnectionError:    ReasonCode.UNAVAILABLE,
        OSError:            ReasonCode.UNAVAILABLE,
        ValueError:         ReasonCode.INVALID_INPUT,
        TypeError:          ReasonCode.INVALID_INPUT,
    }

    error:        str
    reason_code:  ReasonCode
    num_attempts: Optional[int] = None

    @classmethod
    def of(cls, exc: Exception, num_attempts: Optional[int] = None) -> Failure:
        """Describe `exc` as a `Failure`, classifying why it was raised.

        An exception's own `reason_code` (such as `TrialError`'s) wins, then a provider error's `status_code`, then `REASON_RULES`.

        Args:
            exc (Exception): What a candidate, setup or teardown raised.
            num_attempts (Optional[int]): How many tries were made before giving up, when the caller knows; recorded as given.

        Returns:
            Failure: The `ExceptionType: message` text and the reason code; `UNEXPECTED` when no rule matches.

        Examples:
            >>> try:
            ...     judge.invoke(prompt)
            ... except Exception as exc:    # an OpenAI `RateLimitError` carries `status_code` 429
            ...     failure = Failure.of(exc, num_attempts=3)
            >>> failure.reason_code, failure.num_attempts
            (<ReasonCode.RATE_LIMITED: 'rate_limited'>, 3)
        """
        code        = getattr(exc, "reason_code", None)
        reason_code = code if isinstance(code, ReasonCode) else cls._provider_code(exc) or next(
            (rule for kind, rule in cls.REASON_RULES.items() if isinstance(exc, kind)), ReasonCode.UNEXPECTED)
        return cls(error=f"{type(exc).__name__}: {exc}", reason_code=reason_code, num_attempts=num_attempts)

    @staticmethod
    def _provider_code(exc: Exception) -> Optional[ReasonCode]:
        """Classify an HTTP provider error by its `status_code`, or a timeout by its class name; `None` when neither applies.

        Args:
            exc (Exception): What a provider SDK raised.

        Returns:
            Optional[ReasonCode]: `RATE_LIMITED` for 429, `UNAVAILABLE` for any 5xx, `TIMEOUT` for a class named `*TimeoutError`.
        """
        status = getattr(exc, "status_code", None)
        if status == HTTPStatus.TOO_MANY_REQUESTS:
            return ReasonCode.RATE_LIMITED
        if isinstance(status, int) and status >= HTTPStatus.INTERNAL_SERVER_ERROR:
            return ReasonCode.UNAVAILABLE
        return ReasonCode.TIMEOUT if type(exc).__name__.endswith("TimeoutError") else None


class JudgeInfo(BaseModel):
    """Which LLM judge produced a score, so scores from different judges can be told apart.

    Args:
        model (str): The judge model, such as `gpt-5`.
        provider (Optional[str]): Who serves it, such as `openai` or `anthropic`.
        prompt (Optional[str]): The prompt or rubric name and version, such as `relevance-v2`.
        parameters (Dict[str, Any]): Sampling settings that change the judge, such as `temperature`.
        seed (Optional[int]): The sampling seed, when the provider supports one.

    Examples:
        >>> judge = JudgeInfo(model="gpt-5", provider="openai", prompt="relevance-v2", parameters={"temperature": 0.0})
        >>> ContextRelevanceGrade(reasoning="Covers the 30-day refund window.", relevant=True).to_score(judge=judge).judge.model
        'gpt-5'
    """
    model:       str
    provider:    Optional[str]   = None
    prompt:      Optional[str]   = None
    parameters:  Dict[str, Any]  = Field(default_factory=dict)
    seed:        Optional[int]   = None


class Score(BaseModel):
    """One scorer's verdict on one output; `value` is `None` when the scorer could not judge, which is not a zero.

    Args:
        value (Optional[float]): How good the output is.
        passed (Optional[bool]): Whether it met the scorer's threshold, if it has one.
        label (Optional[str]): A short name for the verdict, such as `match`.
        explanation (Optional[str]): Why the scorer gave this verdict, such as an LLM judge's reasoning.
        failure (Optional[Failure]): Why the scorer could not judge, when it raised.
        judge (Optional[JudgeInfo]): Which LLM judge produced the score; `None` for heuristic scorers.
        metadata (Dict[str, Any]): Anything else to record, such as the scorer's version or per-part metrics.

    Examples:
        A judge's verdict on a retrieved answer, with its reasoning:

        >>> Score(value=0.5, passed=False, label="partial", explanation="cites 1 of 2 sources", judge=JudgeInfo(model="gpt-5", prompt="relevance-v2"))
    """
    value:        Optional[float]      = None # how good it was
    passed:       Optional[bool]       = None # whether it met the scorer's threshold
    label:        Optional[str]        = None # short name for the verdict
    explanation:  Optional[str]        = None # why it got this verdict, such as an LLM judge's reasoning
    failure:      Optional[Failure]    = None # why the scorer could not judge, if it raised
    judge:        Optional[JudgeInfo]  = None # which LLM judge scored it; None for heuristic scorers
    metadata:     Dict[str, Any]       = Field(default_factory=dict)


class ScoreSummary(BaseModel):
    """One scorer's scores over a run: their mean and its standard error, and how many were valid or not.

    Args:
        mean (Optional[float]): Mean value over the scores that have one; `None` when there are none.
        stderr (Optional[float]): Standard error of the mean, the sample standard deviation over `sqrt(n)`; `None` below two values.
        n (int): How many scores have a value.
        invalid (int): How many have none because the scorer could not judge; a failed trial is never scored, so it is in neither count.

    Examples:
        A relevance judge that scored two answers and could not judge a third:

        >>> answers = Dataset("support-answers", [Example("a1", "ref1"), Example("a2", "ref2"), Example("a3", "ref3")])
        >>> grades = {"a1": 0.5, "a2": 1.0, "a3": None}
        >>> def relevance(output, reference):
        ...     return Score(value=grades[output])
        >>> result = Harness.for_task(Task("answer-quality", answers), CallableCandidate(str), scorers=[relevance]).run()
        >>> result.summary["relevance"]
        ScoreSummary(mean=0.75, stderr=0.25, n=2, invalid=1)
    """
    mean:     Optional[float]
    stderr:   Optional[float]
    n:        int
    invalid:  int
