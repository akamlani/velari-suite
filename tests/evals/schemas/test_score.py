"""Tests for velari_evals.schemas.score."""
import pytest


def test_failure_of_keeps_reason_code_carried_by_the_exception():
    from velari_evals.schemas.score import Failure, ReasonCode
    class JudgeError(Exception):
        reason_code = ReasonCode.UNAVAILABLE
    assert Failure.of(JudgeError("judge offline")).reason_code == ReasonCode.UNAVAILABLE


@pytest.mark.parametrize("exc, expected", [
    (TimeoutError("slow"),   "timeout"),
    (FileNotFoundError("x"), "not_found"),
    (ValueError("bad"),      "invalid_input"),
    (RuntimeError("boom"),   "unexpected"),
])
def test_failure_of_maps_exception_types_to_reason_codes(exc, expected):
    from velari_evals.schemas.score import Failure
    assert Failure.of(exc).reason_code == expected


class _ProviderError(Exception):
    def __init__(self, status_code=None):
        super().__init__("provider call failed")
        self.status_code = status_code


class APITimeoutError(Exception):
    pass


@pytest.mark.parametrize("exc, expected", [
    (_ProviderError(429),            "rate_limited"),
    (_ProviderError(503),            "unavailable"),
    (_ProviderError(529),            "unavailable"),
    (_ProviderError(404),            "unexpected"),
    (APITimeoutError("no response"), "timeout"),
])
def test_failure_of_classifies_provider_errors_by_status_code_and_name(exc, expected):
    from velari_evals.schemas.score import Failure
    assert Failure.of(exc).reason_code == expected


def test_failure_of_classifies_real_sdk_rate_limits_as_rate_limited():
    import anthropic
    import httpx
    import openai
    from velari_evals.schemas.score import Failure, ReasonCode
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.example.com/v1/chat"))
    for sdk in (openai, anthropic):
        assert Failure.of(sdk.RateLimitError("slow down", response=response, body=None)).reason_code == ReasonCode.RATE_LIMITED


def test_failure_of_records_num_attempts_and_keeps_the_cause():
    from velari_evals.schemas.score import Failure, ReasonCode
    failure = Failure.of(_ProviderError(429), num_attempts=3)
    assert (failure.reason_code, failure.num_attempts) == (ReasonCode.RATE_LIMITED, 3)


def test_failure_of_without_num_attempts_leaves_it_unset():
    from velari_evals.schemas.score import Failure
    assert Failure.of(ValueError("bad")).num_attempts is None


def test_score_without_value_is_not_a_zero():
    from velari_evals.schemas.score import Failure, Score
    assert Score(failure=Failure.of(ValueError("bad"))).value is None


def test_score_saved_without_a_judge_loads_with_none():
    from velari_evals.schemas.score import Score
    assert Score.model_validate_json('{"value": 1.0, "metadata": {}}').judge is None
