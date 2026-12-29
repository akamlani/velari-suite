from enum     import StrEnum, auto
from typing   import Any, Dict, List, Optional
from pydantic import BaseModel, Field
# package modules
from .score   import JudgeInfo, Score


class Verdict(StrEnum):
    """A reviewer's overall judgment of a draft or result; used as a `Score.label` value."""
    SUFFICIENT      = auto()
    NEEDS_REVISION  = auto()


class PolicyCompliance(StrEnum):
    """Whether a draft or result meets a policy; used as a `Score.label` value."""
    COMPLIANT       = auto()
    NONCOMPLIANT    = auto()


class RelevanceType(StrEnum):
    """Whether retrieved text helps answer the query; used as a `Score.label` value."""
    RELEVANT        = auto()
    IRRELEVANT      = auto()


class CorrectnessType(StrEnum):
    """Whether an answer is right; used as a `Score.label` value."""
    CORRECT         = auto()
    INCORRECT       = auto()


class AnswerCorrectnessGrade(BaseModel):
    """Whether an answer is correct."""
    reasoning: str  = Field(description="Brief explanation of the correctness assessment")
    correct:   bool = Field(description="True if the answer is correct; False if it is wrong or unsupported.")

    def to_score(self, judge: Optional[JudgeInfo] = None, metadata: Optional[Dict[str, Any]] = None) -> Score:
        """Convert to a `Score`: `value` is 1.0 or 0.0, and `reasoning` becomes `explanation`.

        Args:
            judge (Optional[JudgeInfo]): Which LLM judge produced this grade; recorded on the score.
            metadata (Optional[Dict[str, Any]]): Anything else to record on the score; defaults to none.

        Returns:
            Score: `value`, `passed`, `label` and `explanation` set, with no `failure`.

        Examples:
            >>> grade = AnswerCorrectnessGrade(reasoning="Matches the 30-day refund policy.", correct=True)
            >>> grade.to_score(judge=JudgeInfo(model="gpt-5")).label
            'correct'
        """
        label = CorrectnessType.CORRECT if self.correct else CorrectnessType.INCORRECT
        return Score(value=float(self.correct), passed=self.correct, label=label, explanation=self.reasoning, judge=judge, metadata=metadata or {})


class ContextRelevanceGrade(BaseModel):
    """Whether a single retrieved candidate is relevant enough to help answer the query."""
    reasoning: str  = Field(description="The reasoning behind whether the retrieved context is relevant to the query.")
    relevant:  bool = Field(
        description="True if the context contains information that would help answer the query; "
        "False if it is off-topic or would not contribute to an answer."
    )

    def to_score(self, judge: Optional[JudgeInfo] = None, metadata: Optional[Dict[str, Any]] = None) -> Score:
        """Convert to a `Score`: `value` is 1.0 or 0.0, and `reasoning` becomes `explanation`.

        Args:
            judge (Optional[JudgeInfo]): Which LLM judge produced this grade; recorded on the score.
            metadata (Optional[Dict[str, Any]]): Anything else to record on the score; defaults to none.

        Returns:
            Score: `value`, `passed`, `label` and `explanation` set, with no `failure`.

        Examples:
            >>> grade = ContextRelevanceGrade(reasoning="Covers the 30-day refund window.", relevant=True)
            >>> grade.to_score(judge=JudgeInfo(model="gpt-5")).label
            'relevant'
        """
        label = RelevanceType.RELEVANT if self.relevant else RelevanceType.IRRELEVANT
        return Score(value=float(self.relevant), passed=self.relevant, label=label, explanation=self.reasoning, judge=judge, metadata=metadata or {})


class RubricCriterion(BaseModel):
    """One rubric item the judge checked, such as completeness or clarity."""
    name:      str  = Field(description="The rubric item, such as completeness, clarity, depth or vague words.")
    reasoning: str  = Field(description="Why the draft passes or fails this item.")
    passed:    bool = Field(description="True if the draft meets this item.")


class RubricReviewGrade(BaseModel):
    """A judge's review of a whole draft against a rubric: a result per item, then an overall verdict."""
    reasoning: str                   = Field(description="Brief explanation of the overall verdict.")
    criteria:  List[RubricCriterion] = Field(description="One result per rubric item.")
    verdict:   Verdict               = Field(description="sufficient if the draft can ship as is; needs_revision otherwise.")

    def to_score(self, judge: Optional[JudgeInfo] = None, metadata: Optional[Dict[str, Any]] = None) -> Score:
        """Convert to a `Score`: `value` is the fraction of items passed, and `passed` is whether the verdict is `sufficient`.

        Args:
            judge (Optional[JudgeInfo]): Which LLM judge produced this grade; recorded on the score.
            metadata (Optional[Dict[str, Any]]): Anything else to record on the score; each item's result is added under `criteria`.

        Returns:
            Score: `value`, `passed`, `label` and `explanation` set, with no `failure`; with no criteria, `value` is 0.0 and `explanation` says so.

        Examples:
            >>> grade = RubricReviewGrade(
            ...     reasoning="The analysis lists its assumptions but never says what could go wrong.",
            ...     criteria=[RubricCriterion(name="clarity", reasoning="Each ambiguity names the missing detail.", passed=True),
            ...               RubricCriterion(name="depth", reasoning="No failure modes are discussed.", passed=False)],
            ...     verdict=Verdict.NEEDS_REVISION)
            >>> score = grade.to_score(judge=JudgeInfo(model="gpt-5"))
            >>> score.value, score.label
            (0.5, 'needs_revision')
        """
        value       = sum(c.passed for c in self.criteria) / len(self.criteria) if self.criteria else 0.0
        explanation = self.reasoning if self.criteria else f"{self.reasoning} No rubric criteria were returned, so the score is 0.0."
        return Score(value=value, passed=self.verdict == Verdict.SUFFICIENT, label=self.verdict, explanation=explanation, judge=judge,
                     metadata={**(metadata or {}), "criteria": {c.name: c.passed for c in self.criteria}})
