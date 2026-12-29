"""Tests for velari_evals.schemas.grades."""
import pytest


@pytest.mark.parametrize("flag, value, label", [
    (True,  1.0, "relevant"),
    (False, 0.0, "irrelevant"),
])
def test_context_relevance_grade_to_score_maps_the_verdict(flag, value, label):
    from velari_evals.schemas.grades import ContextRelevanceGrade, RelevanceType
    score = ContextRelevanceGrade(reasoning="why", relevant=flag).to_score()
    assert (score.value, score.passed, score.label, score.explanation) == (value, flag, RelevanceType(label), "why")


@pytest.mark.parametrize("flag, value, label", [
    (True,  1.0, "correct"),
    (False, 0.0, "incorrect"),
])
def test_answer_correctness_grade_to_score_maps_the_verdict(flag, value, label):
    from velari_evals.schemas.grades import AnswerCorrectnessGrade, CorrectnessType
    score = AnswerCorrectnessGrade(reasoning="why", correct=flag).to_score()
    assert (score.value, score.passed, score.label, score.explanation) == (value, flag, CorrectnessType(label), "why")


def test_to_score_records_the_judge():
    from velari_evals.schemas.grades import AnswerCorrectnessGrade
    from velari_evals.schemas.score import JudgeInfo
    judge = JudgeInfo(model="gpt-5", provider="openai", prompt="correctness-v1", parameters={"temperature": 0.0})
    assert AnswerCorrectnessGrade(reasoning="why", correct=True).to_score(judge=judge).judge == judge


def test_to_score_passes_metadata_through_and_has_no_failure():
    from velari_evals.schemas.grades import ContextRelevanceGrade
    score = ContextRelevanceGrade(reasoning="why", relevant=True).to_score(metadata={"dataset": "support-faq"})
    assert (score.metadata, score.failure) == ({"dataset": "support-faq"}, None)


def test_grade_schema_lists_only_the_fields_the_judge_fills_in():
    from velari_evals.schemas.grades import AnswerCorrectnessGrade
    assert list(AnswerCorrectnessGrade.model_json_schema()["properties"]) == ["reasoning", "correct"]


def _criteria(*passed):
    from velari_evals.schemas.grades import RubricCriterion
    return [RubricCriterion(name=f"item{i}", reasoning="why", passed=flag) for i, flag in enumerate(passed)]


@pytest.mark.parametrize("verdict, passed", [("sufficient", True), ("needs_revision", False)])
def test_rubric_review_grade_to_score_maps_the_verdict_and_fraction_passed(verdict, passed):
    from velari_evals.schemas.grades import RubricReviewGrade, Verdict
    score = RubricReviewGrade(reasoning="overall", criteria=_criteria(True, True, True, False), verdict=verdict).to_score()
    assert (score.value, score.passed, score.label, score.explanation) == (0.75, passed, Verdict(verdict), "overall")


def test_rubric_review_grade_to_score_merges_metadata_with_each_items_result():
    from velari_evals.schemas.grades import RubricReviewGrade, Verdict
    grade = RubricReviewGrade(reasoning="overall", criteria=_criteria(True, False), verdict=Verdict.NEEDS_REVISION)
    assert grade.to_score(metadata={"dataset": "support-faq"}).metadata == {"dataset": "support-faq", "criteria": {"item0": True, "item1": False}}


def test_rubric_review_grade_without_criteria_scores_zero_and_says_so():
    from velari_evals.schemas.grades import RubricReviewGrade, Verdict
    score = RubricReviewGrade(reasoning="overall", criteria=[], verdict=Verdict.SUFFICIENT).to_score()
    assert (score.value, score.explanation) == (0.0, "overall No rubric criteria were returned, so the score is 0.0.")


def test_rubric_review_grade_schema_lists_only_the_fields_the_judge_fills_in():
    from velari_evals.schemas.grades import RubricReviewGrade
    assert list(RubricReviewGrade.model_json_schema()["properties"]) == ["reasoning", "criteria", "verdict"]
