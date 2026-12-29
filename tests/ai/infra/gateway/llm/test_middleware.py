"""Tests for velari_ai.infra.gateway.llm.middleware."""
import logging

import pytest


def _make_response(content="Past performance doesn't guarantee future returns.", tool_calls=None):
    from velari_ai.ai.types import ProviderName
    from velari_ai.ai.schemas.response import PerfMetrics, UsageMetrics
    from velari_ai.infra.gateway.llm.schemas.types import FinishReason, GatewayMessage, Role
    from velari_ai.infra.gateway.llm.schemas.response import GatewayResponse

    return GatewayResponse(
        model=GatewayResponse.Model(provider=ProviderName.OPENAI, model="gpt-4o-mini"),
        metrics=GatewayResponse.Metrics(
            perf=PerfMetrics(latency_sec=0.1),
            usage=UsageMetrics(input_tokens=10, output_tokens=5, total_tokens=15),
        ),
        response=GatewayResponse.Response(
            message=GatewayMessage(role=Role.ASSISTANT, content=content, tool_calls=tool_calls),
            finish_reason=FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP,
        ),
    )


class TestDisclaimerRule:
    def test_after_model_appends_disclaimer_without_mutating_original(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import DisclaimerRule, PolicyMiddleware

        policy = PolicyMiddleware(response_rules=[DisclaimerRule(disclaimer="Not financial advice.")])
        response = _make_response()

        result = policy.after_model(response)

        assert result.response.message.content == "Past performance doesn't guarantee future returns. Not financial advice."
        assert response.response.message.content == "Past performance doesn't guarantee future returns."

    def test_after_model_disclaimer_already_present_passes_through(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import DisclaimerRule, PolicyMiddleware

        policy = PolicyMiddleware(response_rules=[DisclaimerRule(disclaimer="Not financial advice.")])
        response = _make_response(content="Diversify your holdings. Not financial advice.")

        assert policy.after_model(response) is response

    def test_after_model_leaves_empty_tool_call_reply_unchanged(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import DisclaimerRule, PolicyMiddleware

        policy = PolicyMiddleware(response_rules=[DisclaimerRule(disclaimer="Not financial advice.")])
        response = _make_response(content="")

        assert policy.after_model(response) is response

    def test_after_model_block_enforcement_raises_when_disclaimer_missing(self):
        import pytest
        from velari_ai.infra.gateway.llm.middleware.compliance import DisclaimerRule, Enforcement, PolicyMiddleware, PolicyViolationError

        policy = PolicyMiddleware(response_rules=[DisclaimerRule(disclaimer="Not financial advice.", enforcement=Enforcement.BLOCK)])

        with pytest.raises(PolicyViolationError, match="disclaimer missing"):
            policy.after_model(_make_response())


class TestLoggingMiddleware:
    def test_after_model_default_logs_summary_without_content(self, caplog):
        from velari_ai.infra.gateway.llm.middleware.core import LoggingMiddleware

        with caplog.at_level(logging.INFO):
            LoggingMiddleware().after_model(_make_response(content="secret reply"))

        assert "model=gpt-4o-mini" in caplog.text
        assert "tokens=15" in caplog.text
        assert "secret reply" not in caplog.text

    def test_after_model_content_flag_logs_content(self, caplog):
        from velari_ai.infra.gateway.llm.middleware.core import LogField, LoggingMiddleware

        with caplog.at_level(logging.INFO):
            LoggingMiddleware(fields=LogField.CONTENT).after_model(_make_response(content="secret reply"))

        assert "secret reply" in caplog.text

    def test_after_model_only_logs_selected_fields(self, caplog):
        from velari_ai.infra.gateway.llm.middleware.core import LogField, LoggingMiddleware

        with caplog.at_level(logging.INFO):
            LoggingMiddleware(fields=LogField.USAGE).after_model(_make_response())

        assert "tokens=15" in caplog.text
        assert "model=gpt-4o-mini" not in caplog.text

    def test_empty_fields_falls_back_to_default(self, caplog):
        from velari_ai.infra.gateway.llm.middleware.core import LogField, LoggingMiddleware

        with caplog.at_level(logging.INFO):
            LoggingMiddleware(fields=LogField(0)).after_model(_make_response())

        assert "model=gpt-4o-mini" in caplog.text

    def test_after_model_tool_call_arguments_require_tools_and_content(self, caplog):
        from velari_ai.infra.gateway.llm.middleware.core import LogField, LoggingMiddleware
        from velari_ai.infra.gateway.llm.schemas.types import GatewayToolCall

        tool_calls = [GatewayToolCall(id="call_1", name="lookup_account_balance", arguments={"account_id": "ACC-10293"})]

        with caplog.at_level(logging.INFO):
            LoggingMiddleware(fields=LogField.TOOLS).after_model(_make_response(tool_calls=tool_calls))
        assert "lookup_account_balance" in caplog.text
        assert "ACC-10293" not in caplog.text

        caplog.clear()
        with caplog.at_level(logging.INFO):
            LoggingMiddleware(fields=LogField.TOOLS | LogField.CONTENT).after_model(_make_response(tool_calls=tool_calls))
        assert "ACC-10293" in caplog.text

    def test_before_model_content_flag_logs_last_message(self, caplog):
        from velari_ai.infra.gateway.llm.middleware.core import LogField, LoggingMiddleware
        from velari_ai.infra.gateway.llm.schemas.types import GatewayMessage, Role
        from velari_ai.infra.gateway.llm.schemas.requests import GatewayRequest

        request = GatewayRequest(messages=[GatewayMessage(role=Role.USER, content="Summarize tickets for ORG-4471.")])

        with caplog.at_level(logging.INFO):
            result = LoggingMiddleware(fields=LogField.CONTENT).before_model(request)

        assert result is request
        assert "ORG-4471" in caplog.text


def _policy(*rules, side="request", **ruleset_kwargs):
    from velari_ai.infra.gateway.llm.middleware.compliance import PolicyMiddleware, PolicyRuleSet

    ruleset = PolicyRuleSet(name="test-ruleset", rules=list(rules), **ruleset_kwargs)
    return PolicyMiddleware(response_rules=[ruleset]) if side == "response" else PolicyMiddleware(request_rules=[ruleset])


def _user_request(content, **kwargs):
    from velari_ai.infra.gateway.llm.schemas.types import GatewayMessage, Role
    from velari_ai.infra.gateway.llm.schemas.requests import GatewayRequest

    return GatewayRequest(messages=[GatewayMessage(role=Role.USER, content=content)], **kwargs)


class TestPolicyMiddleware:
    def test_before_model_block_rule_raises_with_ruleset_and_rule_name(self):
        import pytest
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyViolationError, TopicDenyRule

        policy = _policy(TopicDenyRule(name="no-stock-picks", patterns=[r"which stock should i buy"]))

        with pytest.raises(PolicyViolationError, match="test-ruleset/no-stock-picks"):
            policy.before_model(_user_request("Which stock should I buy?"))

    def test_before_model_compliant_request_passes_through_unchanged(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import SensitiveDataRule, TopicDenyRule

        policy = _policy(
            TopicDenyRule(name="no-stock-picks", patterns=[r"which stock should i buy"]),
            SensitiveDataRule(name="pii"),
        )
        request = _user_request("What's the balance on ACC-10293?")

        assert policy.before_model(request) is request

    def test_before_model_tool_allowlist_modify_strips_disallowed_tools(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, ToolAllowlistRule

        policy = _policy(ToolAllowlistRule(name="support-tools", allowed={"lookup_account_balance"}, enforcement=Enforcement.MODIFY))
        tools = [{"name": "lookup_account_balance"}, {"type": "function", "function": {"name": "close_account"}}]
        request = _user_request("Close my account.", tools=tools)

        result = policy.before_model(request)

        assert result.tools == [{"name": "lookup_account_balance"}]
        assert request.tools == tools

    def test_before_model_sensitive_data_modify_redacts_without_mutating_original(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, SensitiveDataRule

        policy = _policy(SensitiveDataRule(name="pii", enforcement=Enforcement.MODIFY))
        request = _user_request("My SSN is 123-45-6789, email jo@example.com.")

        result = policy.before_model(request)

        assert result.messages[0].content == "My SSN is [REDACTED:ssn], email [REDACTED:email]."
        assert "123-45-6789" in request.messages[0].content

    def test_before_model_sensitive_data_block_reason_omits_matched_value(self):
        import pytest
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyViolationError, SensitiveDataRule

        policy = _policy(SensitiveDataRule(name="pii"))

        with pytest.raises(PolicyViolationError) as exc_info:
            policy.before_model(_user_request("My SSN is 123-45-6789."))

        assert "ssn" in exc_info.value.reason
        assert "123-45-6789" not in str(exc_info.value)

    def test_sensitive_data_rule_same_instance_redacts_both_request_and_response(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, PolicyMiddleware, SensitiveDataRule

        rule = SensitiveDataRule(name="pii", enforcement=Enforcement.MODIFY)
        policy = PolicyMiddleware(request_rules=[rule], response_rules=[rule])

        redacted_request = policy.before_model(_user_request("My SSN is 123-45-6789."))
        redacted_response = policy.after_model(_make_response(content="Your SSN on file is 123-45-6789."))

        assert redacted_request.messages[0].content == "My SSN is [REDACTED:ssn]."
        assert redacted_response.response.message.content == "Your SSN on file is [REDACTED:ssn]."

    def test_sensitive_data_rule_card_redaction_keeps_following_space(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, SensitiveDataRule

        policy = _policy(SensitiveDataRule(enforcement=Enforcement.MODIFY))
        request = _user_request("Card 4111 1111 1111 1111 was declined.")

        result = policy.before_model(request)

        assert result.messages[0].content == "Card [REDACTED:card] was declined."

    @pytest.mark.parametrize("content", ["Your SSN on file is 123-45-6789.", ""])
    def test_sensitive_data_rule_response_redaction_drops_raw_and_parsed(self, content):
        from pydantic import BaseModel
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, SensitiveDataRule

        class Account(BaseModel):
            ssn: str

        policy = _policy(SensitiveDataRule(enforcement=Enforcement.MODIFY), side="response")
        response = _make_response(content=content)
        response.response.parsed = Account(ssn="123-45-6789")
        response.response.raw = {"content": "123-45-6789"}

        result = policy.after_model(response)

        assert "123-45-6789" not in result.response.message.content
        assert (result.response.parsed, result.response.raw) == (None, None)

    def test_sensitive_data_rule_mask_strategy_keeps_last_characters_visible(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, RedactionStrategy, SensitiveDataRule

        policy = _policy(SensitiveDataRule(enforcement=Enforcement.MODIFY, redaction_strategy=RedactionStrategy.MASK))
        request = _user_request("My SSN is 123-45-6789.")

        result = policy.before_model(request)

        assert result.messages[0].content == "My SSN is *******6789."

    def test_sensitive_data_rule_hash_strategy_replaces_with_deterministic_digest(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, RedactionStrategy, SensitiveDataRule

        policy = _policy(SensitiveDataRule(enforcement=Enforcement.MODIFY, redaction_strategy=RedactionStrategy.HASH))

        first  = policy.before_model(_user_request("My SSN is 123-45-6789.")).messages[0].content
        second = policy.before_model(_user_request("My SSN is 123-45-6789.")).messages[0].content

        assert first == second
        assert "123-45-6789" not in first
        assert first.startswith("My SSN is [HASHED:ssn:")

    def test_before_model_shadow_rule_logs_and_passes_through(self, caplog):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, TopicDenyRule

        policy = _policy(TopicDenyRule(name="no-stock-picks", patterns=[r"which stock should i buy"], enforcement=Enforcement.SHADOW))
        request = _user_request("Which stock should I buy?")

        with caplog.at_level(logging.WARNING):
            result = policy.before_model(request)

        assert result is request
        assert "test-ruleset/no-stock-picks" in caplog.text

    def test_before_model_allow_rule_is_skipped(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, TopicDenyRule

        policy = _policy(TopicDenyRule(name="no-stock-picks", patterns=[r"which stock should i buy"], enforcement=Enforcement.ALLOW))
        request = _user_request("Which stock should I buy?")

        assert policy.before_model(request) is request

    def test_before_model_ruleset_enforcement_overrides_rule_enforcement(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, TopicDenyRule

        policy = _policy(
            TopicDenyRule(name="no-stock-picks", patterns=[r"which stock should i buy"], enforcement=Enforcement.BLOCK),
            enforcement=Enforcement.SHADOW,
        )
        request = _user_request("Which stock should I buy?")

        assert policy.before_model(request) is request

    def test_middleware_runs_request_rules_before_and_response_rules_after(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import DisclaimerRule, PolicyMiddleware, TopicDenyRule

        policy = PolicyMiddleware(
            request_rules=[TopicDenyRule(name="no-stock-picks", patterns=[r"which stock should i buy"])],
            response_rules=[DisclaimerRule(name="not-financial-advice", disclaimer="Not financial advice.")],
        )
        request = _user_request("What's the balance on ACC-10293?")

        assert policy.before_model(request) is request
        assert policy.after_model(_make_response()).response.message.content.endswith("Not financial advice.")

    def test_before_model_unnamed_rule_defaults_name_to_class_name(self):
        import pytest
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyMiddleware, PolicyViolationError, TopicDenyRule

        policy = PolicyMiddleware(request_rules=[TopicDenyRule(patterns=[r"which stock should i buy"])])

        with pytest.raises(PolicyViolationError, match="'TopicDenyRule' violated"):
            policy.before_model(_user_request("Which stock should I buy?"))

    def test_before_model_tag_filter_skips_rules_without_matching_tag(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyMiddleware, TopicDenyRule

        policy = PolicyMiddleware(
            request_rules=[TopicDenyRule(patterns=[r"which stock should i buy"], tags={"finance"})],
            tags={"pii"},
        )
        request = _user_request("Which stock should I buy?")

        assert policy.before_model(request) is request

    def test_before_model_tag_filter_matches_ruleset_tags(self):
        import pytest
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyMiddleware, PolicyRuleSet, PolicyViolationError, SensitiveDataRule

        policy = PolicyMiddleware(
            request_rules=[PolicyRuleSet(name="pii-controls", tags={"pii"}, rules=[SensitiveDataRule()])],
            tags={"pii"},
        )

        with pytest.raises(PolicyViolationError, match="pii-controls/SensitiveDataRule"):
            policy.before_model(_user_request("My SSN is 123-45-6789."))

    def test_from_config_builds_simple_structured_and_ruleset_entries(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, PolicyMiddleware, PolicyRuleSet, SensitiveDataRule

        policy = PolicyMiddleware.from_config({
            "tags": ["pii"],
            "request": [
                {"type": "topic_deny", "patterns": ["guaranteed returns?"]},
                {"type": "sensitive_data", "name": "redact-pii", "tags": ["pii"], "enforcement": "modify"},
            ],
            "response": [
                {"ruleset": "advice-controls", "tags": ["finance"], "rules": [{"type": "disclaimer", "name": "notice", "disclaimer": "Not financial advice."}]},
            ],
        })

        assert policy.constraints["label"].tolist() == ["TopicDenyRule", "redact-pii", "advice-controls/notice"]
        assert policy.tags == {"pii"}
        assert isinstance(policy.request_rules[1], SensitiveDataRule)
        assert (policy.request_rules[1].tags, policy.request_rules[1].enforcement) == ({"pii"}, Enforcement.MODIFY)
        assert isinstance(policy.response_rules[0], PolicyRuleSet)

    @pytest.mark.parametrize("instruction, expected", [
        ("Ask the user to remove account numbers.", ["Ask the user to remove account numbers."]),
        (["Redact the value.", "Notify compliance."], ["Redact the value.", "Notify compliance."]),
        ("", []),
    ])
    def test_rule_instruction_normalizes_to_list(self, instruction, expected):
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyMiddleware, SensitiveDataRule

        rule = SensitiveDataRule(name="redact-pii", description="Masks personal identifiers.", instruction=instruction)
        constraints = PolicyMiddleware(request_rules=[rule]).constraints

        assert constraints["instruction"].tolist() == [expected]
        assert constraints["description"].tolist() == ["Masks personal identifiers."]

    def test_from_config_coerces_redaction_strategy(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyRule, RedactionStrategy, SensitiveDataRule

        rule = PolicyRule.from_config({"type": "sensitive_data", "redaction_strategy": "mask"})

        assert isinstance(rule, SensitiveDataRule)
        assert rule.redaction_strategy == RedactionStrategy.MASK

    def test_from_config_unknown_rule_type_raises_valueerror(self):
        import pytest
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyMiddleware

        with pytest.raises(ValueError):
            PolicyMiddleware.from_config({"request": [{"type": "nonexistent"}]})

    def test_with_enforcement_overrides_by_ruleset_and_rule_name(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, PolicyMiddleware, PolicyRuleSet

        policy = PolicyMiddleware.from_config({
            "request": [
                {"type": "sensitive_data", "name": "redact-pii", "enforcement": "modify"},
                {"ruleset": "advice-controls", "rules": [{"type": "topic_deny", "name": "no-stock-picks", "patterns": ["stock"]}]},
            ],
        })

        result = policy.with_enforcement({"redact-pii": Enforcement.SHADOW, "advice-controls": Enforcement.ALLOW})

        ruleset = result.request_rules[1]
        assert isinstance(ruleset, PolicyRuleSet)
        assert (result.request_rules[0].enforcement, ruleset.enforcement) == (Enforcement.SHADOW, Enforcement.ALLOW)
        assert policy.request_rules[0].enforcement == Enforcement.MODIFY

    def test_with_enforcement_unknown_name_raises_valueerror(self):
        import pytest
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, PolicyMiddleware

        policy = PolicyMiddleware.from_config({"request": [{"type": "topic_deny", "name": "no-stock-picks", "patterns": ["stock"]}]})

        with pytest.raises(ValueError, match="nope"):
            policy.with_enforcement({"nope": Enforcement.SHADOW})

    def test_topic_deny_rule_modify_enforcement_raises_valueerror(self):
        import pytest
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, TopicDenyRule

        with pytest.raises(ValueError):
            TopicDenyRule(name="no-stock-picks", patterns=[r"stock"], enforcement=Enforcement.MODIFY)

    def test_ruleset_modify_enforcement_with_unmodifiable_rule_raises_valueerror(self):
        import pytest
        from velari_ai.infra.gateway.llm.middleware.compliance import Enforcement, PolicyRuleSet, TopicDenyRule

        with pytest.raises(ValueError, match="no-stock-picks"):
            PolicyRuleSet(
                name="advice-controls",
                rules=[TopicDenyRule(name="no-stock-picks", patterns=[r"stock"])],
                enforcement=Enforcement.MODIFY,
            )


class TestPolicyConfig:
    @pytest.mark.parametrize("entry", [
        {"rules": [{"type": "topic_deny", "patterns": ["x"]}]},
        {"request": [{"ruleset": "r", "rule": [{"type": "topic_deny", "patterns": ["x"]}]}]},
    ])
    def test_unknown_list_key_raises_valueerror(self, entry):
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyMiddleware

        with pytest.raises(ValueError, match="Unknown"):
            PolicyMiddleware.from_config(entry)

    def test_from_config_reads_declared_fields_and_keeps_unknown_in_extra(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyConfig

        config = PolicyConfig.from_config({"request": [{"type": "topic_deny", "patterns": ["stock"]}], "tags": ["finance"], "owner": "support-team"})

        assert (config.tags, config.extra) == (["finance"], {"owner": "support-team"})
        assert config.request == [{"type": "topic_deny", "patterns": ["stock"]}]

    def test_merge_appends_overlay_rules_after_base_rules(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyConfig

        base = PolicyConfig(request=[{"type": "sensitive_data", "name": "redact-pii"}], tags=["pii"])
        overlay = PolicyConfig(
            request=[{"type": "topic_deny", "name": "no-refund-promises", "patterns": ["refund"]}],
            response=[{"type": "disclaimer", "name": "notice", "disclaimer": "Not advice."}],
        )

        merged = base.merge(overlay)

        assert [rule["name"] for rule in merged.request] == ["redact-pii", "no-refund-promises"]
        assert [rule["name"] for rule in merged.response] == ["notice"]
        assert merged.tags == ["pii"]

    def test_merge_overlay_tags_win_when_set(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyConfig

        base = PolicyConfig(request=[{"type": "sensitive_data", "name": "redact-pii"}], tags=["pii"])
        overlay = PolicyConfig(tags=["finance"])

        merged = base.merge(overlay)

        assert merged.tags == ["finance"]

    def test_policy_middleware_from_config_accepts_policy_config(self):
        from velari_ai.infra.gateway.llm.middleware.compliance import PolicyConfig, PolicyMiddleware

        config = PolicyConfig(request=[{"type": "sensitive_data", "name": "redact-pii"}], tags=["pii"])

        policy = PolicyMiddleware.from_config(config)

        assert (policy.constraints["label"].tolist(), policy.tags) == (["redact-pii"], {"pii"})
