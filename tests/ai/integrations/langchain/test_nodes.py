"""Tests for velari_ai.integrations.langchain.langgraph.nodes.types."""
import pytest


def test_task_node_rejects_non_mapping_state(monkeypatch):
    from langchain_core.prompts import ChatPromptTemplate
    from langgraph.runtime import Runtime
    from velari_ai.integrations.langchain.langgraph.nodes import types

    monkeypatch.setattr(types, "build_chat_model", lambda config: (config, None))
    node = types.LLMTaskNode(prompt=ChatPromptTemplate.from_template("{query}"), output_field="answer")
    with pytest.raises(TypeError, match="mapping-like"):
        node(["not a mapping"], runtime=Runtime())
