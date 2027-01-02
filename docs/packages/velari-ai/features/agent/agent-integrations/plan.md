# Plan: agent integrations (4b)

**Status:** in progress. One PR from branch `agent-integrations`; the owner reviews and merges it.

Below, `langchain/` means `packages/velari-ai/velari_ai/integrations/langchain/`.

## Files in the PR

- `langchain/langgraph/nodes/types.py` (changed): graph node base classes.
- `examples/ai/integrations/langchain/agents/deep_agent.ipynb` (new): deep agent example.
- `examples/_conf/agent/deep_agent.yaml` (new): model, tracing and middleware settings.
- `examples/ai/integrations/langchain/structured.py` (changed): removes one comment.
- `tests/ai/integrations/langchain/test_nodes.py` (new): non-mapping state is rejected.
- `packages/velari-ai/pyproject.toml`, `uv.lock` (changed): declare `langgraph` and `langsmith`.
- `docs/packages/velari-ai/features/agent/agent-integrations/README.md` (new): notebooks and unused files.
- `docs/packages/velari-ai/features/retrieval/retrieval-service/README.md` (changed): drops the entry for the deleted `tasks.py`.
- `docs/packages/velari-ai/features/agent/agent-integrations/plan.md`: this plan.

## Files left out

- `langchain/agents/agent_bound.py`: overlaps `ToolCallingLLM` and is used nowhere; merged into it in Phase 2.
- `examples/ai/integrations/langchain/messaging.ipynb`: editor metadata only.

## Dependencies

- Declared in `velari-ai`, `agents` extra: `deepagents`, `langchain`, `langchain-core`, `langchain-openai`.
- Added in step 2: `langgraph`, `langsmith`.
- Installed versions: deepagents 0.7.44, langchain 1.5.2, langchain-core 1.9.0, langgraph 1.2.25, langsmith 0.16.7.
- Repo code: `langchain/utils.py` (`build_chat_model`), `velari_ai/ai/types.py` (`ModelConfig`), `velari_core` `Filesystem`, `examples/imports_common.py`.
- To run the notebook: an OpenAI API key, and a LangSmith key while tracing is enabled.

## Steps

1. `types.py` (done): keep LangGraph's `StateT`, check `state` is a mapping before each `**state`, and comment out the unused imports. Test: `tests/ai/integrations/langchain/test_nodes.py`.
2. Notebook (done): `root_dir` is now `stores/agents/deep_agent` and saved output is cleared; `langgraph` and `langsmith` are declared.
3. `agent_bound.py` (done): left out of this PR; see Phase 2.
4. Leave out the files listed above.
5. Verify on a copy with only the PR's files: ruff, pyright, `ty`, tests; then commit, push and open the PR.

## Phase 2: merge `AgentBind` into `ToolCallingLLM`

A separate PR, after this one is merged.

1. Compare the two. `AgentBind` adds: passing options such as `tool_choice` to `bind_tools()`, `invoke(messages)` with a clear error when nothing is bound, and a `RuntimeError` when binding fails.
2. Add what is worth keeping to `ToolCallingLLM` in `langchain/models/llm.py`. Keep `bind()` returning the tool-bound model so existing callers still work.
3. Add tests in `tests/ai/integrations/langchain/models/test_llm.py`.
4. Delete `langchain/agents/agent_bound.py`. It is not in Git, so do this only after steps 2 and 3 are merged.

## Phase 3: one `Agent` for the package and the deep agent notebook

A separate PR. Today `langchain/agents/agent.py` builds with `create_agent()`, and `deep_agent.ipynb` has its own `Agent` built with `create_deep_agent()`.

1. Fix the `create_agent()` call in `Agent.build()`. `ty` reports no matching overload because `context_schema` and `state_schema` are typed `Optional[type]`. Use `Optional[Type[Any]]` and `Optional[Type[AgentState[Any]]]`. Building works at runtime, and `pyright` does not report it.
2. Agree the shared interface: `build()`, `run()`, `arun()`, `stream()`, `astream()`. Keep the current names so existing tests and the planned gateway adapter still fit.
3. Split into subclasses by complexity (names to confirm):
   - `Agent`: shared call, thread and metrics handling.
   - `SimpleAgent`: model and tools, no middleware.
   - `ToolAgent`: `create_agent()` with the retry, limit and summarization middleware.
   - `DeepAgent`: `create_deep_agent()` with backend, memory and skills.
4. Decide where tracing and the YAML middleware loading live: in the package or in the notebook.
5. Replace the notebook's `Agent` with the package class, keeping `read()` for inspecting the backend.
6. Update `tests/ai/integrations/langchain/agents/test_agent.py`, then type-check with `ty` and `pyright`.

## Limits

- Only the mapping check on the node classes is tested; nothing tests the notebook.
- Running the notebook costs money and, with tracing on, sends its data to LangSmith. It runs only if you ask.
