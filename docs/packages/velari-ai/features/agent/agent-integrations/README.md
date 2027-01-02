# Agent integrations

LangChain, LangGraph and Deep Agents integrations in `velari-ai`. See [plan.md](plan.md) for the work in progress.

Below, `langchain/` means `packages/velari-ai/velari_ai/integrations/langchain/` and `examples/` means `examples/ai/integrations/langchain/`.

## Notebooks

| Notebook | Primary integrations | Category | Description | Dependencies |
|---|---|---|---|---|
| `examples/agents/deep_agent.ipynb` | <ul><li>Deep Agents</li><li>LangChain</li><li>LangSmith</li></ul> | Agents | Builds a deep agent with a filesystem backend, memory, skills, a model-call limit and tracing. | <ul><li><code>examples/_conf/agent/deep_agent.yaml</code></li><li>Writes to <code>stores/agents/deep_agent</code></li><li>OpenAI API key</li><li>LangSmith key while tracing is enabled</li></ul> |
| `examples/messaging.ipynb` | <ul><li>LangChain</li></ul> | Prompts and chains | Builds prompts from messages and template strings, then chains prompt, model, output parser and custom functions. | <ul><li>OpenAI API key</li></ul> |
| `examples/loaders/loaders.ipynb` | <ul><li>LangChain</li></ul> | Document loading | Loads and enriches documents from web pages and local files with the `velari-ai` loaders. | <ul><li>Network access</li><li><code>data/cs/datasets/faq.csv</code> (local only, not in Git)</li><li><code>data/cs/datasets/orders.csv</code> (local only, not in Git)</li></ul> |

All three also use `examples/imports_common.py` and the `velari-ai` `agents` extra.

Known issue: in `messaging.ipynb`, the first prompt template passes `SystemMessage` and `HumanMessage` objects, so `{vulnerability_type}` and `{obfuscation_count}` reach the model as literal text.

## Unused files

"Unused" means nothing else in the repository imports the file.

| File | In Git | Description |
|---|---|---|
| `langchain/agents/agent_bound.py` | No | `AgentBind`: binds tools and makes one model call. To be merged into `ToolCallingLLM`, then deleted (see [plan.md](plan.md)). |
| `langchain/agents/types.py` | Yes | State types for agents. |
| `langchain/langgraph/graph.py` | Yes | `Graph`: builder over LangGraph's `StateGraph`. No tests. |
| `langchain/langgraph/nodes/routes.py` | Yes | `Router`: routing between graph nodes. No tests. |

`langchain/langgraph/nodes/types.py` (node base classes) is imported only by its test, `tests/ai/integrations/langchain/test_nodes.py`.
