# Agent Gateway (LangChain/LangGraph library): Phased Plan (Phases 0–2)

Plan for a **framework-agnostic agent gateway** in `velari_ai`, with LangChain/LangGraph agents as the first adapter. We use only the `langchain` and `langgraph` **libraries** (no LangGraph Agent Server, no A2A). Agent Router has no agent gateway of its own (see [../agent-router.md](../agent-router.md)); the design borrows its pattern (one contract, adapters, middleware) from our own `infra/gateway/llm/`.

**Related plans:** [../mcp-gateway/plan.md](../mcp-gateway/plan.md) (MCP gateway; Phase 1 here exposes agents through it). **Status:** planned, not started.

## 1. Goal and scope

**Goal:** register agents once and call them through one gateway that owns caller identity, thread isolation, and cross-agent limits (depth, timeout, rate, budget), reachable in-process and as MCP tools.

**Non-goals:** LangGraph Agent Server; A2A or other wire protocols (an adapter later, if a partner needs one); rewriting `Agent`; LLM-gateway changes.

## 2. What the code tells us (verified this session)

| Finding | Where | Consequence |
|---|---|---|
| `Agent` wraps a `create_agent()` graph. Its only instance state is `self._agent`; per-call config is built locally in `_prepare_call`. | `integrations/langchain/agents/agent.py` | The wrapper adds no per-call shared state. Concurrency safety of the graph and checkpointer is **unverified**: test in P0. |
| `thread_id` is optional; omitted → fresh uuid (no history). Default checkpointer `MemorySaver`: in-process, lost on restart. | `_prepare_call`, `build()` | The gateway must always pass a namespaced `thread_id`; durable state is a P2 item. |
| With a `thread_id`, `run()` reads `agent.get_state(config)` and then invokes. | `run()` / `arun()` | Concurrent calls on the **same thread** can race; the gateway must serialize per thread. |
| `run()` returns `AgentResponseInfo` (`.text`, `metrics.usage_stats`, `metrics.latency_sec`, messages). | `_to_response_info` | Usage for budgets is already available without touching the LLM gateway. |
| `stream()` / `astream()` return LangGraph chunks per `stream_mode`. | `agent.py` | Streaming maps to gateway events; chunk shape is LangChain-specific, so the adapter converts it. |
| Only `thread_id` and `context=` are passed through; no `RunnableConfig` passthrough. `context` must match each agent's `context_schema`. | `run()` signature | A gateway-defined caller context can't be forced into every agent's schema. See D2. |
| Models come from `init_chat_model`, **not** `LLMGateway`. | `integrations/langchain/utils.py` (`build_chat_model`); no `LLMGateway` reference under `integrations/` or `ai/` | LLM-gateway middleware (compliance now, quotas later) does **not** apply to agent LLM calls. |
| Per-agent guardrails already exist: retry, tool-call limit (`AgentConfig.max_tool_calls`), summarization middleware. | `Agent.build()` | The gateway adds only cross-agent limits; it does not duplicate these. |
| `ai/tracing/trace.py` defines `TracerLike` / `SpanLike` protocols and `TracingConnector`. | `ai/tracing/trace.py` | Reuse for trace propagation in P2. |
| Existing tests fake the graph by monkeypatching `create_agent`. | `tests/ai/integrations/langchain/agents/test_agent.py` | Same style works for adapter tests. |

## 3. Architecture

```
 callers (in-process code · MCP clients · later HTTP)
        │  AgentRequest(agent, message, thread_id?, caller)
        ▼
 AgentGateway ──────────────────────────────────────────────────────────────
   registry            name → AgentRunner + AgentSpec
   middleware chain    authz · thread namespacing · depth limit · timeout · per-thread lock · (P2: rate, budget, tracing)
   CallerContext       carried in a ContextVar so nested gateway calls inherit depth/trace/caller
        │
        ▼  AgentRunner protocol: spec, arun(request) -> AgentResult, astream(request) -> AsyncIterator[AgentEvent]
   ├─ LangChainAgentRunner  (wraps velari Agent.arun / astream)
   ├─ FakeRunner            (tests)
   └─ later: RemoteRunner (HTTP), A2A adapter
```

The gateway core imports **no** LangChain types; conversions live in the adapter.

## 4. Contract (sketch, not final)

- `AgentSpec`: name, description, version, tags. `AgentRequest`: agent, message, `thread_id?`, `caller`, `params`.
- `CallerContext`: `caller_id`, `scopes`, `trace_id`, `depth`, `parent_agent?`.
- `AgentResult`: text, `thread_id` (as the caller sees it), status, usage (input/output/total tokens), latency. `AgentEvent`: a streamed text delta or a final result.
- Errors: `AgentNotFound`, `Unauthorized`, `DepthExceeded`, `AgentTimeout`, `ThreadBusy`.
- Statuses as `StrEnum` with `auto()`; models as Pydantic (as in `infra/gateway/llm/schemas/`).

## 5. Design decisions (defaults; Phase 0 may revise)

| # | Decision | Default |
|---|---|---|
| D1 | Layout | `packages/velari-ai/velari_ai/infra/gateway/agent/`: `gateway.py`, `registry.py`, `schemas/` (types, request/result), `middleware/`, `adapters/langchain.py`; no `__init__.py`. Sibling of `infra/gateway/llm/` and `mcp/`, mirroring `llm/`'s internal shape. Note: `llm/middleware/base.py`'s `MiddlewareChain` is typed to LLM request/response, so the agent gateway needs its own chain or a shared generic one; the empty `infra/gateway/sdk/` may be meant for shared pieces (**confirm intent**) |
| D2 | How nested calls learn the caller/depth | A `ContextVar[CallerContext]` set by the gateway, so a tool that calls the gateway inherits identity, depth, and trace. Does not touch `Agent` or `context_schema`. Verify it survives LangGraph tool execution (sync and async). |
| D3 | Thread isolation | Internal thread id = namespaced `caller_id` + agent + caller's `thread_id` (hashed); callers only ever see their own id |
| D4 | Same-thread concurrency | Serialize per internal thread id (`asyncio.Lock`, single process); wait up to a timeout, then `ThreadBusy` |
| D5 | Limits (P0) | Max depth (default 3), per-call timeout, per-caller concurrency cap. Per-agent tool limits stay in `AgentConfig`. |
| D6 | Authn | P0 trusts an in-process `CallerContext`; real authentication happens at the transport edge (P1: MCP gateway auth) |
| D7 | Budgets (P2) | Use `usage_stats` from `AgentResponseInfo` (already returned) instead of routing agent LLM calls through `LLMGateway` |
| D8 | Persistence (P2) | Durable LangGraph checkpointer (SQLite/Postgres saver); check which savers are installed before choosing |
| D9 | Framework neutrality | `AgentRunner` exposes only spec/`arun`/`astream`; anything that implements it can be registered |

Code follows `.claude/rules/guidelines/python/` (`dev_guides.md`, `import_guides.md`, `doc_guides.md`, `test_guides.md`).

## 6. Phases

### Phase 0: In-process core (no network, no `Agent` changes)

**Deliverables**
- Types, `AgentRegistry`, `AgentGateway`, the P0 middleware (thread namespacing, depth limit, timeout, per-thread lock, per-caller cap), `LangChainAgentRunner`, and a `FakeRunner`.
- `ContextVar` propagation of `CallerContext`.

**Questions to settle** (record findings here):

| # | Question | Finding |
|---|---|---|
| 1 | Does a `ContextVar` set by the gateway reach tool code inside a LangGraph run, for both sync and async tools? |  |
| 2 | Are concurrent runs on **different** thread ids safe on one agent with `MemorySaver`? |  |
| 3 | What happens with concurrent runs on the **same** thread id without our lock? (Justifies D4.) |  |
| 4 | How do `Agent.arun` / `astream` outputs map to `AgentResult` / `AgentEvent` (text, usage, finish)? |  |
| 5 | Does `context=` misbehave when an agent has no `context_schema`? |  |

**Tests** in `tests/ai/infra/gateway/agent/` (mirrors `tests/ai/infra/gateway/llm/`): flat pytest functions, module under test imported inside each test, `test_<behavior>_<condition>` names, `parametrize` for repeated cases, no docstrings on tests, no `unittest.mock`. Use `FakeRunner` for core behavior; one adapter test that monkeypatches `create_agent`, as `test_agent.py` does. Cover: unknown agent, thread namespacing (two callers, same raw `thread_id`, isolated), depth exceeded through a nested call, timeout, same-thread serialization.

**Exit criteria:** findings filled; core tests pass; `make lint typecheck test` shows no new failures; each D-decision confirmed or revised.

### Phase 1: Expose agents as MCP tools

- `AgentMCPServer(MCPServer)` in `infra/gateway/agent/` registers one tool per registered agent (`ask_<agent>(message, thread_id?)`) using `MCPServer.register_tools`. The MCP gateway aggregates it like any other backend, so namespacing, allowlists, and auth come from [../mcp-gateway/plan.md](../mcp-gateway/plan.md).
- Map the authenticated MCP client identity to a `CallerContext` (verify which FastMCP API exposes the access token/claims; **unverified**).
- Decide how streaming surfaces (final result only vs. progress notifications); start with the final result.
- Example `examples/ai/agent_gateway/` (a typer CLI in the style of `examples/ai/mcp/server_cli.py`), plus a client walkthrough through the MCP gateway.
- Tests: in-process `FastMCPClient(server)` calls a registered `FakeRunner` agent through the tool.

**Exit criteria:** an agent is callable through the MCP endpoint with caller identity, thread isolation, and depth limits enforced; tests pass.

### Phase 2: Production concerns

- Durable checkpointer (D8); registry loaded from config (OmegaConf YAML under `examples/_conf/`).
- Per-caller rate limits and token budgets from `usage_stats` (D7); shadow mode first, then enforce.
- Tracing via `TracerLike`/`TracingConnector`: one span per agent call, `trace_id` and `parent_agent` propagated through `CallerContext`.
- Audit log of who called which agent, thread, and outcome.
- Optional: `RemoteRunner` for agents in other processes; human-in-the-loop (LangGraph interrupts) as a `needs_input` status.

**Later:** A2A or other wire adapters; versioned agents; multi-replica state.

## 7. Verification (every phase)

1. `uv run pytest tests/ai/infra/gateway/agent tests/ai/integrations/langchain/agents`, then the full suite; failures must be pre-existing only.
2. `make lint typecheck`; diagnostics clean on touched files.
3. Live run (P1+): start the example server, call the tool from `FastMCPClient`; compare output to docstring `Examples:`.
4. Cleanup per `agent_guides.md`: stop processes, remove scratch files.

## 8. Risks and callouts

- **ContextVar propagation** through LangGraph's execution model is the key unknown (D2); if it fails, nested calls need an explicit context parameter or a small `Agent` API change.
- **Same-thread race** in `run()`'s read-then-invoke; per-thread locks work only within one process.
- **`MemorySaver` growth and loss:** unbounded per-thread state; lost on restart.
- **LLM-gateway bypass:** agent LLM calls skip `LLMGateway` middleware; compliance policy would not apply to them unless models are routed through it (out of scope).
- **Long runs vs. MCP:** a tool call may outlive client or transport timeouts; runs need a timeout and possibly an async-run pattern later.
- **Namespacing:** thread ids must be hashed and delimited so one caller cannot craft an id that lands in another caller's namespace.
- **Loops:** depth limits guard direct recursion only; budgets (P2) guard runaway cost.

## 9. Checklist

**Phase 0** [ ] types · [ ] registry · [ ] gateway + middleware · [ ] `LangChainAgentRunner` · [ ] `FakeRunner` · [ ] ContextVar spike · [ ] findings table · [ ] tests · [ ] `make lint typecheck test`
**Phase 1** [ ] `AgentMCPServer` · [ ] identity mapping · [ ] example CLI · [ ] tests
**Phase 2** [ ] durable checkpointer · [ ] config-driven registry · [ ] rate limits + budgets · [ ] tracing · [ ] audit log

## 10. References

- Code: `packages/velari-ai/velari_ai/integrations/langchain/agents/agent.py`, `.../langchain/utils.py`, `.../ai/types.py` (`AgentConfig`), `.../ai/tracing/trace.py`, `.../infra/gateway/llm/` (pattern to mirror), `integrations/fastmcp/server.py` (`MCPServer`).
- Tests: `tests/ai/integrations/langchain/agents/test_agent.py`, `tests/ai/infra/gateway/llm/`.
- Plans: [../mcp-gateway/plan.md](../mcp-gateway/plan.md), [../mcp-gateway/plan-p0-p1.md](../mcp-gateway/plan-p0-p1.md).
