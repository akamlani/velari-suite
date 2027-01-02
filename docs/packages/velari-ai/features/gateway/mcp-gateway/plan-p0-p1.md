# MCP Gateway: Phase 0 and Phase 1 Plan

Initial, basic plan for building velari-suite's **own MCP gateway** in Python on FastMCP. Agent Router (and its Envoy foundation) is a **design reference only**; we do not run `aigw` or Envoy. Background: [reference.md](reference.md) (decomposition of Agent Router's MCP gateway), [../agent-router.md](../agent-router.md) (overview).

**See also:** [plan.md](plan.md), the fuller FastMCP implementation plan. It supersedes this file where they differ (notably: use a hashed-key `TokenVerifier` instead of `StaticTokenVerifier`, and control header forwarding explicitly).

**Status:** planned, not started. The only repo change so far is moving the MCP example config to `examples/_conf/mcp/`.

## 1. Goal and scope

**Goal:** a Python MCP gateway in `velari_ai` that aggregates backend MCP servers behind one endpoint, namespaces and filters their tools, and authenticates clients, reachable with the existing `FastMCPClient`.

**Out of scope for Phases 0–1:** OAuth/OIDC, per-client identity forwarding, stateless multi-replica sessions, rate limiting, OpenTelemetry, Kubernetes, and anything LLM-gateway.

## 2. Starting point

| Piece | Where | Relevance |
|---|---|---|
| MCP server wrapper | `packages/velari-ai/velari_ai/integrations/fastmcp/server.py` | `MCPServer(FastMCP)`: `from_config`, stderr log redirect, `run(transport, host, port)`. Natural base for the gateway |
| Client | `.../fastmcp/client_fastmcp.py` → `FastMCPClient(transport)` | Accepts a URL string, so it can talk to the gateway unchanged; also the test/verification client |
| Client-side aggregation | `.../client_fastmcp.py` → `MultiServerMCPClient` | Aggregates via fastmcp's `MCPConfig` **in the client**; the gateway does the same job server-side |
| Spec dataclasses | `.../fastmcp/types.py` (`ResourceSpec.from_config`) | Pattern for a config-driven `BackendSpec` |
| Example server / client | `examples/ai/mcp/server_cli.py`, `client_cli.py` | Backend for the spike; `client_cli.py` gets a `--url` option in Phase 1 |
| Example config | `examples/_conf/mcp/mcp_config.yaml` | Pattern for `gateway.yaml` (OmegaConf) |
| LLM-gateway analogue | `packages/velari-ai/velari_ai/infra/gateway/llm/` | Layout to mirror: `infra/gateway/mcp/` |
| Tests | `tests/ai/mcp/` | In-process `_make_server()` fakes: no network needed |

**FastMCP 3.4.5 (installed) already ships the main building blocks.** Found by listing modules and reading signatures; behavior is **unverified** until Phase 0:

- `FastMCP.mount(server, namespace=…, tool_names={…})` and `create_proxy` / `FastMCP.as_proxy` (accepts an `MCPConfig`, so stdio and HTTP backends both work).
- `server/transforms/` (`namespace`, `visibility`, `tool_transform`) for prefixing and filtering.
- `server/auth/` (`StaticTokenVerifier`, `JWTVerifier`, OIDC/OAuth providers) and `server/middleware/` (`authorization`, `rate_limiting`, `logging`, `timing`, `error_handling`).

So the gateway is mostly **composition**. The real work is deciding what to wrap and what Agent Router does that FastMCP does not.

## 3. Agent Router component → our approach

Provisional; Phase 0 confirms or corrects each row.

| Agent Router component ([reference.md](reference.md)) | Our approach | Phase |
|---|---|---|
| Streamable HTTP endpoint | `MCPServer.run(transport="streamable-http")` | 1 |
| Aggregation + tool prefixing (`backend__tool`) | `create_proxy(MCPConfig)` or `mount(namespace=…)`; prefix format is our choice | 0 → 1 |
| Tool filtering (`include` / `includeRegex`) | Visibility/transform-based allowlist per backend | 1 |
| Upstream credentials (per-backend headers, `${VAR}`) | Static headers on each backend's transport; values from env via OmegaConf | 1 |
| Inbound API-key authn | `StaticTokenVerifier` on the gateway | 1 |
| Session management (encrypted multi-server session ID) | FastMCP's own sessions; **single process only** | 0 (probe) → later |
| SSE notification merging, server-to-client requests | Whatever FastMCP proxying does; probe in Phase 0 | 0 |
| Per-tool authz (JWT scopes, CEL) | `middleware/authorization` | later |
| OAuth + protected-resource metadata | FastMCP OIDC/OAuth providers | later |
| Per-user header forwarding | Custom middleware | later |
| Observability (OTel, metrics) | `middleware/logging`, `timing`, `telemetry` | later |
| CRD-based config | OmegaConf YAML (`examples/_conf/mcp/gateway.yaml`) | 1 |

## 4. Phase 0: Spike (throwaway code in a scratch dir; no repo changes)

**Purpose:** find out how far FastMCP's own proxy/mount/auth gets us before designing our wrapper.

### Setup
- **Backend A:** `examples/ai/mcp/server_cli.py --transport streamable-http --port 8000` (`TAVILY_API_KEY` needs a dummy value; `search` is never called).
- **Backend B:** a tiny scratch `FastMCP` server in the scratch dir (a second tool, a resource, a prompt) so aggregation and name collisions can be tested.
- **Gateway:** a scratch script using FastMCP primitives, served over `streamable-http`.
- **Client:** `FastMCPClient("http://127.0.0.1:<port>/mcp")` from a throwaway `uv run python -c`, plus the MCP Inspector CLI (`npx @modelcontextprotocol/inspector --cli … --method tools/list`).

### Questions the spike must answer

| # | Question | Finding |
|---|---|---|
| 1 | `create_proxy(MCPConfig)` vs. `mount(namespace=…)`: which aggregates tools, resources, and prompts correctly across two backends? |  |
| 2 | Exact prefix/URI format for each (tools `ns_tool`? resources `scheme://ns/path`?). Can we get `backend__tool` via `tool_names` or a transform? |  |
| 3 | Do `is_error`, `structured_content`, and `meta` survive the proxy? |  |
| 4 | What does `discover_capabilities()` report through the gateway? |  |
| 5 | Can per-backend include-filters be applied? Which mechanism is simplest? |  |
| 6 | Can static headers be sent to an HTTP backend (transport-level)? |  |
| 7 | Do backend `list_changed` notifications reach a gateway client? |  |
| 8 | Do two concurrent gateway clients get isolated sessions? Does reconnect work? |  |
| 9 | Does `StaticTokenVerifier` reject unauthenticated calls on `streamable-http`? |  |
| 10 | Can a stdio backend be aggregated alongside an HTTP one? (Agent Router's docs do not cover stdio.) |  |

### Exit criteria
- `discover`, `read-resource config://settings`, and `call-tool get_time` succeed through the gateway against both backends.
- Findings table complete; for each §3 row, a decision: **use FastMCP as-is / wrap / build**.
- Go / no-go and a chosen prefix format recorded.

### Cleanup (per `.claude/rules/guidelines/python/agent_guides.md`)
Stop backend and gateway processes; delete the scratch directory.

## 5. Phase 1: Basic gateway

Small repo changes, each verified on its own. Code follows `dev_guides.md` (no `__init__.py`, typed signatures, dataclass `field()` rules), `import_guides.md`, and `doc_guides.md`.

### 1a. Config types: `packages/velari-ai/velari_ai/infra/gateway/mcp/types.py`
- `BackendSpec` (name, url or command/args, `include_tools`, `headers`) and `GatewaySpec` (backends, auth, prefix separator), each with `from_config(DictConfig)`, following `ResourceSpec.from_config`.

### 1b. Gateway: `.../infra/gateway/mcp/gateway.py`
- `MCPGateway(MCPServer)`: builds the aggregated proxy from a `GatewaySpec` using the primitives chosen in Phase 0; applies prefixing, per-backend include filters, and static backend headers.
- Reuse `MCPServer.run()` and its stderr log redirect unchanged.

### 1c. Inbound auth (basic)
- One or more static API keys (from env, never in YAML) via `StaticTokenVerifier`; unauthenticated requests are rejected.

### 1d. Config and examples
- `examples/_conf/mcp/gateway.yaml`: backends (example server; env-substituted headers), include lists, auth key env var name.
- `examples/ai/mcp/gateway_cli.py`: typer CLI mirroring `server_cli.py` (`--transport/--host/--port`), same header-comment style.
- `examples/ai/mcp/client_cli.py`: add `--url` (and a token option) so `discover`, `read-resource`, and `call-tool` also work through the gateway; default stdio behavior unchanged.

### 1e. Tests: `tests/ai/mcp/test_gateway.py`
- In-process, using two fake `MCPServer` backends built like `_make_server()` in `test_client_fastmcp.py`; no network and no external binary.
- Cover: merged and prefixed tools; include filter hides a tool; a call routes to the right backend; a resource passes through; unauthenticated access is rejected.
- Follow `.claude/rules/guidelines/python/test_guides.md`: flat functions, module under test imported inside each test, `test_<behavior>_<condition>` names, no docstrings, no `unittest.mock`, `parametrize` where behavior repeats.

### 1f. Docs
- Add the resolved §3 mapping (with Phase 0 findings) to [reference.md](reference.md) as an "Implementation status" section.
- Append Phase 0 findings to §4 of this file.

### Exit criteria
- Gateway runs from `gateway_cli.py`; `client_cli.py --url …` works through it.
- New tests pass; `make lint typecheck test` shows no new failures.
- Diagnostics clean on touched files, per `refactor_guides.md` ("verify live, not just statically").

## 6. Risks and callouts

- **Agent Router's hardest parts are not free:** encrypted stateless sessions (multi-replica), SSE stream merging fidelity, and full spec coverage. FastMCP's proxy gives single-process behavior; anything beyond is our work.
- **Prefix semantics differ:** FastMCP namespaces resources as `scheme://ns/path` and tools as `ns_tool`; Agent Router prefixes tools `backend__tool`. We pick one format in Phase 0.
- **Pre-existing, not addressed here:** `examples/ai/mcp/server_cli.py` requires `TAVILY_API_KEY` at startup even when unused. Separate scope.
- **Some FastMCP APIs are experimental or deprecated** (e.g. `mount(prefix=…)` is deprecated in favor of `namespace`); pin to `fastmcp>=3.0` behavior actually observed.
- **Security defaults:** bind to `127.0.0.1` by default; never forward client credentials to backends in Phase 1.
- **Evidence level:** Agent Router facts are documentation-derived; FastMCP capabilities are from module listings and signatures until Phase 0.

## 7. After Phase 1 (one line each)

- **Phase 2 – Identity and policy:** per-client header forwarding, tool-level authorization, OAuth/OIDC.
- **Phase 3 – Operations:** rate limiting, OpenTelemetry, structured access logs.
- **Phase 4 – Scale:** stateless or externalized sessions for multi-replica deployments.
- **Consolidate:** retire client-side `MultiServerMCPClient` use where the gateway covers it.

## 8. Checklist

**Phase 0**
- [ ] Backends A and B running; scratch gateway serving
- [ ] Findings table (§4) filled; per-component decisions recorded
- [ ] Prefix format chosen; go/no-go recorded
- [ ] Processes stopped; scratch dir removed

**Phase 1**
- [ ] 1a `infra/gateway/mcp/types.py`
- [ ] 1b `infra/gateway/mcp/gateway.py`
- [ ] 1c static API-key auth
- [ ] 1d `gateway.yaml`, `gateway_cli.py`, `client_cli.py --url`
- [ ] 1e `tests/ai/mcp/test_gateway.py`
- [ ] 1f docs updated
- [ ] `make lint typecheck test` clean
