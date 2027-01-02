# FastMCP MCP Gateway: Implementation Plan (Phases 0–4)

Plan for building velari-suite's own MCP gateway in Python on **FastMCP 3.4.5** (the version in `.venv`). Agent Router, ContextForge, LiteLLM, and MCPProxy are design references only; nothing here deploys Envoy or `aigw`.

**Relationship to other docs**
- [plan-p0-p1.md](plan-p0-p1.md) is the earlier, Agent-Router-mapped cut of Phases 0–1. This plan is the FastMCP-centric implementation plan and extends it to Phase 4. Where they differ (auth verifier, header policy, cache TTL, separators), **this plan reflects the newer, source-verified findings**.
- [reference.md](reference.md) decomposes Agent Router's MCP gateway (the reference design).

**Status:** planned, not started. Repo changes so far: MCP example config moved to `examples/_conf/mcp/`; separately, `infra/gateway/` was restructured so its former top-level contents (`adapters/`, `middleware/`, `schemas/`, `gateway.py`, `registry.py`) now live under `infra/gateway/llm/`, making room for this plan's MCP gateway as a sibling at `infra/gateway/mcp/` (see D7).

**Evidence level:** FastMCP behavior below comes from reading the installed source and signatures, **not from running it**. Phase 0 turns each "verify" item into a finding.

## 1. Goal and scope

**Goal:** a Python MCP gateway in `velari_ai` that presents many backend MCP servers (HTTP or stdio) as one authenticated, namespaced, policy-controlled endpoint, usable with the existing `FastMCPClient`.

**Non-goals (all phases):** LLM-gateway work, Kubernetes/Envoy deployment, running third-party gateways, replacing FastMCP.

## 2. Architecture

```
 MCP clients ──streamable-http──▶  MCPGateway (subclass of MCPServer / FastMCP)
 (FastMCPClient, agents)           │
                                   ├─ auth        TokenVerifier (FastMCP(auth=...))
                                   ├─ middleware  AuthMiddleware · RateLimiting · Logging · Timing · scanning
                                   ├─ transforms  Visibility (allowlist / quarantine) · BM25 search (P3)
                                   └─ providers   one ProxyProvider per backend, add_provider(namespace=<backend>)
                                          │            (ProxyClient: fresh backend session per request)
                                          ├──▶ backend A  (streamable-http)
                                          ├──▶ backend B  (streamable-http, static headers)
                                          └──▶ backend C  (stdio via MCPConfig)
```

## 3. FastMCP building blocks (from source)

| Need | Mechanism | Source (under `fastmcp/`) | Verify in P0 |
|---|---|---|---|
| Serve the gateway | `MCPServer(FastMCP).run(transport="streamable-http", host, port)` | `integrations/fastmcp/server.py` (ours) | Runs with providers added |
| One backend | `ProxyProvider(client_factory, cache_ttl=…)` with `ProxyClient(url_or_config)` | `server/providers/proxy.py` | Lists tools/resources/templates/prompts |
| Aggregate + namespace | `gateway.add_provider(provider, namespace="github")` | `server/server.py` (`add_provider`) | Tool `github_x`; resource `scheme://github/path` |
| Multi-server shortcut | `create_proxy(MCPConfig)`: mounts all servers on a composite; `{server}_{tool}`, `scheme://{server}/path` | `client/transports/config.py`, `server/server.py` | Whether per-backend transforms/headers/TTL are reachable (likely not) |
| Rename tools | `ToolTransform`, or `mount(..., tool_names={old: new})` | `server/server.py` (`mount`) | Custom `Transform` for a `__` separator |
| Allowlist | `Visibility(False, match_all=True)` then `Visibility(True, names={…})` on the provider | `server/transforms/visibility.py` | Does a hidden tool also reject a **direct call by name**? |
| Search/discovery | `BM25SearchTransform(max_results, always_visible, search_tool_name, call_tool_name)` | `server/transforms/search/bm25.py` | Works over namespaced tools |
| Inbound auth | `FastMCP(auth=<TokenVerifier subclass>)`; `JWTVerifier`; `StaticTokenVerifier` (docstring: dev only, plain-text tokens) | `server/auth/auth.py`, `auth/providers/jwt.py` | Rejects missing/invalid tokens over HTTP |
| Authorization | `AuthMiddleware(auth=require_scopes(...))`; also per-component `auth=` checks; skipped on stdio | `server/middleware/authorization.py` | Filters list responses per caller |
| Rate limiting | `RateLimitingMiddleware`, `SlidingWindowRateLimitingMiddleware` | `server/middleware/rate_limiting.py` | Keyed per client id? |
| Ops | `logging`, `timing`, `error_handling`, `response_limiting` middleware; `server/telemetry.py` | `server/middleware/`, `server/telemetry.py` | Output format |
| Stateful backends | `StatefulProxyClient` (binds backend session to the frontend session) | `server/providers/proxy.py` | Only for backends that need it |

Notes from reading the source:
- The `ProxyProvider` docstring shows `proxy.with_namespace("remote")`, but no such method was found on the providers; use `add_provider(..., namespace=…)` (what `mount()` does internally).
- `ProxyClient` sets `forward_incoming_headers = True` on HTTP/SSE transports, and `get_http_headers()` strips only `authorization`, `host`, `content-length`, and similar by default. **Other client headers reach every backend unless we change it.**
- `ProxyProvider` caches component lists for **300 s** by default (`cache_ttl=0` disables); backends whose tools change need a short TTL.

## 4. Design decisions (defaults; Phase 0 may revise)

| # | Decision | Default |
|---|---|---|
| D1 | `create_proxy(MCPConfig)` vs. explicit `ProxyProvider` per backend | Explicit providers: per-backend allowlists, headers, TTL, and stateful mode need per-backend objects |
| D2 | Name separator | FastMCP's `_` unless P0 shows a clean way to get `__` (Agent Router's form); resources stay `scheme://ns/path` |
| D3 | Header forwarding | Off by default; explicit per-backend allowlist (with optional rename) added in P2 |
| D4 | Inbound auth (P1) | Custom `TokenVerifier` comparing **hashed** API keys (keys from env, never YAML); not `StaticTokenVerifier` |
| D5 | Sessions | Stateless (fresh backend session per request); `StatefulProxyClient` opt-in per backend; single process |
| D6 | Config | OmegaConf YAML (`examples/_conf/mcp/gateway.yaml`), `${oc.env:VAR}` for secrets, like `mcp_config.yaml` |
| D7 | Layout | `packages/velari-ai/velari_ai/infra/gateway/mcp/{types,gateway,auth,policy}.py`; no `__init__.py`; relative imports; sibling of `infra/gateway/llm/` now that `infra/gateway/` hosts multiple gateway kinds — `llm/` was itself carved out of what used to be `infra/gateway/`'s top level (`adapters/`, `middleware/`, `schemas/`, `gateway.py`, `registry.py`) for exactly this reason. Mirror that internal shape (`schemas/` for `BackendSpec`/`GatewaySpec`, `gateway.py`, `auth.py`) where it fits |

Code follows `.claude/rules/guidelines/python/`: `dev_guides.md` (typed signatures, `Dict`/`List` from `typing`, `field()` dataclasses, `object` base for plain classes, f-string logging), `import_guides.md`, `doc_guides.md` (Google-style, one-line `Args:`), `test_guides.md`.

## 5. Phases

### Phase 0: Spike (throwaway code in a scratch dir; no repo changes)

**Setup:** Backend A = `examples/ai/mcp/server_cli.py --transport streamable-http --port 8000` (dummy `TAVILY_API_KEY`); Backend B = a tiny scratch FastMCP server (second tool, a resource, a prompt, a tool that fails); a scratch gateway script; `FastMCPClient` from a throwaway `uv run python -c`; MCP Inspector CLI for a second opinion.

**Questions** (record in the findings table below):

| # | Question | Finding |
|---|---|---|
| 1 | Explicit `ProxyProvider` + `add_provider(namespace)` vs. `create_proxy(MCPConfig)`: names, URIs, prompts, templates |  |
| 2 | Can a `__` separator be produced (custom `Transform`, `tool_names`)? Cost of doing so? |  |
| 3 | Do `is_error`, `structured_content`, `meta` survive the proxy? Do capabilities look right? |  |
| 4 | Header leak test: which client headers reach a backend by default? Can `forward_incoming_headers` be turned off per backend? |  |
| 5 | Static backend headers: can a transport-level header be set on an HTTP backend? |  |
| 6 | `Visibility` allowlist: is a hidden tool still callable by its direct name? |  |
| 7 | `cache_ttl` vs. backend `list_changed`: does a client see updates within the TTL? |  |
| 8 | Two concurrent clients: isolated sessions? Reconnect behavior? |  |
| 9 | Custom `TokenVerifier` rejects missing/invalid tokens over `streamable-http`? How to test auth (in-process transport bypasses HTTP)? |  |
| 10 | stdio backend aggregated next to an HTTP one? |  |
| 11 | `BM25SearchTransform` over namespaced tools: quality and `always_visible` behavior |  |

**Exit criteria:** findings table complete; each D1–D7 confirmed or revised; go/no-go for Phase 1.

**Cleanup** (per `agent_guides.md`): stop backend/gateway processes; delete the scratch dir.

### Phase 1: Basic gateway

- **1a. Config types** `infra/gateway/mcp/schemas/types.py`: `BackendSpec` (name, url or command/args, `include_tools`, `headers`, `cache_ttl`) and `GatewaySpec` (backends, auth, separator), each with `from_config(DictConfig)` following `ResourceSpec.from_config` in `integrations/fastmcp/types.py`.
- **1b. Gateway** `infra/gateway/mcp/gateway.py`: `MCPGateway(MCPServer)` builds one provider per backend, applies the allowlist, namespaces, adds middleware. Reuses `MCPServer.run()` and its stderr log redirect.
- **1c. Auth** `infra/gateway/mcp/auth.py`: hashed-key `TokenVerifier` (D4).
- **1d. Config + examples:** `examples/_conf/mcp/gateway.yaml`; `examples/ai/mcp/gateway_cli.py` (typer, mirrors `server_cli.py`); `client_cli.py` gets `--url` and a token option (default stdio unchanged).
- **1e. Tests** `tests/ai/mcp/test_gateway.py`: two fake `MCPServer` backends built like `_make_server()` in `test_client_fastmcp.py`, reached with `FastMCPClient(gateway)` in-process. Cover: merged and prefixed tools; allowlist hides a tool; calls route to the right backend; a resource passes through; header policy. HTTP-level auth tests only if P0 finds a cheap way.
- **1f. Docs:** add an "Implementation status" section to [reference.md](reference.md); append P0 findings here.

**Exit criteria:** `gateway_cli.py` serves; `client_cli.py --url` runs `discover`, `read-resource`, `call-tool` through it; new tests pass; `make lint typecheck test` shows no new failures; diagnostics clean on touched files.

### Phase 2: Identity and policy

- Real inbound auth: `JWTVerifier` (or FastMCP's OIDC/OAuth providers) replacing hashed keys where an IdP exists.
- Tool-level authorization rules (backend + tool → required scopes; first match wins), implemented over `AuthMiddleware`/component `auth=` checks. Modeled on Agent Router's rule evaluation.
- Opt-in per-backend header forwarding with allowlist and rename (Agent Router's `forwardHeaders` idea); default remains none.
- Rate limiting per client id via `RateLimitingMiddleware`.

### Phase 3: Discovery and safety

- `BM25SearchTransform` (with `always_visible`) so agents load a few tools instead of every schema (MCPProxy idea).
- **Quarantine:** hash each backend's tool schemas into an approvals file; new or changed tools stay disabled via `Visibility` until approved (needs building; FastMCP has no equivalent).
- Response scanning middleware for credentials/PII patterns, plus `response_limiting`.

### Phase 4: Operations and scale

- Structured logging/timing/error handling, OpenTelemetry via `server/telemetry.py`, health endpoint, audit log.
- Multi-replica story: stateless backends only, or externalized state; `StatefulProxyClient` remains single-process.
- Optional (ContextForge/LiteLLM ideas): per-key or per-team access control, per-server usage/cost tracking, a server registry.

## 6. Verification (every phase)

1. `uv run pytest tests/ai/mcp` then the full suite; failures must be pre-existing only.
2. `make lint typecheck`; `mcp__ide__getDiagnostics` on touched files.
3. Live run: start `gateway_cli.py` plus a backend; run `client_cli.py discover / read-resource / call-tool` through the gateway; compare output to the docstring `Examples:`.
4. Cleanup per `agent_guides.md`: stop processes; remove any scratch files.

## 7. Risks and callouts

- Behavior claims are source-derived until Phase 0; several are inferred from docstrings.
- Default header forwarding is the opposite of Agent Router's opt-in; a leak test is a Phase 0 gate.
- 300 s list cache can hide backend tool changes.
- Single-process sessions; multi-replica scale-out needs more design (Phase 4).
- `StaticTokenVerifier` is dev-only; do not ship it.
- FastMCP APIs move quickly (`mount(prefix=)`, `as_proxy()` are deprecated); re-check on upgrade.
- Pre-existing, not addressed: `examples/ai/mcp/server_cli.py` requires `TAVILY_API_KEY` at startup even when unused.

## 8. Checklist

**Phase 0**
- [ ] Backends A and B, scratch gateway running
- [ ] Findings table filled; D1–D7 confirmed or revised
- [ ] Processes stopped, scratch dir removed

**Phase 1**
- [ ] 1a types · [ ] 1b gateway · [ ] 1c auth · [ ] 1d config + CLIs · [ ] 1e tests · [ ] 1f docs
- [ ] `make lint typecheck test` clean

**Phase 2** [ ] JWT/OIDC · [ ] tool-level authz · [ ] header allowlist · [ ] rate limits
**Phase 3** [ ] BM25 search · [ ] quarantine · [ ] response scanning
**Phase 4** [ ] observability · [ ] health/audit · [ ] scale-out decision · [ ] optional access control/cost tracking

## 9. References

- Local: `packages/velari-ai/velari_ai/integrations/fastmcp/{server,client_fastmcp,types}.py`, `examples/ai/mcp/`, `examples/_conf/mcp/`, `tests/ai/mcp/`, `packages/velari-ai/velari_ai/infra/gateway/llm/` (sibling layout to echo — `adapters/`, `middleware/`, `schemas/`, `gateway.py`, `registry.py`).
- FastMCP 3.4.5 in `.venv/lib/python3.12/site-packages/fastmcp/` (modules cited in §3).
- Design references: [reference.md](reference.md); [IBM ContextForge](https://github.com/IBM/mcp-context-forge); [LiteLLM MCP Gateway](https://docs.litellm.ai/docs/mcp); [MCPProxy](https://github.com/smart-mcp-proxy/mcpproxy-go).
