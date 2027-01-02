# Agent Router: MCP Gateway Decomposition

Breaks the **MCP Gateway** into its functional layers. The LLM gateway is out of scope; see [../llm-gateway/gap-analysis.md](../llm-gateway/gap-analysis.md) for that. General background is in [../agent-router.md](../agent-router.md).

Sources are the Agent Router documentation and blog posts (listed in §7). Source code was not read and nothing was executed. Where the docs are silent, this document says so.

## 1. What it is

The MCP Gateway is a transparent proxy between MCP clients (agents such as Claude or Goose) and backend MCP servers.

- Implemented as a lightweight **MCP proxy written in Go**, running in the Agent Router sidecar.
- Uses **Envoy's networking stack** for connection management, load balancing, and circuit breaking, rather than reimplementing them.
- Targets the **June 2025 MCP spec**: tool calls, notifications, prompts, resources, and bi-directional server-to-client requests.
- Reuses the same security, observability, and configuration machinery as the LLM gateway.

## 2. Component decomposition

### 2.1 Endpoint and transport

| | |
|---|---|
| Responsibility | Terminate MCP client connections and speak to backends |
| Client-facing | Streamable HTTP at `/mcp` (standalone default `http://localhost:1975/mcp`) |
| Backend transports | `type` accepts `http`, `streamable-http`, `streamable_http`, `streamableHttp` |
| Admin | Metrics and health on port `1064` (standalone) |
| Not documented | **stdio** backends. Only HTTP-family transports are listed. |

### 2.2 Server aggregation and multiplexing

- Many backend MCP servers are exposed as **one** unified endpoint.
- Tool names are **prefixed with the backend name** (e.g. `github__issue_read`), so the gateway can route a call to the right upstream and clients can tell sources apart.

### 2.3 Session management

MCP is stateful: a client's session ID must be reused so each server keeps its context. With several upstream servers, one client session maps to several upstream sessions.

- The gateway opens upstream sessions, then wraps them into a **single opaque, tamper-proof client session ID** (encrypted).
- Because the token is self-contained, **any gateway replica can decode it and route**, so there is no Redis or other shared store to run.
- Reconnection uses `Last-Event-ID` for SSE streams.
- Cost: the key-derivation function dominates. Reported on an M1 MacBook Pro (8 cores) with an echo-tool benchmark: about **tens of milliseconds per new session** at the default 100k iterations, and **1–2 ms** when tuned to about 100 iterations.
- Trade-off the authors accept: a small compute overhead in exchange for operational simplicity.

### 2.4 Notifications and stream handling

- Long-lived SSE streams from multiple servers are **merged into a single stream** for the client, with event IDs reconstructed.
- Supports bi-directional server-to-client requests.
- Internals of the merge are **not documented** beyond this.

### 2.5 Tool routing and filtering

| Setting | Effect |
|---|---|
| `toolSelector.include` | Exact tool-name allowlist per backend |
| `toolSelector.includeRegex` | Regex allowlist, e.g. `.*pull_requests?.*` |
| (unset) | All of the backend's tools are exposed |
| `includeTools` (standalone JSON) | The `aigw run` equivalent of `include` |

### 2.6 Inbound authentication and authorization

Protects the gateway itself, so it is never an open proxy.

- **OAuth**, following the MCP Authorization spec: authorization code flow with PKCE, `issuer`, audience, and protected resource metadata (`resource`, `scopesSupported`). Backward compatible with earlier authorization versions.
- **API key**: `securityPolicy.apiKey.secretRef` pointing at a Kubernetes Secret.
- **JWT-based authorization rules**: scope matching, claim validation (String and StringArray), CEL expressions, and **tool-level access control** by backend and tool name. Rules are evaluated in order and **the first match decides Allow or Deny**.

### 2.7 Upstream credentials and identity

How the gateway authenticates to each backend.

- **Per-backend API key** from a Kubernetes Secret (e.g. a GitHub token on the `github` backend).
- **Header forwarding** (`forwardHeaders`): opt-in per backend, each entry has a `name` and an optional `backendHeader` to rename it. No `forwardHeaders` means no identity is propagated to that backend.

  ```yaml
  forwardHeaders:
    - name: X-Atlassian-Jira-Personal-Token
    - name: Authorization
      backendHeader: X-User-Token
  ```

- **When forwarding is enough:** personal-access-token passthrough, or a corporate JWT validated at the perimeter and forwarded to internal tools that trust the same IdP. The gateway stays stateless.
- **When OAuth is needed instead:** crossing IdP boundaries (RFC 8693 token exchange), external SaaS with long-lived tokens that need storage/refresh/revocation, and interactive clients.
- **Caveats stated by the docs:** keep inbound authentication at the front door; forward identity headers only to backends inside the trust perimeter. The gateway checks *access* but does **not** validate the forwarded credential; the backend does.

### 2.8 Configuration model

**Kubernetes**

| Resource | Role |
|---|---|
| `MCPRoute` | `parentRefs` (Gateway), `path`, `backendRefs[]` (each with `toolSelector`, `securityPolicy`, `forwardHeaders`), route-level `securityPolicy` (OAuth, authorization rules) |
| `Backend` (`gateway.envoyproxy.io`) | `spec.endpoints.fqdn.hostname` / `.port` |
| `Secret` | API keys referenced by `secretRef` |

Example from the announcement post (API group is `aigateway.envoyproxy.io/v1alpha1`):

```yaml
apiVersion: aigateway.envoyproxy.io/v1alpha1
kind: MCPRoute
metadata:
  name: mcp-route
spec:
  parentRefs:
    - name: aigw-run
      kind: Gateway
  backendRefs:
    - name: github
      toolSelector:
        includeRegex: [".*pull_requests?.*"]
      securityPolicy:
        apiKey:
          secretRef:
            name: github-access-token
  securityPolicy:
    oauth:
      issuer: "https://auth-server.example.com"
      protectedResourceMetadata:
        resource: "http://localhost:1975/mcp"
        scopesSupported: ["profile", "email"]
```

**Standalone**

```shell
aigw run --mcp-config mcp-servers.json
aigw run --mcp-json '{"mcpServers":{"context7":{"type":"http","url":"..."}}}'
```

Each server needs a `url`; `headers` (with `${VAR}` substitution) and `includeTools` are optional.

### 2.9 Observability

OpenTelemetry tracing, Prometheus metrics, and access logs that can carry MCP metadata. This is the same stack used for LLM traffic. Specific MCP metric names are **not documented** on the pages read.

### 2.10 Verification tooling

MCP Inspector against the gateway:

```shell
npx @modelcontextprotocol/inspector@0.16.8 --cli http://localhost:1975/mcp --method tools/list
```

## 3. Request flow

Marked **[doc]** where the docs state it, **[inferred]** where this is my reading of the design. The design post does not detail `tools/list`, `tools/call`, or SSE-merge internals.

```
client ──HTTPS──▶ /mcp
  1. authn/authz: OAuth / API key / JWT rules              [doc]
  2. initialize  ─▶ gateway opens a session on each backend [doc]
  3. wrap upstream sessions into one encrypted session ID   [doc]  ─▶ returned to client
  4. tools/list  ─▶ merge backends, prefix names, apply toolSelector   [inferred from prefixing + filtering docs]
  5. tools/call  ─▶ route by prefix, add creds / forwardHeaders        [inferred]
  6. server notifications ─▶ merged SSE stream, event IDs rebuilt      [doc]
  7. reconnect with Last-Event-ID                            [doc]
```

## 4. Capability summary

| Capability | Status | Source |
|---|---|---|
| Streamable HTTP transport | Supported | Capability page |
| stdio transport | Not documented | — |
| Tools / prompts / resources / notifications | Stated as supported | Capability page |
| Server-to-client (bi-directional) requests | Stated as supported | Capability page |
| Multi-server aggregation, prefixed tool names | Supported | Capability page |
| Tool allowlists (exact / regex) | Supported | Capability page |
| OAuth (PKCE, protected resource metadata) | Supported | Announcement post |
| API key and JWT / CEL / tool-level authz | Supported | Capability page |
| Per-user identity via header forwarding | Supported | Header-forwarding post |
| Stateless horizontal scaling | Supported (encrypted session IDs) | Traffic-routing post |
| OTel tracing / Prometheus metrics | Supported | Capability page |
| MCP-specific quotas / rate limits | Not documented | — |
| Sampling / elicitation / roots specifics | Not documented | — |

## 5. Applied usage

Agent Router is a **design reference** here; velari-suite does not run `aigw` or Envoy. For reference, Agent Router itself runs standalone (`aigw run --mcp-config mcp-servers.json`, serving `http://localhost:1975/mcp`) or on Kubernetes (`MCPRoute`, `Backend`, `Secret`).

**What we take from it** (see [plan-p0-p1.md](plan-p0-p1.md) for the component-by-component mapping and phases):

- **Aggregation + prefixing:** one endpoint in front of many backends, with tool names namespaced by backend.
- **Per-backend tool allowlists** and **static upstream headers**.
- **Inbound authentication** at the gateway, so it is never an open proxy.
- Later: per-client identity forwarding, tool-level authz, OAuth, observability, and stateless sessions.

**Existing velari code the gateway builds on:**

- `packages/velari-ai/velari_ai/integrations/fastmcp/server.py` (`MCPServer`): base for the gateway server, and a backend for testing.
- `integrations/fastmcp/client_fastmcp.py`: `FastMCPClient` talks to the gateway by URL; `MultiServerMCPClient` does the same aggregation **client-side**, which the gateway moves server-side.
- Examples and tests: `examples/ai/mcp/`, `examples/_conf/mcp/`, `tests/ai/mcp/`.

## 6. Open questions and caveats

- **stdio backends:** not documented for Agent Router. Our gateway is not bound by that: FastMCP's `MCPConfig` can aggregate stdio backends, to be confirmed in Phase 0.
- **MCP features beyond tools:** the docs claim prompts, resources, and bi-directional requests, but sampling, elicitation, and roots behavior is unverified.
- **Governance of MCP traffic:** no MCP-specific rate limits or quotas are documented. The LLM gateway's token quotas do not obviously apply.
- **API maturity:** the example uses `v1alpha1`, and the docs also mention a stable `v1beta1`. This is the same discrepancy noted in the README. Only relevant as a reference, since we do not deploy Agent Router.
- **Roadmap:** only a general commitment to evolve alongside the MCP spec; there are no dated items.
- **Evidence level:** documentation only. Behavior such as prefix format edge cases or session-expiry handling has not been exercised.
- **Possible follow-up:** a gap analysis of velari's MCP client/server code against this decomposition.

## 7. References

- [MCP Gateway capability page](https://theagentrouter.ai/docs/capabilities/mcp/)
- [Announcing MCP support](https://theagentrouter.ai/blog/mcp-implementation)
- [The reality and performance of MCP traffic routing](https://theagentrouter.ai/blog/mcp-in-envoy-ai-gateway)
- [Multi-user MCP: per-user identity at the gateway layer](https://theagentrouter.ai/blog/multi-user-mcp-header-forwarding)
- [`aigw run` CLI](https://theagentrouter.ai/docs/cli/aigwrun)
