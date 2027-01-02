# Agent Router

Breakdown of [Agent Router](https://aaif.io/projects/agent-router) — what it is, what it does, and where it is heading. It is used here as a **design reference** for building velari-suite's own gateways in Python; we do not deploy Agent Router or Envoy.

## 1. Overview

Agent Router is an open-source **control plane for AI and agent traffic**, built on [Envoy](https://envoyproxy.io) and [Envoy Gateway](https://gateway.envoyproxy.io). Applications get one OpenAI-compatible API for every model and tool (hosted providers, self-hosted inference, MCP servers); platform teams keep credentials, routing, quotas, failover, and usage attribution in one place. Tagline: *"Agent Router controls. Envoy carries."*

| Attribute | Value |
|---|---|
| Formerly | Envoy AI Gateway (same code, maintainers, cadence) |
| Governance | Agentic AI Foundation (AAIF) project, LF Projects; initiated by engineers at Bloomberg and Tetrate |
| Production users (per AAIF page) | Bloomberg, Tencent Cloud, Nutanix |
| License / language | Apache-2.0 / Go |
| Repo | [theagentrouter/agent-router](https://github.com/theagentrouter/agent-router) (~2.1k stars, ~379 forks) |
| Latest release | v1.1.0 (2026-08-21); GA v1.0.0 on 2026-06-23 |

## 2. Capabilities

- **Unified OpenAI-compatible API** across 16 providers with cross-provider translation: OpenAI, Azure OpenAI, Google Gemini, Vertex AI, AWS Bedrock, Mistral, Cohere, Groq, Together AI, DeepInfra, DeepSeek, Hunyuan, SambaNova, Grok, Tetrate Agent Router Service, Anthropic.
- **MCP gateway** — authorization-aware tool listing, hostname routing, CEL-based backend selection.
- **Credential management** — centralized upstream credentials plus per-request upstream credentials (v1.1.0).
- **Traffic control** — token counting across providers, quota-aware and global rate limiting, provider failover, stream-idle-timeout failover.
- **Modalities** — multimodal and audio (transcription/translation) endpoints.
- **Observability** — optional OpenTelemetry GenAI tracing.
- **Multi-tenancy** — hostname-based routing on Envoy Gateway.
- **Two-tier gateway pattern** — Tier One: central entry (auth, top-level routing, global rate limits). Tier Two: ingress to a self-hosted model cluster with endpoint-picker support for inference optimization.

## 3. Architecture

```
                         ┌───────────── Tier One Gateway ─────────────┐
 apps / agents ──OpenAI──▶  auth · routing · global rate limit · quota │──▶ hosted providers (OpenAI, Anthropic, Bedrock, ...)
   (SDKs, CLIs)          │                                            │──▶ MCP servers (tools)
                         └───────────────────┬────────────────────────┘
                                             ▼
                                   Tier Two Gateway
                            endpoint picker ─▶ self-hosted models
```

- Kubernetes CRDs in the `aigateway.envoyproxy.io` group: `AIGatewayRoute`, `AIServiceBackend`, `BackendSecurityPolicy`.
- CLI `aigw` (standalone mode); namespace `envoy-ai-gateway-system`; Helm charts.
- Rename caveat: CRDs, images (`docker.io/envoyproxy/ai-gateway-*`), Helm charts, and the Go module path are **unchanged** — only the repo and website moved.
- Repo layout: `api/ cmd/ internal/ examples/ manifests/ site/ tests/ tools/`.

## 4. Applied Usage

*How Agent Router itself is used (for reference):*

**Local / standalone**

```shell
OPENAI_API_KEY=sk-your-key aigw run
# point any OpenAI-compatible client at http://localhost:1975/v1
```

**Kubernetes** — deploy on Envoy Gateway via the [Getting Started guide](https://theagentrouter.ai/docs/getting-started/).

**Relevance to velari-suite.** `velari-ai` already ships an *in-process* Python LLM gateway, which is the code Agent Router's design informs:

- `packages/velari-ai/velari_ai/infra/gateway/llm/` — `gateway.py`, `registry.py`, `adapters/{openai,anthropic,stf}`, `middleware/{compliance,core}.py`
- `examples/ai/gateway/api/gateway_cli.py`, config `examples/_conf/gateway/gateway.yaml`

| | In-process gateway (today) | Agent Router |
|---|---|---|
| Deployment | Library, no extra infra | Separate service (`aigw` / Envoy Gateway) |
| Scope | One Python app | Shared across apps, languages, teams |
| Quotas / failover / creds | Per-process, mostly not built yet | Centralized, enforced at the proxy |
| MCP tools | Local tool wiring (`velari_ai/ai/tools`) | Gateway-level routing + authz |
| App-level logic (compliance middleware) | Native | Stays in the app |

We are not putting Agent Router in front of this gateway. Instead, the gap analyses ([llm-gateway/gap-analysis.md](llm-gateway/gap-analysis.md), [mcp-gateway/reference.md](mcp-gateway/reference.md)) identify which of its capabilities to build into our own gateways.

## 5. Roadmap

**No official roadmap is published** (AAIF page, release notes, and the repo have none; `ROADMAP.md` does not exist). What is sourced is the release trajectory:

| Release | Date | Highlights |
|---|---|---|
| v0.7.0 | 2026-06-04 | Hostname routing, Anthropic→Bedrock Converse translation, audio endpoints, quota-aware rate limiting, MCP authz-aware tool listing |
| v1.0.0 (GA) | 2026-06-23 | Release notes cite a stable `v1beta1` API with semver guarantee (API reference page still says `v1alpha1` — verify), 16 providers, MCP gateway, enterprise observability |
| v1.1.0 | 2026-08-21 | Cross-provider token counting, per-request upstream creds, stream idle timeout + failover, MCP hostname routing + CEL, OTel GenAI tracing, HTTP CONNECT egress |

*Inference, not project commitments:* continued MCP/agent-traffic depth (authz, routing policy), more providers, deeper inference-optimization at Tier Two, and AAIF-driven ecosystem integration. Real direction lives in the weekly public maintainer meeting (Mondays) and the Discord.

## 6. Implementation Plan for velari-suite

We build our own gateways in Python, using Agent Router's design as the blueprint.

| Track | Status | Where |
|---|---|---|
| **MCP gateway** (Phases 0–4 on FastMCP) | Planned | [mcp-gateway/plan.md](mcp-gateway/plan.md); earlier Agent-Router-mapped P0/P1 cut: [mcp-gateway/plan-p0-p1.md](mcp-gateway/plan-p0-p1.md) |
| **Agent gateway** (framework-agnostic; LangChain/LangGraph first; Phases 0–2) | Planned | [agent-gateway/plan.md](agent-gateway/plan.md) |
| **LLM gateway** (close gaps in `infra/gateway/llm/`: tool-call fidelity, streaming metrics, retry/fallback, quotas, observability) | Gap list only; no plan yet | [llm-gateway/gap-analysis.md](llm-gateway/gap-analysis.md) §5 |

**Risks / open questions**
- Agent Router's hardest parts (encrypted stateless sessions, SSE stream merging, proxy-level failover and quotas) are non-trivial to reproduce in-process.
- Agent Router's API maturity is unclear (`v1beta1` in release notes, `v1alpha1` in the API reference); only relevant as a reference.
- Anthropic-native features vs. OpenAI-shaped translation: verify parity for what we use when extending adapters.

## 7. References

- LLM-gateway-only gap analysis: [llm-gateway/gap-analysis.md](llm-gateway/gap-analysis.md)
- MCP gateway decomposition: [mcp-gateway/reference.md](mcp-gateway/reference.md)
- MCP gateway Phase 0/1 plan: [mcp-gateway/plan-p0-p1.md](mcp-gateway/plan-p0-p1.md)
- FastMCP MCP gateway implementation plan (Phases 0–4): [mcp-gateway/plan.md](mcp-gateway/plan.md)
- Agent gateway plan (LangChain/LangGraph libraries, Phases 0–2): [agent-gateway/plan.md](agent-gateway/plan.md)

- AAIF project page: <https://aaif.io/projects/agent-router>
- GitHub: <https://github.com/theagentrouter/agent-router>
- Docs: <https://theagentrouter.ai/docs> · CLI: <https://theagentrouter.ai/docs/cli/> · Release notes: <https://theagentrouter.ai/release-notes/>
- Community: [Discord](https://discord.gg/xuxtPq43gZ), weekly meeting doc linked from the repo README
