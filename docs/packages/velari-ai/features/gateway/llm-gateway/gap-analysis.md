# LLM Gateway Gap Analysis: velari-suite vs. Agent Router

Compares velari-suite's in-process `LLMGateway` with Agent Router's **LLM gateway** only. Agent Router is a **design reference**: we build any closures in our own Python gateway and do not deploy Agent Router or Envoy. The MCP Gateway and agent-level features are out of scope. See [../agent-router.md](../agent-router.md) for the general breakdown.

## 1. Scope and method

- **Baseline (velari):** `packages/velari-ai/velari_ai/infra/gateway/llm/**` — `gateway.py`, `registry.py`, `adapters/`, `middleware/`, `schemas/`, plus `integrations/{openai,anthropic}/client.py`. Read in full.
- **Reference (Agent Router):** the Envoy/ExtProc LLM data path, as described in the [capability docs](https://theagentrouter.ai/docs/capabilities/). Docs pages were read; source code was **not**, and nothing was executed.
- **Framing:** what velari lacks vs. Agent Router, plus where velari is ahead. Both are different kinds of thing: velari is a *library* linked into one Python app; Agent Router is a *proxy* shared by many apps.

| Rating | Meaning |
|---|---|
| **Parity** | Equivalent capability |
| **Partial** | Some support, materially narrower |
| **Gap** | velari has nothing comparable |
| **N/A** | Not applicable to an in-process library by design |

| Close via | Meaning |
|---|---|
| **Gateway layer** | Cross-cutting concern that Agent Router handles at the proxy; we build it into `LLMGateway` / its middleware, modeled on Agent Router |
| **Adapter layer** | Per-provider or request/response fidelity concern; belongs in the adapters and schemas |
| **Either** | Reasonable in both layers |

## 2. Summary

| Area | Rating | Close via |
|---|---|---|
| API surface | Partial | Adapter layer (Responses API, fidelity) / Gateway layer (images, audio, rerank) |
| Provider breadth | Gap (2 chat vs. 16) | Adapter layer |
| Request/response fidelity | Partial (real defects) | Adapter layer |
| Routing and resilience | Gap | Gateway layer |
| Cost, quotas, rate limits | Gap | Gateway layer |
| Credentials and security | Partial | Gateway layer |
| Observability | Partial | Either |
| Policy middleware | Ahead | Gateway layer |
| Inference optimization | N/A | — |

1. velari is a thin, well-typed adapter layer. Agent Router is an operations and policy plane. They are complementary, not competing.
2. Nearly every large gap (failover, quotas, credentials, provider breadth) is a **gateway-layer** concern. Agent Router shows what a complete version looks like; we would build the pieces we need into `LLMGateway` and its middleware (whose docstring already reserves seams for retry, rate-limit, cache, and tracing).
3. Some gaps are in the adapters and schemas themselves: tool-call message fidelity, multimodal input, streaming metrics, and the Responses API. Those are **adapter-layer** items, independent of any gateway design.
4. velari is ahead on typed structured output, local embeddings, and app-level compliance policy.

## 3. Capability matrix

### 3.1 API surface

| Capability | Agent Router | velari | Rating | Close via |
|---|---|---|---|---|
| Chat completions (+ streaming) | `POST /v1/chat/completions` | `chat/achat/stream/astream` | Parity | — |
| Embeddings | `POST /v1/embeddings` (non-streaming) | `embed()` / `embedding_adapter()` | Parity | — |
| Responses API | `POST /v1/responses` (+ streaming, input-token count) | Self-noted "remaining known gap" (`adapters/base.py`) | Gap | Adapter layer |
| Legacy completions | `POST /v1/completions` | None | Gap (low value) | Skip |
| Image generation | `POST /v1/images/generations` | None | Gap | Gateway layer |
| Audio transcription/translation | `/v1/audio/*` | None | Gap | Gateway layer |
| Rerank | `POST /cohere/v2/rerank` | None | Gap | Gateway layer |
| Token counting / tokenize | `/anthropic/v1/messages/count_tokens`, `/tokenize` | None (usage reported only after the call) | Gap | Gateway layer |
| Anthropic-native Messages | `POST /anthropic/v1/messages` | Via `AnthropicAdapter` (SDK, not an endpoint) | Parity (different shape) | — |
| Model listing | `GET /v1/models` | None | Gap (low value) | Skip |

### 3.2 Providers

| Capability | Agent Router | velari | Rating | Close via |
|---|---|---|---|---|
| Chat providers | 16 (OpenAI, Azure OpenAI, Gemini, Vertex, Bedrock, Mistral, Cohere, Groq, Together, DeepInfra, DeepSeek, Hunyuan, SambaNova, Grok, TARS, Anthropic) | 2 (OpenAI, Anthropic) — `registry._DEFAULT_ADAPTERS` | Gap | Adapter layer |
| Cross-provider translation | Yes (e.g. Anthropic-format to Bedrock Converse) | Per-adapter, hand-written | Partial | Adapter layer |
| Embedding providers | OpenAI-compatible backends | OpenAI + local HuggingFace/SentenceTransformers | Ahead (local models) | — |
| Registered provider names | Config-driven | `ProviderName` enum has 4 values | Partial | Adapter layer |

### 3.3 Request/response fidelity

| Capability | Agent Router | velari | Rating | Close via |
|---|---|---|---|---|
| Multi-turn tool calls | Full OpenAI/Anthropic message shapes | `_to_plain_messages` (`adapters/base.py`) forwards only `role` + `content`; `tool_calls` and `tool_call_id` are dropped, so a TOOL-role reply cannot be linked to its call | **Gap (defect)** | Adapter layer |
| Multimodal input | Audio/video/image inputs on chat | `GatewayMessage.content: str` only | Gap | Adapter layer |
| Structured output | JSON schema | `response_model` for chat; **not** supported in `stream()` | Partial | Adapter layer |
| Reasoning / `thinking` | Unified `thinking` field translated per provider | Only via raw `parameters` passthrough | Partial | Either |
| Vendor extension fields | Inline fields applied after translation (e.g. Gemini `safetySettings`) | `parameters` passthrough, no translation layer | Partial | Either |
| Prompt caching | Unified `cache_control` for Anthropic, Vertex-Claude, Bedrock-Claude (≥1,024 tokens, ≤4 breakpoints) | None | Gap | Either |
| Streaming usage / latency | Token usage, TTFT, and time-per-output-token per stream | `_to_chat_result_chunk` (`integrations/openai/client.py`) hard-codes `total_tokens=0` and `latency_sec=0.0` on each chunk | **Gap (defect)** | Adapter layer |

### 3.4 Routing and resilience

| Capability | Agent Router | velari | Rating | Close via |
|---|---|---|---|---|
| Provider fallback | Priority-ordered `backendRefs`; triggers on connect-failure, 5xx, health-check failure | One `provider:model` per call; no fallback | Gap | Gateway layer |
| Retry / backoff / per-retry timeout | `BackendTrafficPolicy` (numRetries, backoff 100ms–10s, per-retry timeout) | None in the gateway; only SDK defaults | Gap | Gateway layer |
| Stream idle timeout + failover | v1.1.0 | None | Gap | Gateway layer |
| Model-name virtualization | `modelNameOverride` + header `x-ai-eg-model`; one logical name to many provider names | `ModelConfig.provider`/`.model` used verbatim | Gap | Either |
| Weighted / priority routing | Yes | None | Gap | Gateway layer |

`middleware/base.py` lists "retry, rate-limit, cache, tracing" as intended `GatewayMiddleware` seams, but only `ComplianceDisclaimerMiddleware` ships.

### 3.5 Cost, quotas, rate limits

| Capability | Agent Router | velari | Rating | Close via |
|---|---|---|---|---|
| Per-call usage reporting | Token counts on metrics | `UsageMetrics` on each response | Parity (non-streaming) | — |
| Token budgets | `QuotaPolicy`: per-model budgets, per-tenant header buckets, 1s/1m/1h/1d windows, 429 on exceed, shadow mode | None | Gap | Gateway layer |
| Cost model | CEL expressions over input / output / cached / cache-creation / reasoning tokens | No cost calculation | Gap | Either |
| Usage-based rate limiting | Token-based limiting on requests | None | Gap | Gateway layer |

### 3.6 Credentials and security

| Capability | Agent Router | velari | Rating | Close via |
|---|---|---|---|---|
| Upstream credentials | Central: K8s secrets; short-lived AWS (OIDC→STS), Azure (Entra), GCP (workload federation); per-request creds (v1.1.0) | `api_key` via kwargs / `model_config.extra`, held per process | Partial | Gateway layer |
| Client authn/z to the gateway | Envoy Gateway security policies | N/A (library) | N/A | — |

### 3.7 Observability

| Capability | Agent Router | velari | Rating | Close via |
|---|---|---|---|---|
| Metrics | OTel GenAI: `gen_ai.client.token.usage`, `gen_ai.server.request.duration`, `gen_ai.server.time_to_first_token`, `gen_ai.server.time_per_output_token`; labels for operation/provider/model | `PerfMetrics.latency_sec` + `UsageMetrics` on each response; no TTFT; no exporter | Partial | Either |
| Distributed tracing | OTel GenAI tracing | `velari_ai/ai/tracing/trace.py` exists but nothing under `infra/` references it (the only "tracing" hit is a docstring) | Gap | Either |
| Access logs with model + tokens | Envoy access logs | None | Gap | Gateway layer |

### 3.8 Policy, middleware, and infrastructure

| Capability | Agent Router | velari | Rating | Close via |
|---|---|---|---|---|
| Header/body mutation | Yes | `GatewayMiddleware.before_model` can rewrite the typed request | Parity (different layer) | — |
| App-level compliance policy | Not provided | `ComplianceDisclaimerMiddleware` | Ahead | — |
| Middleware on embeddings | N/A | Not applied to `embed()` (documented as "this iteration") | Partial | Adapter layer |
| Self-hosted inference routing | `InferencePool` + endpoint picker | None | N/A | — |
| Multi-tenancy, scaling, Helm/CRDs | Yes | N/A (library) | N/A | — |

## 4. Where velari is ahead or different

- **Typed unified contract:** Pydantic `GatewayRequest` / `GatewayResponse` with `model`, `metrics`, and `response` scopes, and a `raw` escape hatch.
- **Structured output** via `response_model`, including Anthropic's forced-tool approach.
- **Local embeddings** (SentenceTransformers/HuggingFace) plus the DataFrame embedding pipeline. Agent Router proxies remote backends and has no equivalent.
- **App-level policy middleware** such as the compliance disclaimer, which is application logic, not traffic policy.
- **Zero infrastructure:** no network hop, and trivially testable with `monkeypatch` fakes.

## 5. Prioritized gap list

| # | Gap | Impact | Close path | Effort |
|---|---|---|---|---|
| 1 | Multi-turn tool-call messages dropped (`_to_plain_messages`) | High: breaks tool-calling conversations | Adapter layer | S |
| 2 | Streaming reports zero usage/latency | High: metrics wrong for streamed calls | Adapter layer | S |
| 3 | No retry / timeout / fallback | High: single provider outage fails the call | Gateway layer (retry/fallback middleware) | S–M |
| 4 | No token budgets / rate limits / cost model | High for shared or multi-tenant use | Gateway layer | M |
| 5 | Provider breadth (Bedrock, Azure, Vertex, etc.) | Medium | Adapter layer (new provider adapters, or an OpenAI-compatible adapter with a configurable `base_url`) | S |
| 6 | No OTel metrics/tracing wired to the gateway | Medium | Either (wire `ai/tracing`; model metric names on Agent Router's OTel GenAI set) | M |
| 7 | Multimodal content | Medium | Adapter layer | M |
| 8 | Responses API mode | Medium | Adapter layer | M |
| 9 | Prompt caching, `thinking`, vendor extension fields | Low–Medium | Either | M |
| 10 | Model-name virtualization | Low–Medium | Either | S–M |
| 11 | Images / audio / rerank / token counting | Low (no current need) | Gateway layer | — |

**Decision rule:** quotas, credentials, failover, and access logging are gateway-layer work, using Agent Router as the reference design. Provider breadth, typing, fidelity, and structured output are adapter-layer work. Compliance stays app-level middleware.

## 6. Verification spikes and open questions

1. **OpenAI-compatible providers.** `OpenAIClient` forwards `**kwargs` through `GatewayAdapterMixin._client_kwargs` to the SDK, so a `base_url` should pass through, which would cover OpenAI-compatible providers (Groq, Together, DeepSeek, vLLM, etc.) with little code. **Unverified.**
2. **Tool-call defect.** Write a test that sends an ASSISTANT message with `tool_calls` and a TOOL reply, and confirm both fields are lost (gap #1). Fix as its own change.
3. **Streaming metrics.** Confirm gap #2 with a live streamed call before changing anything.
4. **Streaming finish reasons.** Check that `finish_reason` mapping holds on streamed chunks (the adapters default to `FinishReason.STOP` on chunks).
5. **Adjacent finding (not analyzed further):** `LLMGateway.stream()`/`astream()` run `after_model` on **every chunk**, so `ComplianceDisclaimerMiddleware` would append the disclaimer to each chunk. Worth a separate look.
6. **Existing helper to reuse:** `examples/_conf/gateway/gateway.yaml` already carries provider/model config, so a `base_url` entry there is the natural switch for testing an OpenAI-compatible provider.

## 7. Caveats

- **API version:** Agent Router's API reference page says `v1alpha1`, while the release notes say v1.0.0 has a stable `v1beta1` control-plane API. The docs disagree; verify against the CRDs before relying on either. (The [README](../agent-router.md) has been updated to match.)
- Findings on Agent Router come from documentation pages, not source code or a running instance.
- Findings on velari come from reading source; none were exercised at runtime yet (see §6).

## 8. References

- [Supported endpoints](https://theagentrouter.ai/docs/capabilities/llm-integrations/supported-endpoints) · [Providers](https://theagentrouter.ai/docs/capabilities/llm-integrations/supported-providers) · [Extension fields](https://theagentrouter.ai/docs/capabilities/llm-integrations/vendor-specific-fields) · [Prompt caching](https://theagentrouter.ai/docs/capabilities/llm-integrations/prompt-caching)
- [Provider fallback](https://theagentrouter.ai/docs/capabilities/traffic/provider-fallback) · [Quota policy](https://theagentrouter.ai/docs/capabilities/traffic/quota-policy) · [Usage-based rate limiting](https://theagentrouter.ai/docs/capabilities/traffic/usage-based-ratelimiting) · [Model name virtualization](https://theagentrouter.ai/docs/capabilities/traffic/model-name-virtualization)
- [Metrics](https://theagentrouter.ai/docs/capabilities/observability/metrics) · [Tracing](https://theagentrouter.ai/docs/capabilities/observability/tracing) · [Upstream auth](https://theagentrouter.ai/docs/capabilities/security/upstream-auth) · [Inference optimization](https://theagentrouter.ai/docs/capabilities/inference/)
