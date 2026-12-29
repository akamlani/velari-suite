from    typing import Any, AsyncIterator, Iterator, List, Optional
# package modules
from    .adapters.base import EmbeddingAdapter
from    .middleware.base import MiddlewareChain
from    .registry import EmbeddingRegistry, ModelRegistry
from    .schemas import requests, response
from    ....ai.types import ModelConfig


class LLMGateway(object):
    """Single entry point for provider-agnostic chat and embedding calls.

    Calls return a unified `GatewayResponse`/`GatewayEmbeddingResponse`.

    A chat call flows: resolve the adapter from `model_config` -> each middleware's `before_model()`
    (in order) -> provider call -> each middleware's `after_model()` (in order). `stream()`/`astream()`
    run `after_model()` on every chunk.

    Args:
        registry (Optional[ModelRegistry]): Provider -> chat adapter resolution; defaults to
            `ModelRegistry()` (built-in OpenAI/Anthropic adapters).
        embedding_registry (Optional[EmbeddingRegistry]): Provider -> embedding adapter
            resolution; defaults to `EmbeddingRegistry()` (built-in OpenAI/HuggingFace/
            SentenceTransformers adapters).
        middleware (Optional[MiddlewareChain]): Hooks run around every chat call; defaults to an
            empty, no-op `MiddlewareChain()`. Not applied to `embed()` in this iteration.

    Examples:
        >>> redact_pii  = SensitiveDataRule(name="redact-pii", enforcement=Enforcement.MODIFY)
        >>> refund_note = DisclaimerRule(name="refund-notice", disclaimer="Refunds are subject to our return policy.")
        >>> policy      = PolicyMiddleware(request_rules=[redact_pii], response_rules=[redact_pii, refund_note])
        >>> gateway     = LLMGateway(middleware=MiddlewareChain([LoggingMiddleware(), policy]))
        >>> request     = GatewayRequest(messages=[
        ...     GatewayMessage(role=Role.SYSTEM, content="You are a customer support assistant."),
        ...     GatewayMessage(role=Role.USER, content="My SSN is 123-45-6789. Was ticket TCK-2291 approved for a refund?"),
        ... ])
        >>> result = gateway.chat(request, model_config=ModelConfig(provider="openai", model="gpt-4o-mini"))
        >>> result.response.message.content   # the provider only saw "My SSN is [REDACTED:ssn]. ..."
        'Yes, ticket TCK-2291 was approved for a refund. Refunds are subject to our return policy.'
    """
    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        embedding_registry: Optional[EmbeddingRegistry] = None,
        middleware: Optional[MiddlewareChain] = None,
    ) -> None:
        self._model_registry     = registry or ModelRegistry()
        self._embedding_registry = embedding_registry or EmbeddingRegistry()
        self._middleware         = middleware or MiddlewareChain()

    def chat(self, request: requests.GatewayRequest, model_config: Optional[ModelConfig] = None, **kwargs: Any) -> response.GatewayResponse:
        model_config = model_config or ModelConfig()
        adapter  = self._model_registry.resolve(model_config, **kwargs)
        request  = self._middleware.run_before(request)
        result   = adapter.chat(request)
        return self._middleware.run_after(result)

    async def achat(self, request: requests.GatewayRequest, model_config: Optional[ModelConfig] = None, **kwargs: Any) -> response.GatewayResponse:
        model_config = model_config or ModelConfig()
        adapter  = self._model_registry.resolve(model_config, **kwargs)
        request  = self._middleware.run_before(request)
        result   = await adapter.achat(request)
        return self._middleware.run_after(result)

    def stream(self, request: requests.GatewayRequest, model_config: Optional[ModelConfig] = None, **kwargs: Any) -> Iterator[response.GatewayResponse]:
        model_config = model_config or ModelConfig()
        adapter = self._model_registry.resolve(model_config, **kwargs)
        request = self._middleware.run_before(request)
        for result in adapter.stream(request):
            yield self._middleware.run_after(result)

    async def astream(self, request: requests.GatewayRequest, model_config: Optional[ModelConfig] = None, **kwargs: Any) -> AsyncIterator[response.GatewayResponse]:
        model_config = model_config or ModelConfig()
        adapter = self._model_registry.resolve(model_config, **kwargs)
        request = self._middleware.run_before(request)
        async for result in adapter.astream(request):
            yield self._middleware.run_after(result)

    def embed(self, texts: List[str], model_config: Optional[ModelConfig] = None, **kwargs: Any) -> response.GatewayEmbeddingResponse:
        """Embed a batch of texts, resolving the provider from `model_config`.

        Examples:
            >>> gateway = LLMGateway()
            >>> result = gateway.embed(
            ...     ["retrieval-augmented generation", "vector similarity search"],
            ...     model_config=ModelConfig(provider="openai", model="text-embedding-3-small"),
            ... )
            >>> len(result.result.embeddings)
            2
        """
        adapter = self.embedding_adapter(model_config, **kwargs)
        return adapter.embed_texts(requests.GatewayEmbeddingRequest(texts=texts))

    def embedding_adapter(self, model_config: Optional[ModelConfig] = None, **kwargs: Any) -> EmbeddingAdapter:
        """Resolve and return the `EmbeddingAdapter` itself, for callers who want the
        inherited `ProviderEmbeddings` DataFrame pipeline (`.embed(df, col)`, `.score(df,
        search_query)`, `.to_matrix(df)`) rather than `embed()`'s single-call wrapper.

        Examples:
            >>> adapter = LLMGateway().embedding_adapter(ModelConfig(provider="openai", model="text-embedding-3-small"))
            >>> df = adapter.embed(df, col="text")
        """
        model_config = model_config or ModelConfig()
        return self._embedding_registry.resolve(model_config, **kwargs)
