from    __future__ import annotations
from    typing import Any, Dict, List, Optional
# specific modules
from    velari_core.core.services.client import HttpClient
# package modules
from    ..ai import types
from    ..ai.schemas.response import PerfMetrics, UsageMetrics
from    ..ai.schemas.embeddings import EmbeddingObjective, EmbeddingResult, EmbeddingVectors
from    .schema.embeddings import ModelsResponse, TokenizeResponse


class EmbeddingServiceClient(HttpClient):
    """Typed `HttpClient` for the embedding service in `svc_embed.py`, returning a plain `EmbeddingResult`.

    Inherits `HttpClient`'s `get`/`post`, `connect()`, `close()` and context-manager support.

    Args:
        base_url (str): Service root, e.g. `http://localhost:8002`.
        timeout (float): Per-request timeout in seconds; raise it if requests may trigger a first-time model load.

    Examples:
        >>> client = EmbeddingServiceClient("http://localhost:8002")
        >>> result = client.embed(["Summarize the top 3 open support tickets for customer ORG-4471."])
        >>> len(result.result.embeddings[0])
        768
    """
    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        super().__init__(base_url=base_url)
        self._timeout = timeout

    def embed(
        self,
        texts:     List[str],
        model:     Optional[str] = None,
        objective: Optional[EmbeddingObjective] = None,
        options:   Optional[Dict[str, Any]] = None,
    ) -> EmbeddingResult:
        """Embed `texts` via the service.

        Args:
            texts (List[str]): Texts to embed; must be non-empty.
            model (Optional[str]): Hub id or local path; omit for the service's default model.
            objective (Optional[EmbeddingObjective]): Query/document encoding for retrieval; omit for symmetric.
            options (Optional[Dict[str, Any]]): Encode settings the service allows: `batch_size`, `truncate_dim`, `prompt_name`.

        Returns:
            EmbeddingResult: One vector per text, plus latency and token usage.

        Raises:
            httpx.HTTPError: If the request fails or the service rejects it (e.g. 400 for an unknown model).
        """
        payload: Dict[str, Any] = {"texts": texts}
        if model:
            payload["model"] = model
        if objective:
            payload["objective"] = str(objective)
        if options:
            payload["options"] = options
        data = self.post("/embed", json=payload, timeout=self._timeout).json()
        return EmbeddingResult(
            result=EmbeddingVectors(embeddings=data["embeddings"]),
            metrics=types.ProviderMetrics(
                perf=PerfMetrics(latency_sec=data["latency_sec"]),
                usage=UsageMetrics(
                    input_tokens=data["usage"]["input_tokens"],
                    total_tokens=data["usage"]["total_tokens"],
                ),
            ),
        )

    def models(self) -> ModelsResponse:
        """List the service's default model and the models currently loaded.

        Returns:
            ModelsResponse: The `default` model name and every `loaded` one.

        Raises:
            httpx.HTTPError: If the request fails.

        Examples:
            >>> client = EmbeddingServiceClient("http://localhost:8002")
            >>> client.models().default
            'sentence-transformers/all-mpnet-base-v2'
        """
        return ModelsResponse.model_validate(self.get("/models", timeout=self._timeout).json())

    def tokenize(self, texts: List[str], model: Optional[str] = None) -> TokenizeResponse:
        """Count `texts`' tokens under the service's tokenizer, to check what `embed()` would truncate.

        Args:
            texts (List[str]): Texts to count; must be non-empty.
            model (Optional[str]): Hub id or local path; omit for the service's default model.

        Returns:
            TokenizeResponse: The model's `max_seq_length` and one `TokenCount` per text.

        Raises:
            httpx.HTTPError: If the request fails or the service rejects it (e.g. 400 for an unknown model).

        Examples:
            >>> client = EmbeddingServiceClient("http://localhost:8002")
            >>> report = client.tokenize(["Export the Q3 churn analysis report to CSV"])
            >>> [c.truncated for c in report.counts]
            [False]
        """
        payload: Dict[str, Any] = {"texts": texts}
        if model:
            payload["model"] = model
        return TokenizeResponse.model_validate(self.post("/tokenize", json=payload, timeout=self._timeout).json())
