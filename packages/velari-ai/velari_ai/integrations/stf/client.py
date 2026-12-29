from __future__ import annotations
import  pandas as pd
from    typing                 import Any, Dict, List, Optional
from    sentence_transformers import SentenceTransformer
# specific modules
from    velari_core.core               import read_cache_dir
from    velari_evals.metrics.profiler import profile_time
# package modules
from    ...ai import types
from    ...ai.schemas.response import PerfMetrics, UsageMetrics
from    ...ai.schemas          import embeddings


class SentenceTransformerClient(object):
    """Owns everything specific to a local `sentence_transformers.SentenceTransformer` model —
    construction (with the same `cache_folder`/`trust_remote_code` defaults as
    `ProviderEmbeddingFactory.get_config()`'s HuggingFace branch in
    `integrations/langchain/models/provider.py`, without importing that module — it imports
    `langchain_core`/`langchain_openai`/`langchain_huggingface` at module scope, which would
    pull LangChain in as a hard dependency for a plain local embedding call) and embedding,
    returning a plain `EmbeddingResult` rather than a raw tensor/ndarray.

    Args:
        model_name (str): Hub id or local path; sets the speed/quality trade-off and vector size.
            Both are general-purpose English models, so pick by size and speed:
            `all-MiniLM-L6-v2` — 384-dim, 256-token limit, ~23M params; smaller and faster, good for prototyping.
            `all-mpnet-base-v2` — 768-dim, 384-token limit, ~109M params; better quality, slower, larger vectors.
            Vectors from different models aren't comparable — index and query with the same one.
        max_seq_length (Optional[int]): Token limit to apply, so `embed` truncates there and `token_report` flags it;
            needed for models that set none (e.g. `google/embeddinggemma-2`, 8192), otherwise leave unset.
        **kwargs (Any): Forwarded to `SentenceTransformer()`, merged over the `cache_folder`/
            `trust_remote_code` defaults (caller-supplied values win).

    Examples:
        >>> client = SentenceTransformerClient("all-mpnet-base-v2")
        >>> result = client.embed(["How do I reset my billing password?", "Update payment method"])
        >>> len(result.result.embeddings[0])
        768
    """
    def __init__(self, model_name: str, max_seq_length: Optional[int] = None, **kwargs: Any) -> None:
        client_kwargs: Dict[str, Any] = {
            "cache_folder": read_cache_dir(author="akamlani", app="huggingface/hub"),
            "trust_remote_code": False,
            **kwargs,
        }
        self._model = SentenceTransformer(model_name, **client_kwargs)
        if max_seq_length is not None:
            self._model.max_seq_length = max_seq_length

    @profile_time(target=lambda result: result.metrics.perf)
    def embed(
        self,
        texts:     List[str],
        objective: embeddings.EmbeddingObjective = embeddings.EmbeddingObjective.SYMMETRIC,
        **kwargs:  Any,
    ) -> embeddings.EmbeddingResult:
        """Embed `texts` with the encode method matching `objective`.

        Args:
            texts (List[str]): Texts to embed.
            objective (EmbeddingObjective): SYMMETRIC -> `encode`, QUERY -> `encode_query`, DOCUMENT -> `encode_document`.
            **kwargs (Any): Passed to the chosen method, e.g. `batch_size`, `truncate_dim`; `normalize_embeddings` defaults to True.

        Returns:
            EmbeddingResult: One normalized vector per text, plus latency and token usage.

        Examples:
            >>> client = SentenceTransformerClient("BAAI/bge-base-en-v1.5")
            >>> docs  = client.embed(["Q3 churn analysis: enterprise churn fell to 2.1%."], EmbeddingObjective.DOCUMENT)
            >>> query = client.embed(["Why did enterprise churn fall in Q3?"], EmbeddingObjective.QUERY)
        """
        # encode_query/encode_document only exist in sentence-transformers >= 5; older versions fall back to encode.
        method = {
            embeddings.EmbeddingObjective.SYMMETRIC: "encode",
            embeddings.EmbeddingObjective.QUERY:     "encode_query",
            embeddings.EmbeddingObjective.DOCUMENT:  "encode_document",
        }[objective]
        encode = getattr(self._model, method, self._model.encode)
        encode_kwargs: Dict[str, Any] = {"normalize_embeddings": True, **kwargs}
        vectors = encode(texts, **encode_kwargs)
        # No billing API to report usage, unlike OpenAI — count real (non-padding) tokens via
        # the model's own tokenizer so usage isn't a fabricated 0; embeddings have no output and
        # no separate input/output split, so input_tokens mirrors total_tokens.
        total_tokens = int(self._model.preprocess(texts)["attention_mask"].sum().item())
        return embeddings.EmbeddingResult(
            result=embeddings.EmbeddingVectors(embeddings=vectors.tolist()),
            metrics=types.ProviderMetrics(
                perf=PerfMetrics(latency_sec=0.0),
                usage=UsageMetrics(input_tokens=total_tokens, total_tokens=total_tokens),
            ),
        )

    @property
    def max_seq_length(self) -> int:
        """The token limit `embed` truncates to; raises `ValueError` if the model sets none and none was passed to the constructor."""
        limit = self._model.max_seq_length
        # Tokenizers with no configured limit report ~1e30 instead of None, and nothing is truncated.
        if limit is None or limit > 10**6:
            raise ValueError("model sets no max_seq_length; pass max_seq_length= to the client")
        return limit

    def tokenize(self, texts: List[str]) -> List[List[int]]:
        """Split each text into the model's token ids, special tokens included, as `embed` would see them before truncation.

        Args:
            texts (List[str]): Texts to tokenize; no query/document prompt is added.

        Returns:
            List[List[int]]: One id list per text, in input order. Not capped at `max_seq_length`, so a long text keeps all its ids.

        Examples:
            >>> client = SentenceTransformerClient("sentence-transformers/all-MiniLM-L6-v2")
            >>> ids = client.tokenize(["Export the Q3 churn analysis report to CSV"])
            >>> len(ids[0])
            13
        """
        # verbose=False: texts past the limit would warn "indexing errors", but these ids are only counted or inspected, never fed to the model.
        return [list(ids) for ids in self._model.tokenizer(texts, truncation=False, verbose=False)["input_ids"]]

    def count_tokens(self, texts: List[str]) -> List[int]:
        """Count each text's tokens (`len` of its `tokenize` ids); a count above `max_seq_length` means `embed` would cut the tail off.

        Args:
            texts (List[str]): Texts to count; no query/document prompt is included, so a prompted model's real count is a few tokens higher.

        Returns:
            List[int]: One count per text, in input order; not capped at `max_seq_length`.

        Examples:
            >>> client = SentenceTransformerClient("sentence-transformers/all-MiniLM-L6-v2")
            >>> client.count_tokens(["Export the Q3 churn analysis report to CSV"])
            [13]
        """
        return [len(ids) for ids in self.tokenize(texts)]

    def token_report(self, texts: List[str]) -> embeddings.TokenReport:
        """Count each text's tokens and carry the limit they are checked against, to see what `embed` would truncate.

        Args:
            texts (List[str]): Texts to count; no query/document prompt is included, so a prompted model's real count is a few tokens higher.

        Returns:
            embeddings.TokenReport: Counts plus `max_seq_length`; `.to_frame(texts)` shows them with a `truncated` flag.

        Raises:
            ValueError: If the model sets no `max_seq_length` and none was passed to the constructor.

        Examples:
            >>> client = SentenceTransformerClient("google/embeddinggemma-2", max_seq_length=8192)
            >>> manuals = ["Reset a router to factory settings", " ".join(["Safety notice."] * 5000)]
            >>> client.token_report(manuals).to_frame(manuals, preview=40)
        """
        return embeddings.TokenReport(max_seq_length=self.max_seq_length, counts=self.count_tokens(texts))

    def pipe(self, df_data: pd.DataFrame, col: str) -> pd.DataFrame:
        """Add `words` and `tokens` columns for `col`, the inputs `InfoText.calc_record_stats` needs to size each record.

        Args:
            df_data (pd.DataFrame): Records to tokenize; not mutated.
            col (str): Column of strings to tokenize.

        Returns:
            pd.DataFrame: `df_data` plus `words` (whitespace split) and `tokens` (the ids from `tokenize`, so not capped at `max_seq_length`).

        Examples:
            >>> client = SentenceTransformerClient("google/embeddinggemma-2", max_seq_length=8192)
            >>> df_manuals = pd.DataFrame({"title": ["Router reset", "Safety notice"], "body": ["Hold the reset button for 10 seconds.", "Unplug before opening."]})
            >>> df_sizes = InfoText.calc_record_stats(client.pipe(df_manuals, "body"), "body")
            >>> InfoText.calc_frame_stats(df_sizes.filter(like="_sz"))
        """
        return df_data.assign(
            words  = df_data[col].map(str.split),
            tokens = pd.Series(self.tokenize(df_data[col].tolist()), index=df_data.index),
        )
