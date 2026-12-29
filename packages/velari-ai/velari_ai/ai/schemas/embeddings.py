from    __future__ import annotations
import  numpy  as np
import  pandas as pd
from    dataclasses import dataclass, field
from    enum        import StrEnum, auto
from    typing      import Any, List, Optional, Union
# package modules
from    ..types import ProviderMetrics


class EmbeddingObjective(StrEnum):
    """What embedded text is for; selects the provider's query/document encoding where it has one."""
    SYMMETRIC  = auto()   # text-to-text similarity or clustering
    QUERY      = auto()   # a search question
    DOCUMENT   = auto()   # a corpus record to be retrieved


@dataclass
class EmbeddingVectors(object):
    """An embedding call's output vectors — shared by every vendor client's `EmbeddingResult`."""
    embeddings: List[List[float]]
    raw:        Optional[Any] = field(default=None)

@dataclass
class EmbeddingResult(object):
    """Plain result of one provider embedding call — returned by every vendor client's
    `create_embeddings()`/`embed()`, never a raw SDK response type.
    """
    result:  EmbeddingVectors
    metrics: ProviderMetrics

    def to_array(self) -> np.ndarray:
        """Return the vectors as an array of shape (n_texts, dim).

        Examples:
            >>> result = client.embed(["Refund request for order ORD-5521"], EmbeddingObjective.DOCUMENT)
            >>> doc_vecs = result.to_array()
            >>> scores = doc_vecs @ doc_vecs.T     # vectors are normalized, so this is cosine similarity
        """
        return np.asarray(self.result.embeddings)

    def to_frame(
        self,
        data:     Union[List[str], np.ndarray, pd.DataFrame],
        text_col: str = "text",
        emb_col:  str = "emb",
    ) -> pd.DataFrame:
        """Attach the vectors to the texts they were computed from, as a column of lists.

        Args:
            data (Union[List[str], np.ndarray, pd.DataFrame]): The embedded texts, in order; a DataFrame keeps its columns and isn't mutated.
            text_col (str): Text column name when `data` isn't a DataFrame.
            emb_col (str): Column that receives one `List[float]` per row.

        Returns:
            pd.DataFrame: `data` (or a new `text_col`) plus `emb_col`.

        Raises:
            ValueError: If `data` has a different number of rows than the result has vectors.

        Examples:
            >>> df_tickets = pd.DataFrame({"ticket": ["Invoice charged twice", "Cannot reset password"], "queue": ["Billing", "Account"]})
            >>> result = client.embed(df_tickets["ticket"].tolist(), EmbeddingObjective.DOCUMENT)
            >>> df_emb = result.to_frame(df_tickets)       # ticket, queue, emb
        """
        if len(data) != len(self.result.embeddings):
            raise ValueError(f"data has {len(data)} rows but the result has {len(self.result.embeddings)} vectors")
        df_base = data if isinstance(data, pd.DataFrame) else pd.DataFrame({text_col: [str(t) for t in data]})
        return df_base.assign(**{emb_col: self.result.embeddings})


@dataclass
class TokenReport(object):
    """Per-text token counts against a model's `max_seq_length` — what a vendor client's `embed()` would truncate.

    Args:
        max_seq_length (int): Token limit the counts are checked against.
        counts (List[int]): Token count per text, in input order.
    """
    max_seq_length: int
    counts:         List[int]

    @property
    def truncated(self) -> List[bool]:
        """Per text, whether its count exceeds `max_seq_length`, so the end of the text is cut off."""
        return [n > self.max_seq_length for n in self.counts]

    def to_frame(self, texts: List[str], preview: Optional[int] = None) -> pd.DataFrame:
        """Pair each text with its token count and truncation flag.

        Args:
            texts (List[str]): The counted texts, in order.
            preview (Optional[int]): Cut the `text` column to this many characters; omit to keep full text.

        Returns:
            pd.DataFrame: Columns `text`, `n_tokens`, `truncated`.

        Raises:
            ValueError: If `texts` has a different length than `counts`.

        Examples:
            >>> manuals = ["Reset a router to factory settings", " ".join(["Safety notice."] * 5000)]
            >>> df_tokens = client.token_report(manuals).to_frame(manuals, preview=40)
            >>> df_tokens["truncated"].tolist()
            [False, True]
        """
        if len(texts) != len(self.counts):
            raise ValueError(f"texts has {len(texts)} rows but the report has {len(self.counts)} counts")
        return (
            pd.DataFrame({"text": texts, "n_tokens": self.counts})
            .assign(
                text      = lambda d: d["text"] if preview is None else d["text"].str.slice(0, preview),
                truncated = self.truncated,
            )
        )
