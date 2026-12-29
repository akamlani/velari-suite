from    __future__ import annotations
from    pydantic   import BaseModel, Field, field_validator
from    typing     import Any, Dict, List, Optional
# package modules
from    ...ai.schemas.embeddings import EmbeddingObjective

MAX_BATCH_SIZE = 256


class EmbedRequest(BaseModel):
    texts:     List[str]            = Field(min_length=1)
    model:     Optional[str]        = Field(default=None, description="Hub id or local path; omit for the service's default model.")
    objective: EmbeddingObjective   = Field(default=EmbeddingObjective.SYMMETRIC, description="symmetric, query, or document encoding.")
    options:   Dict[str, Any]       = Field(default_factory=dict, description="Extra encode options: `batch_size` (1-256), `truncate_dim` (>0), `prompt_name` (str).")

    @field_validator("options")
    @classmethod
    def _check_options(cls, options: Dict[str, Any]) -> Dict[str, Any]:
        checks = {
            "batch_size":   lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= MAX_BATCH_SIZE,
            "truncate_dim": lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0,
            "prompt_name":  lambda v: isinstance(v, str) and bool(v),
        }
        unknown = sorted(set(options) - set(checks))
        if unknown:
            raise ValueError(f"unsupported options {unknown}; allowed: {sorted(checks)}")
        invalid = sorted(k for k, v in options.items() if not checks[k](v))
        if invalid:
            raise ValueError(f"invalid values for options {invalid}")
        return options


class EmbedUsage(BaseModel):
    input_tokens: int
    total_tokens: int


class EmbedResponse(BaseModel):
    model:       str
    objective:   EmbeddingObjective
    embeddings:  List[List[float]]
    usage:       EmbedUsage
    latency_sec: float


class TokenizeRequest(BaseModel):
    texts: List[str]      = Field(min_length=1)
    model: Optional[str]  = Field(default=None, description="Hub id or local path; omit for the service's default model.")


class TokenCount(BaseModel):
    n_tokens:  int
    truncated: bool = Field(description="True when `n_tokens` exceeds the model's `max_seq_length`, so the end of the text is cut off.")


class TokenizeResponse(BaseModel):
    model:          str
    max_seq_length: int
    counts:         List[TokenCount]


class ModelsResponse(BaseModel):
    default: str
    loaded:  List[str]
