# Run locally:
#   uv run uvicorn velari_ai.services.svc_embed:app --reload --port 8002
#   uv run python -m velari_ai.services.svc_embed
# Example entrypoint (reuses the server instance built below):
#   uv run python examples/services/start_services.py start vector
# Note: running this file directly by path does NOT work — its relative imports require being
# loaded as part of the velari_ai package, via one of the -m/uvicorn/example forms above.

from    __future__ import annotations
import  os
import  logging
import  threading
from    contextlib import asynccontextmanager
from    fastapi    import APIRouter, Depends, FastAPI, Request
from    typing     import Dict, List, Optional, Tuple
# specific modules
from    velari_core.core                                 import read_root_dir
from    velari_core.integrations.fastapi.exceptions      import InvalidPayloadException, ServerException, ServiceException, raise_exception
from    velari_core.integrations.fastapi.routers.route   import router as core_router
from    velari_core.integrations.fastapi.server          import Server
# package modules
from    ..integrations.stf.client import SentenceTransformerClient
from    .schema import embeddings

logger = logging.getLogger(__name__)


class ModelPool(object):
    """Embedding models for the service: a default loaded eagerly, others loaded on demand.

    Args:
        default_model (str): Hub id or local path loaded at construction; never evicted.
        max_cached (int): Cap on on-demand models kept in memory; the least recently used is evicted first.

    Examples:
        >>> pool = ModelPool("sentence-transformers/all-mpnet-base-v2", max_cached=2)
        >>> name, client = pool.get("sentence-transformers/all-MiniLM-L6-v2")
        >>> pool.loaded
        ['sentence-transformers/all-mpnet-base-v2', 'sentence-transformers/all-MiniLM-L6-v2']
    """
    def __init__(self, default_model: str, max_cached: int) -> None:
        self._default = default_model
        self._max_cached = max_cached
        self._default_client = SentenceTransformerClient(default_model)
        # Guards `_extra` only, so a slow on-demand load never blocks default-model requests.
        # Insertion order doubles as recency: a hit is popped and re-inserted at the end.
        self._extra: Dict[str, SentenceTransformerClient] = {}
        self._lock = threading.Lock()

    @property
    def default(self) -> str:
        return self._default

    @property
    def loaded(self) -> List[str]:
        return [self._default, *self._extra]

    def get(self, model: Optional[str] = None) -> Tuple[str, SentenceTransformerClient]:
        """Resolve `model` (default when omitted) to its loaded client, loading it if needed.

        Args:
            model (Optional[str]): Hub id or local path; omit for the default model.

        Returns:
            Tuple[str, SentenceTransformerClient]: The resolved model name and its client.

        Raises:
            InvalidPayloadException: If `model` can't be found or downloaded.
            ServiceException: If `model` was found but failed to load.
        """
        name = model or self._default
        if name == self._default:
            return name, self._default_client
        with self._lock:
            client = self._extra.pop(name, None) or self._load(name)
            self._extra[name] = client
            while len(self._extra) > self._max_cached:
                evicted = next(iter(self._extra))
                del self._extra[evicted]
                logger.info(f"Evicted model {evicted!r} (cache cap {self._max_cached})")
        return name, client

    def _load(self, name: str) -> SentenceTransformerClient:
        try:
            client = SentenceTransformerClient(name)
            logger.info(f"Loaded model {name!r}")
            return client
        except (OSError, ValueError) as e:
            logger.error(f"model {name!r} not found: {e}")
            raise_exception(InvalidPayloadException, f"unknown or unavailable model {name!r}: {e}")
        except Exception as e:
            logger.error(f"failed to load model {name!r}: {e}")
            raise_exception(ServiceException, f"failed to load model {name!r}: {e}")


def get_pool(request: Request) -> ModelPool:
    return request.app.state.models


router = APIRouter()


@router.post(
    "/embed",
    tags                 = ["embeddings"],
    summary              = "Embed texts",
    description          = "Embeds `texts` with the default model, or `model` if given (cached after first use). `objective` and `options` tune the encoding.",
    response_model       = embeddings.EmbedResponse,
    response_description = "One normalized vector per input text, in order",
)
def embed(body: embeddings.EmbedRequest, pool: ModelPool = Depends(get_pool)) -> embeddings.EmbedResponse:
    name, client = pool.get(body.model)
    try:
        result = client.embed(body.texts, body.objective, **body.options)
    except ValueError as e:
        logger.error(f"embed rejected for model {name!r}: {e}")
        raise_exception(InvalidPayloadException, str(e))
    except Exception as e:
        logger.error(f"embed failed for model {name!r}: {e}")
        raise_exception(ServerException, str(e))
    usage = result.metrics.usage
    return embeddings.EmbedResponse(
        model       = name,
        objective   = body.objective,
        embeddings  = result.result.embeddings,
        usage       = embeddings.EmbedUsage(input_tokens=usage.input_tokens, total_tokens=usage.total_tokens),
        latency_sec = round(result.metrics.perf.latency_sec, 3),
    )


@router.post(
    "/tokenize",
    tags                 = ["embeddings"],
    summary              = "Count tokens",
    description          = "Counts each text's tokens under the default model's tokenizer, or `model`'s if given, and flags texts that exceed its `max_seq_length`.",
    response_model       = embeddings.TokenizeResponse,
    response_description = "One token count per input text, in order",
)
def tokenize(body: embeddings.TokenizeRequest, pool: ModelPool = Depends(get_pool)) -> embeddings.TokenizeResponse:
    name, client = pool.get(body.model)
    try:
        limit  = client.max_seq_length
        counts = [embeddings.TokenCount(n_tokens=n, truncated=n > limit) for n in client.count_tokens(body.texts)]
    except Exception as e:
        logger.error(f"tokenize failed for model {name!r}: {e}")
        raise_exception(ServerException, str(e))
    return embeddings.TokenizeResponse(model=name, max_seq_length=limit, counts=counts)


@router.get(
    "/models",
    tags                 = ["embeddings"],
    summary              = "Loaded models",
    description          = "Returns the default model and every model currently held in memory.",
    response_model       = embeddings.ModelsResponse,
    response_description = "Default and currently loaded models",
)
def models(pool: ModelPool = Depends(get_pool)) -> embeddings.ModelsResponse:
    return embeddings.ModelsResponse(default=pool.default, loaded=pool.loaded)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    cfg = app.state.settings.cfg.embedding
    logger.info(f"Loading default model {cfg.default_model!r}...")
    app.state.models = ModelPool(cfg.default_model, max_cached=cfg.max_cached_models)
    yield
    logger.info("Shutting down embedding service...")

_server = Server.from_yaml(
    os.path.join(read_root_dir(), "config", "services", "vector_services.yaml"),
    lifespan = _lifespan,
)

_server.register_router(core_router)
_server.register_router(router)
app = _server.app


if __name__ == "__main__":
    _server.run()
