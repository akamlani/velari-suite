# Content loading and indexing for retrieval usecases: report a datasource's size, or index every dataset of a usecase
# file into its own vector collection (one per dataset, named after its corpus).
#
#   uv run --extra agents python examples/ai/integrations/langchain/retrieval/retrieval_cli.py content-analysis -f config/usecases/cs/support.yaml -d faq
#   uv run --extra agents python examples/ai/integrations/langchain/retrieval/retrieval_cli.py content-analysis -f config/usecases/cs/support.yaml -d orders
#   uv run --extra agents python examples/ai/integrations/langchain/retrieval/retrieval_cli.py content-analysis \
#       -f config/usecases/research/search.yaml   # web URLs, needs network
#   uv run --extra agents python examples/ai/integrations/langchain/retrieval/retrieval_cli.py content-indexer -f config/usecases/cs/support.yaml
#   uv run --extra agents python examples/ai/integrations/langchain/retrieval/retrieval_cli.py content-indexer -f config/usecases/cs/support.yaml -d faq
#
# Run from the repo root. --dataset is required when the usecase's sources are named (cs: 'faq'/'orders').
import  numpy as np
import  pandas as pd
import  uuid
import  logging
import  typer
from    abc        import ABC, abstractmethod
from    functools  import lru_cache, partial
from    pathlib    import Path
from    typing     import Optional, Literal, List, Dict, cast

from    omegaconf     import DictConfig
from    rich.console  import Console
from    rich.table    import Table

# package modules
from    velari_core.core                                    import read_root_dir, read_env
from    velari_core.core.io.filesystem                      import Filesystem
from    velari_ai.ai.types                                  import ProviderName
from    velari_ai.integrations.langchain.chunking           import DocumentChunker
from    velari_ai.integrations.langchain.loaders.corpus     import DocumentCorpus
from    velari_ai.integrations.langchain.loaders.loader     import AutoLoader
from    velari_ai.integrations.langchain.models.provider    import ProviderEmbeddingFactory
from    velari_ai.integrations.langchain.store.vectorstore  import ChromaVectorStorage


logger  = logging.getLogger(__name__)
console = Console(stderr=True, color_system="auto", force_terminal=True)
app     = typer.Typer(rich_markup_mode="rich", add_completion=False)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)


@lru_cache(maxsize=None)
def _build_vectorstore(cfg: DictConfig, collection_name: str) -> ChromaVectorStorage:
    vs_cfg     = cfg.retrieval.vectorstore
    embeddings = ProviderEmbeddingFactory(
        provider=ProviderName(vs_cfg.encoder.provider),
        model=vs_cfg.encoder.model_name,
    ).build()
    return ChromaVectorStorage(
        embedding_fn=embeddings,
        collection_name=collection_name,
        persist_directory=str(Path(read_root_dir()) / vs_cfg.info.persist_directory),
    ).load()


class Dataset(ABC):
    """A dataset listed in a usecase file: its configured `name` (or `None`) and the `DocumentCorpus` that loads it."""
    name: Optional[str]

    @abstractmethod
    def corpus(self, root: str) -> DocumentCorpus:
        """Build the corpus (not yet loaded); `name` is passed as the constructor override, otherwise the corpus derives it."""


class NamedDataset(Dataset):
    """A `{name, source, text_field}` entry of `data.sources`.

    Args:
        entry (DictConfig): One source entry; `text_field` is optional.
    """
    def __init__(self, entry: DictConfig) -> None:
        self.name, self._entry = entry.name, entry

    def corpus(self, root: str) -> DocumentCorpus:
        kwargs = {"text_field": self._entry.text_field} if "text_field" in self._entry else {}
        loader = AutoLoader([self._entry.source], base_dir=root, **kwargs)
        return DocumentCorpus(loader, name=self.name)


class BareDataset(Dataset):
    """All bare-string sources (URLs or paths) of a usecase file, loaded together; named by `data.name`.

    Args:
        sources (List[str]): URLs or file paths.
        name (Optional[str]): The usecase's `data.name`, if set.
    """
    def __init__(self, sources: List[str], name: Optional[str]) -> None:
        self.name, self._sources = name, sources

    def corpus(self, root: str) -> DocumentCorpus:
        if self.name is None and len(self._sources) > 1:
            raise typer.BadParameter("several unnamed sources: set `data.name` in the usecase file", param_hint="--file")
        kwargs = {"name": self.name} if self.name else {}
        return DocumentCorpus(AutoLoader(self._sources, base_dir=root), **kwargs)


def _corpora(usecase_cfg: DictConfig, datasource: Optional[str] = None) -> List[DocumentCorpus]:
    """One `DocumentCorpus` (not yet loaded) per dataset in a usecase file, or only the one named `datasource`.

    Each named `data.sources` entry is a dataset, and all bare-string sources together are one more.

    Examples:
        >>> [corpus.name for corpus in _corpora(Filesystem.read("config/usecases/cs/support.yaml"))]
        ['orders', 'faq']
    """
    sources  = list(usecase_cfg.data.sources)
    bare     = [s for s in sources if isinstance(s, str)]
    datasets: List[Dataset] = [NamedDataset(s) for s in sources if isinstance(s, DictConfig)]
    datasets += [BareDataset(bare, usecase_cfg.data.get("name"))] if bare else []
    corpora  = [dataset.corpus(read_root_dir()) for dataset in datasets if datasource in (None, dataset.name)]
    if not corpora:
        raise typer.BadParameter(f"unknown dataset {datasource!r}; available: {[d.name for d in datasets]}", param_hint="--dataset")
    return corpora


def _load(corpus: DocumentCorpus) -> bool:
    """Load `corpus`, printing a one-line error and returning False if its sources can't be read or hold nothing."""
    try:
        corpus.load()
        return True
    except (OSError, ValueError, RuntimeError) as exc:
        typer.echo(f"Loading content failed: {exc}", err=True)
        return False


@app.command(name="content-analysis")
def content_analysis(
    usecase_file: str = typer.Option(
        ..., "--file", "-f", help="Path to a usecase config file (e.g. config/usecases/cs/support.yaml)."
    ),
    datasource: Optional[str] = typer.Option(
        None, "--dataset", "-d",
        help="Analyze only this named dataset; omit to analyze every dataset in the usecase file (e.g. 'orders' and 'faq').",
    ),
) -> None:
    """Load each dataset of a usecase into a DocumentCorpus and report how many documents and tokens it holds."""
    logging.getLogger("httpx").setLevel(logging.WARNING)

    usecase_cfg = Filesystem.read(str(Path(read_root_dir()) / usecase_file))
    for corpus in _corpora(usecase_cfg, datasource):
        if not _load(corpus):  # step 1: core metadata (source, timestamp, content) for every document
            raise typer.Exit(code=1)
        core_keys = set(corpus.docs[0].metadata)  # before enrich: the first document's core metadata keys
        corpus.enrich()  # step 2: further metadata, added in place: page.* for web pages, source.table + record.fields for table rows
        added_keys = [key for key in corpus.docs[0].metadata if key not in core_keys]  # after enrich: what it added
        console.print(f"Metadata keys per document: {len(core_keys)} core -> +{len(added_keys)} from enrich(): {added_keys}", soft_wrap=True)
        console.print(f"Loaded {len(corpus.docs)} documents into '{corpus.name}', {corpus.df_metrics_stats.loc['sum', 'meta.content.metrics.token_sz']:,.0f} tokens")
        console.print(corpus.df_metrics_stats, soft_wrap=True)
        console.print(corpus.df_docs.filter(regex="content|metrics").head(), soft_wrap=True)

        for index, row in corpus.df_docs.iterrows():
            console.print(row, soft_wrap=True)
            break


@app.command(name="content-indexer")
def content_indexer(
    usecase_file: str = typer.Option(
        ..., "--file", "-f", help="Path to a usecase config file (e.g. config/usecases/cs/support.yaml)."
    ),
    datasource: Optional[str] = typer.Option(
        None, "--dataset", "-d",
        help="Index only this named dataset; omit to index every dataset in the usecase file (e.g. both 'orders' and 'faq').",
    ),
    retrieval_config: str = typer.Option(
        "config/services/retrieval_services.yaml", "--retrieval-config", "-r",
        help="Retrieval config (vector store, encoder, index settings), as a path from the repo root.",
    ),
) -> None:
    """Load, enrich, chunk, and index each dataset of a usecase into its own vector collection, named after its corpus."""
    logging.getLogger("httpx").setLevel(logging.WARNING)
    root = Path(read_root_dir())
    read_env(str(root / ".env"))
    usecase_cfg   = Filesystem.read(str(root / usecase_file))
    retrieval_cfg = Filesystem.read(str(root / retrieval_config))
    vs_cfg        = retrieval_cfg.retrieval.vectorstore

    chunker = DocumentChunker()
    failed  = False
    for corpus in _corpora(usecase_cfg, datasource):
        if not _load(corpus):  # step 1: core metadata for every document
            failed = True
            continue
        corpus.enrich()  # step 2: further metadata, added in place (page.* / source.table / record.fields)
        prefix     = vs_cfg.info.get("collection_prefix")
        collection = f"{prefix}-{corpus.name}" if prefix else corpus.name

        chunks     = chunker.split_documents(corpus.docs)
        if not chunks:
            console.print(f"Skipped '{collection}': no text to index (set `text_field` on this source)", soft_wrap=True)
            continue
        store      = _build_vectorstore(retrieval_cfg, collection)
        store.create_index(chunks, batch_size=vs_cfg.index.batch_size)
        console.print(f"Indexed '{collection}': {len(corpus.docs)} documents -> {len(chunks)} chunks -> {len(store)} records", soft_wrap=True)
    if failed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
