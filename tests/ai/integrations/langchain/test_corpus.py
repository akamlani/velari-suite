"""Tests for velari_ai.integrations.langchain.loaders.corpus."""

import  pytest
from    urllib.parse  import urlparse


@pytest.fixture
def faq_csv(tmp_path):
    path = tmp_path / "faq.csv"
    path.write_text(
        "question,category\n"
        "How do I reset my password?,Account\n"
        "Where can I download my invoice?,Billing\n"
    )
    return str(path)


def _web_like_loader():
    from langchain_core.documents import Document
    from velari_ai.integrations.langchain.loaders.loader import DocumentLoader
    from velari_ai.integrations.langchain.loaders.metadata import PageMetadata

    class _FakeWebLoader(DocumentLoader):
        def lazy_load(self):
            for i in range(2):
                text = f"Churn analysis, part {i}. " * 20
                url = f"https://example.com/{i}"
                metadata = PageMetadata()
                self._describe(metadata, text, uri=url, relative=str(i), is_remote=True)
                metadata.page.links = ["https://example.com"]
                yield Document(page_content=text, metadata=self._flatten(metadata))

    return _FakeWebLoader()


def test_load_populates_docs_and_context(faq_csv):
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import LocalFileLoader

    corpus = DocumentCorpus(LocalFileLoader(faq_csv, text_field="question")).load()

    assert [d.page_content for d in corpus.docs] == ["How do I reset my password?", "Where can I download my invoice?"]
    assert corpus.context == "How do I reset my password?\n\nWhere can I download my invoice?"


def test_load_empty_raises_valueerror(tmp_path):
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import LocalFileLoader

    empty = tmp_path / "empty.txt"
    empty.write_text("")

    with pytest.raises(ValueError):
        DocumentCorpus(LocalFileLoader(str(empty))).load()


def test_frames_before_load_raise_runtimeerror(faq_csv):
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import LocalFileLoader

    with pytest.raises(RuntimeError):
        DocumentCorpus(LocalFileLoader(faq_csv)).df_docs


def test_df_docs_drops_links_and_has_no_duplicate_columns():
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus

    df_docs = DocumentCorpus(_web_like_loader()).load().df_docs

    assert "meta.page.links" not in df_docs.columns
    assert not df_docs.columns.duplicated().any()
    assert {"page_content", "meta.content.preview", "meta.content.metrics.token_sz", "meta.content.metrics.page_sz"} <= set(df_docs.columns)
    assert (df_docs["meta.content.metrics.char_sz"] == df_docs["meta.content.metrics.length"]).all()


@pytest.mark.parametrize("text_field", ["question", None])
def test_df_metrics_stats_covers_size_columns(faq_csv, text_field):
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import LocalFileLoader

    corpus = DocumentCorpus(LocalFileLoader(faq_csv, text_field=text_field)).load()

    token_col = "meta.content.metrics.token_sz"
    assert list(corpus.df_metrics_stats.columns) == [f"meta.content.metrics.{c}" for c in ["char_sz", "word_sz", "token_sz", "page_sz"]]
    assert corpus.df_metrics_stats.loc["sum", token_col] == corpus.df_docs[token_col].sum()


def test_name_explicit_is_returned_verbatim(faq_csv):
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import LocalFileLoader

    corpus = DocumentCorpus(LocalFileLoader(faq_csv), name="support-faq").load()

    assert corpus.name == "support-faq"


def test_name_derived_from_single_file_uses_slugged_stem(tmp_path):
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import LocalFileLoader

    path = tmp_path / "Customer FAQ.csv"
    path.write_text("question,category\nHow do I reset my password?,Account\n")

    corpus = DocumentCorpus(LocalFileLoader(str(path), text_field="question")).load()

    assert corpus.name == "customer-faq"


@pytest.mark.parametrize("url, expected", [
    ("https://example.com/posts/2023-06-23-agent/", "2023-06-23-agent"),
    ("https://example.com/", "example-com"),
])
def test_name_derived_from_url_uses_last_segment_or_host(url, expected):
    from langchain_core.documents import Document
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import DocumentLoader
    from velari_ai.integrations.langchain.loaders.metadata import PageMetadata

    class _OneUrlLoader(DocumentLoader):
        def lazy_load(self):
            text = "Agent design notes."
            parts = urlparse(url)
            relative = parts.path.strip("/")
            metadata = PageMetadata()
            self._describe(metadata, text, uri=url, relative=relative, is_remote=True)
            yield Document(page_content=text, metadata=self._flatten(metadata))

    assert DocumentCorpus(_OneUrlLoader()).load().name == expected


def test_name_unnamed_multiple_sources_raises_valueerror():
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus

    with pytest.raises(ValueError):
        DocumentCorpus(_web_like_loader()).load().name


def test_name_unnamed_before_load_raises_runtimeerror(faq_csv):
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import LocalFileLoader

    with pytest.raises(RuntimeError):
        DocumentCorpus(LocalFileLoader(faq_csv)).name


def test_load_accepts_table_rows_without_text_and_enrich_adds_their_fields(tmp_path):
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import LocalFileLoader

    path = tmp_path / "orders.csv"
    path.write_text("order_id,status\nORD-1,shipped\nORD-2,returned\n")

    corpus = DocumentCorpus(LocalFileLoader(str(path))).load()

    assert len(corpus.docs) == 2
    assert "meta.record.fields.status" not in corpus.df_docs.columns

    corpus.enrich()

    assert list(corpus.df_docs["meta.record.fields.status"]) == ["shipped", "returned"]


def test_enrich_refreshes_cached_frames_with_page_metadata(monkeypatch):
    from velari_core.core.services.client import HttpClient
    from velari_ai.integrations.langchain.loaders.corpus import DocumentCorpus
    from velari_ai.integrations.langchain.loaders.loader import WebBaseLoader

    class _FakePage(object):
        url = "https://example.com/agents"
        text = "<html lang='en'><title>Agents</title><body>Agent design notes.</body></html>"

    monkeypatch.setattr(HttpClient, "get", lambda self, url, **kwargs: _FakePage())
    corpus = DocumentCorpus(WebBaseLoader("https://example.com/agents")).load()
    assert "meta.page.title" not in corpus.df_docs.columns

    corpus.enrich()

    assert list(corpus.df_docs["meta.page.title"]) == ["Agents"]

