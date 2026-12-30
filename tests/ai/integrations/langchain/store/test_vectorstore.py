"""Tests for velari_ai.integrations.langchain.store.vectorstore."""


def test_is_empty_true_before_collection_exists():
    from velari_ai.integrations.langchain.store.vectorstore import ChromaVectorStorage

    store = ChromaVectorStorage(embedding_fn=None, collection_name="test-collection")

    assert store.is_empty()


def test_is_empty_true_when_loaded_with_no_documents():
    from velari_ai.integrations.langchain.store.vectorstore import ChromaVectorStorage

    store = ChromaVectorStorage(embedding_fn=None, collection_name="test-collection")
    store._client.create_collection("test-collection")
    store.load()

    assert store.is_empty()


def test_is_empty_false_after_adding_a_document():
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from velari_ai.integrations.langchain.store.vectorstore import ChromaVectorStorage

    store = ChromaVectorStorage(
        embedding_fn=DeterministicFakeEmbedding(size=8), collection_name="test-collection",
    )
    store.load()

    assert store._vectorstore is not None
    store._vectorstore.add_texts(["hello world"])

    assert not store.is_empty()


def test_create_index_keeps_one_record_per_repeated_text(tmp_path):
    from langchain_core.documents import Document
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from velari_ai.integrations.langchain.store.vectorstore import ChromaVectorStorage

    store = ChromaVectorStorage(DeterministicFakeEmbedding(size=8), persist_directory=str(tmp_path))
    store.create_index([Document(page_content=text, metadata={"row": i}) for i, text in enumerate(["reset password", "reset password", "refund"])])

    assert len(store) == 2


def test_create_index_writes_more_records_than_one_batch_holds(tmp_path):
    from langchain_core.documents import Document
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from velari_ai.integrations.langchain.store.vectorstore import ChromaVectorStorage

    store = ChromaVectorStorage(DeterministicFakeEmbedding(size=8), persist_directory=str(tmp_path))
    count = store._client.get_max_batch_size() + 1
    store.create_index([Document(page_content=f"ticket {i}", metadata={"row": i}) for i in range(count)])

    assert len(store) == count
