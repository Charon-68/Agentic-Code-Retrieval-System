import pytest

from src.week2_standard_rag import embedder as embedder_module
from src.week2_standard_rag.embedder import LocalEmbedder, create_embedder
from src.week2_standard_rag.pipeline import (
    FixedSizeCharacterSplitter,
    RAGPipeline,
    evaluate_chunk_configurations,
)
from src.week2_standard_rag.vector_store import VectorStore

TEXT = (
    "Python was created by Guido van Rossum. "
    "The Global Interpreter Lock lets one thread run at a time. "
    "PyPI is the package index, where libraries are published. "
)


@pytest.mark.parametrize(("size", "overlap"), [(10, 0), (10, 3), (1000, 100)])
def test_splitter_loses_nothing_and_overlaps_as_asked(size, overlap):
    chunks = FixedSizeCharacterSplitter(size, overlap).split(TEXT)
    assert chunks[0].text + "".join(c.text[overlap:] for c in chunks[1:]) == TEXT
    assert all(TEXT[c.start_char : c.end_char] == c.text for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_splitter_rejects_an_overlap_that_would_never_finish():
    with pytest.raises(ValueError, match="chunk_overlap"):
        FixedSizeCharacterSplitter(10, 10)


def test_retrieval_needs_no_key_and_answers_say_which_key_is_missing(embedder, tmp_path):
    pipeline = RAGPipeline(embedder, VectorStore("test-store", tmp_path))
    pipeline.ingest(TEXT, chunk_size=60, chunk_overlap=0, source="wiki")
    found = pipeline.retrieve("Global Interpreter Lock thread", top_k=1)
    assert "one thread" in found[0].text and found[0].metadata["source"] == "wiki"
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        pipeline.query("What is the Global Interpreter Lock?")


def test_chunk_evaluation_runs_with_any_embedder(embedder, tmp_path):
    results = evaluate_chunk_configurations(
        TEXT, ["Who created Python?"], [(40, 0), (120, 0)], embedder=embedder, store_dir=tmp_path
    )
    assert [r["num_chunks"] for r in results] == [4, 2]
    assert all(r["queries"][0]["retrieved_count"] >= 1 for r in results)


def test_local_embeddings_are_used_when_there_is_no_key(monkeypatch):
    assert isinstance(create_embedder(), LocalEmbedder)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    embedder_module.get_settings.cache_clear()
    assert type(create_embedder()).__name__ == "OpenAIEmbedder"
    assert isinstance(create_embedder(prefer_local=True), LocalEmbedder)


@pytest.mark.skipif(not LocalEmbedder.is_downloaded(), reason="the 80 MB model is not here")
def test_local_model_puts_related_texts_closer():
    query, near, far = LocalEmbedder().embed_texts(
        ["try again after a failure", "retry with exponential backoff", "turn a title into a slug"]
    )
    dot = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))  # noqa: E731
    assert dot(query, near) > dot(query, far)
