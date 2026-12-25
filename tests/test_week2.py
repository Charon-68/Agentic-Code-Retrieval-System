from types import SimpleNamespace

import pytest

from src.week2_standard_rag import embedder as embedder_module
from src.week2_standard_rag import pipeline as week2
from src.week2_standard_rag.embedder import LocalEmbedder, OpenAIEmbedder, create_embedder
from src.week2_standard_rag.pipeline import (
    FixedSizeCharacterSplitter,
    RAGPipeline,
    evaluate_chunk_configurations,
)
from src.week2_standard_rag.vector_store import VectorStore
from src.week3_ast_rag import pipeline as week3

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


@pytest.mark.parametrize("command", [week2, week3])
def test_paid_embeddings_can_be_turned_off_in_every_command(
    command, embedder, monkeypatch, capsys, tmp_path
):
    monkeypatch.chdir(tmp_path)  # week 2 keeps its store in the current folder
    asked = []

    def fake(prefer_local=False):
        asked.append(prefer_local)
        return embedder

    monkeypatch.setattr(command, "create_embedder", fake)
    assert command.main(["--local-embeddings"]) == 0
    assert asked == [True]
    assert "WordEmbedder" in capsys.readouterr().out


def test_local_embeddings_also_skip_the_paid_answer(embedder, monkeypatch, capsys, tmp_path):
    def paid(*_):
        raise AssertionError("asked the paid model for an answer")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(week2, "create_embedder", lambda prefer_local: embedder)
    monkeypatch.setattr(week2, "is_openai_configured", lambda: True)
    monkeypatch.setattr(week2.RAGPipeline, "query", paid)
    assert week2.main(["--mode", "query", "--local-embeddings"]) == 0
    assert "best passages" in capsys.readouterr().out


def test_text_too_long_for_openai_is_cut_instead_of_failing():
    sent = []

    def create(model, input, dimensions):
        sent.extend(input)
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.0]) for _ in input])

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    embedder = OpenAIEmbedder(client=client, async_client=client)
    embedder.embed_texts(["def short(): ...", "word " * 20_000])
    assert sent[0] == "def short(): ..."
    assert sent[1] == "word" + " word" * 8191  # 8,192 tokens, the most OpenAI accepts


@pytest.mark.skipif(not LocalEmbedder.is_downloaded(), reason="the 80 MB model is not here")
def test_local_model_puts_related_texts_closer():
    query, near, far = LocalEmbedder().embed_texts(
        ["try again after a failure", "retry with exponential backoff", "turn a title into a slug"]
    )
    dot = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))  # noqa: E731
    assert dot(query, near) > dot(query, far)
