import ast
import json

import pytest
from llama_index.core import Document

from scripts import benchmark_retrieval
from scripts.benchmark_retrieval import (
    Question,
    flat_nodes,
    hide_docstrings,
    load,
    main,
    questions,
    score,
    shows,
)
from src.week4_hybrid_github.hybrid_retriever import HybridRetriever

SOURCE = '''"""Module text."""


def shrink(text, width):
    """Collapse and cut the given text to fit.

    More detail.
    """
    return text[:width]


class Box:
    """Holds things."""

    def total(self):
        """Return total of the weights."""

    def heaviest(self):
        """Find the item that weighs the most."""
        return max(self.items)
'''


def test_docstrings_are_hidden_and_no_line_moves():
    hidden = hide_docstrings(SOURCE)
    assert "Collapse" not in hidden and "Holds" not in hidden and "Module text" not in hidden
    lines = lambda s: [(n.name, n.lineno, n.end_lineno) for n in ast.walk(ast.parse(s))  # noqa: E731
                       if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    assert [x[:2] for x in lines(hidden)] == [x[:2] for x in lines(SOURCE)]
    assert hidden.count("\n") == SOURCE.count("\n")
    assert "return max(self.items)" in hidden


def test_questions_are_first_lines_that_do_not_name_the_function():
    # "Return total of the weights." is left out, because it names total().
    assert questions("m.py", SOURCE) == [
        Question("Collapse and cut the given text to fit.", "m.py", 4, 9,
                 ("def shrink(text, width):", "return text[:width]")),
        Question("Find the item that weighs the most.", "m.py", 18, 20,
                 ("def heaviest(self):", "return max(self.items)")),
    ]


LONG = Question("q", "m.py", 10, 15, ("def f():", "a = 1", "b = 2", "c = 3", "return a"))


@pytest.mark.parametrize(
    ("chunk", "right"),
    [
        (("m.py", 10, 15, "def f():\n    a = 1\n    b = 2\n    c = 3\n    return a"), True),
        # A small piece from the middle of a long function
        (("m.py", 11, 12, "    a = 1\n    b = 2"), True),
        # A whole-file outline spans every line, but shows only the signature
        (("m.py", 1, 90, "import x\ndef f():\n    ...\ndef g():\n    ...\nclass H:"), False),
        # The end of this function and most of the next one
        (("m.py", 15, 19, "    return a\ndef g():\n    d = 4\n    e = 5"), False),
        (("other.py", 10, 15, "def f():\n    a = 1\n    b = 2\n    c = 3"), False),
        # The same lines in another function of the same file
        (("m.py", 40, 45, "def f():\n    a = 1\n    b = 2\n    c = 3"), False),
    ],
)
def test_a_chunk_is_right_only_when_it_shows_the_function(chunk, right):
    assert shows(LONG, *chunk) is right


def test_score_uses_the_rank_of_the_first_right_chunk():
    other = LONG._replace(text="other", start=50, end=55)
    good, bad = ("m.py", 10, 15, "def f():\n    a = 1\n    b = 2"), ("m.py", 1, 3, "import x")
    ranked = {"q": [bad, good, good], "other": [bad]}
    result = score([LONG, other], lambda text: ranked[text])
    assert result == {"recall@1": 0.0, "recall@5": 0.5, "MRR": 0.25}


def test_an_outline_does_not_show_even_a_two_line_function():
    short = Question("q", "m.py", 4, 5, ("def f(x):", "return x + 1"))
    outline = "import y\ndef f(x):\n    ...\ndef g():\n    ..."
    assert not shows(short, "m.py", 1, 90, outline)
    assert shows(short, "m.py", 4, 5, "def f(x):\n    return x + 1")


def test_only_the_first_five_results_count_for_recall_at_5():
    good, bad = ("m.py", 10, 15, "\n".join(LONG.code)), ("m.py", 1, 3, "import x")
    assert score([LONG], lambda _: [bad] * 4 + [good])["recall@5"] == 1
    assert score([LONG], lambda _: [bad] * 5 + [good]) == {
        "recall@1": 0, "recall@5": 0, "MRR": pytest.approx(1 / 6),
    }


def test_questions_that_contain_every_word_of_the_name_are_left_out():
    source = 'def {}():\n    """Remove a file section now."""\n    return 1\n'
    for name in ("remove_section", "removeSection", "_remove"):
        assert questions("m.py", source.format(name)) == []
    assert len(questions("m.py", source.format("drop_section"))) == 1
    literal = 'def add_argument():\n    """Same as add_argument but for groups."""\n    return 1\n'
    assert questions("m.py", literal) == []


def test_the_real_questions_are_unique_and_their_answers_hidden():
    documents, asked = load("dev")
    texts = [question.text for question in asked]
    assert len(texts) > 100 and len(set(texts)) == len(texts)
    assert not [t for t in texts for d in documents if t in d.text]


def test_paid_embeddings_without_a_key_are_an_error(capsys):
    with pytest.raises(SystemExit):
        main(["--openai"])
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_only_the_test_questions_replace_the_published_results(monkeypatch, embedder, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(benchmark_retrieval, "create_embedder", lambda prefer_local: embedder)
    monkeypatch.setattr(benchmark_retrieval, "MODULES", {"dev": ("sched.py",), "test": ("bdb.py",)})
    main(["--split", "dev"])
    assert not list(tmp_path.rglob("*.json"))
    main([])
    saved = json.loads((tmp_path / "docs/results/retrieval.json").read_text())
    assert saved["split"] == "test" and saved["files"] == 1


def test_flat_chunks_know_their_lines():
    nodes = flat_nodes([Document(text="ab\ncd\nef\n", metadata={"file_path": "m.py"})], 4, 0)
    found = [(n.text, n.metadata["start_line"], n.metadata["end_line"]) for n in nodes]
    assert found == [("ab\nc", 1, 2), ("d\nef", 2, 3), ("\n", 3, 3)]


def test_each_search_mode_can_be_used_alone(embedder):
    text = "def alpha():\n    return 1\n\n\ndef beta():\n    return 2\n"
    retriever = HybridRetriever(
        [Document(text=text, metadata={"file_path": "m.py"})], embedder=embedder
    )
    keyword = retriever.retrieve("beta", mode="keyword")
    assert [n.node.metadata["scope_path"] for n in keyword][0] == "beta"
    assert len(retriever.retrieve("beta", mode="vector")) == len(retriever.nodes)
