import base64
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
from llama_index.core import Document
from llama_index.core.utils import globals_helper
from llama_index.readers.github.repository.github_client import GitBlobResponseModel

from src.week3_ast_rag.parser import split_documents
from src.week4_hybrid_github import app, github_loader
from src.week4_hybrid_github.github_loader import GitHubRepoConfig, load_repository_documents
from src.week4_hybrid_github.hybrid_retriever import HybridRetriever, split_identifiers

FILES = {"pkg/a.py": "def hello():\n    return 1\n", "README.md": "# Hi\n", "tests/t.py": "x = 1\n",
         "src/tests/t.py": "x = 1\n", "testing/b.py": "y = 1\n", "test_utils.py": "z = 1\n",
         "build/lib/a.py": "x = 1\n", ".vscode/c.py": "x = 1\n", "logo.png": "no"}


class FakeGithubClient:
    """Stands in for the network only. The real GithubRepositoryReader does the rest."""

    branches: list = []

    def __init__(self, github_token, **_):
        self.token = github_token

    async def get_branch(self, owner, repo, branch=None, branch_name=None, **_):
        self.branches.append((owner, repo, branch or branch_name))
        tree = SimpleNamespace(sha="")
        return SimpleNamespace(commit=SimpleNamespace(commit=SimpleNamespace(tree=tree)))

    async def get_tree(self, owner, repo, tree_sha, **_):
        entries = {}
        for path in FILES:
            if path.startswith(tree_sha):
                name, *rest = path[len(tree_sha):].split("/")
                kind = "tree" if rest else "blob"
                sha = tree_sha + name + ("/" if rest else "")
                entries[name] = SimpleNamespace(path=name, type=kind, sha=sha, size=10, url="")
        return SimpleNamespace(tree=list(entries.values()), sha=tree_sha, truncated=False)

    async def get_blob(self, owner, repo, file_sha, **_):
        content = base64.b64encode(FILES[file_sha].encode()).decode()
        return GitBlobResponseModel(content, "base64", url="", sha=file_sha, size=10, node_id="")


@pytest.fixture
def github(monkeypatch):
    monkeypatch.setattr("llama_index.readers.github.GithubClient", FakeGithubClient)
    FakeGithubClient.branches = []
    return FakeGithubClient


def test_github_files_are_loaded_from_the_chosen_branch(github):
    config = GitHubRepoConfig("someone", "project", branch="dev", github_token="t")
    documents, source = load_repository_documents(config)
    assert {d.metadata["file_path"]: d.text for d in documents} == {
        name: FILES[name] for name in ("pkg/a.py", "README.md", "testing/b.py", "test_utils.py")
    }
    assert github.branches == [("someone", "project", "dev")]
    assert source == "github:someone/project@dev"


def test_a_failing_github_repo_is_an_error_not_a_different_repo(monkeypatch):
    def broken(_):
        raise ConnectionError("rate limit")

    monkeypatch.setattr(github_loader, "load_documents_from_github", broken)
    with pytest.raises(RuntimeError, match="someone/project.*rate limit"):
        load_repository_documents(GitHubRepoConfig("someone", "project", github_token="t"))


def test_a_github_repo_without_a_token_is_an_error(monkeypatch):
    monkeypatch.setenv("GITHUB_REPO_OWNER", "someone")
    monkeypatch.setenv("GITHUB_REPO_NAME", "project")
    with pytest.raises(RuntimeError, match="GITHUB_TOKEN"):
        load_repository_documents()


def test_local_files_have_paths_relative_to_the_repo():
    documents, _ = load_repository_documents()
    assert {d.metadata["file_path"] for d in documents} == {
        "__init__.py", "connection.py", "utils.py",
    }


def test_local_folders_are_filtered_and_odd_bytes_do_not_stop_loading(tmp_path):
    for name in ("src/a.py", "notes.md", "logo.png", ".git/b.py", "venv/lib/c.py", "src/.d.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x = 1\n")
    (tmp_path / "old.txt").write_bytes("café".encode("latin-1"))
    documents = github_loader.load_documents_from_local(tmp_path)
    found = {d.metadata["file_path"]: d.text for d in documents}
    assert set(found) == {"src/a.py", "notes.md", "old.txt"}
    assert found["old.txt"].startswith("caf")


def test_passages_of_a_markdown_file_know_their_lines():
    text = "\n".join(f"Line {n} says something about topic {n}.\n" for n in range(1, 120))
    nodes = split_documents([Document(text=text, metadata={"file_path": "notes.md"})])
    assert len(nodes) > 3
    lines = text.split("\n")
    for node in nodes:
        shown = node.text.strip().split("\n")
        assert lines[node.metadata["start_line"] - 1] == shown[0]
        assert lines[node.metadata["end_line"] - 1] == shown[-1]


def test_long_text_files_do_not_need_nltk_data(monkeypatch):
    # NLTK refuses its data when pip installed it group-writable, the default on Ubuntu.
    def refused(_):
        raise LookupError("Refused, writable by other accounts")

    monkeypatch.setattr(type(globals_helper), "punkt_tokenizer", property(refused))
    text = " ".join(f"Sentence {n} is about topic {n}! Is it?  Yes, e.g. this." for n in range(200))
    nodes = split_documents([Document(text=text, metadata={"file_path": "notes.md"})])
    assert len(nodes) > 3
    assert all(node.text in text and node.text[-1] in ".!?" for node in nodes)
    assert all(f"topic {n}!" in "".join(node.text for node in nodes) for n in range(200))


@pytest.fixture
def retriever(embedder):
    return HybridRetriever(load_repository_documents()[0], embedder=embedder)


@pytest.mark.parametrize(
    ("query", "reference", "scope"),
    [
        ("compute_delay", "connection.py:56-59", "RetryPolicy.compute_delay"),
        ("ERROR_CODE_INVALID_CONFIG missing keys", "utils.py:31-40", "validate_config"),
    ],
)
def test_search_points_at_the_function_with_its_lines(retriever, query, reference, scope):
    top = retriever.retrieve_with_references(query, top_k=3)[0]
    assert (top["line_reference"], top["scope_path"]) == (reference, scope)


QUERIES = ("retry connection", "connect to the database", "parse a config file", "max attempts")


def test_the_first_five_results_do_not_depend_on_how_many_are_asked_for(retriever):
    # The benchmark asks for ten and the command line for five.
    ids = lambda query, k: [n.node.node_id for n in retriever.retrieve(query, k)]  # noqa: E731
    assert len(retriever.nodes) > 10
    for query in QUERIES:
        assert ids(query, 5) == ids(query, 10)[:5]


def test_both_rankings_count_equally_in_the_merged_one(retriever):
    for query in QUERIES:
        expected = Counter()
        for mode in ("vector", "keyword"):
            for rank, hit in enumerate(retriever.retrieve(query, 10, mode=mode)):
                expected[hit.node.node_id] += 1 / (60 + rank)
        found = {hit.node.node_id: hit.score for hit in retriever.retrieve(query, 10)}
        assert sorted(found.values(), reverse=True) == pytest.approx(
            sorted(expected.values(), reverse=True)[: len(found)]
        )
        assert all(score == pytest.approx(expected[node]) for node, score in found.items())


def test_top_k_is_honoured_beyond_the_default_and_beyond_the_corpus(retriever):
    assert len(retriever.retrieve("retry connection", top_k=9)) == 9
    assert len(retriever.retrieve("retry connection", top_k=500)) == len(retriever.nodes)


def test_synthesis_without_a_key_says_which_key_is_missing(retriever):
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        retriever.query("How does RetryPolicy work?")


def test_command_line_search_works_without_a_key(monkeypatch, embedder, capsys):
    monkeypatch.setattr(app, "create_embedder", lambda prefer_local=False: embedder)
    assert app.main(["-q", "compute_delay", "--top-k", "1", "--synthesize"]) == 0
    printed = capsys.readouterr().out
    assert "connection.py:56-59" in printed and "OPENAI_API_KEY" in printed


def test_command_line_searches_the_chosen_folder_with_the_chosen_model(
    monkeypatch, embedder, capsys, tmp_path
):
    (tmp_path / "zoo.py").write_text("def feed_zebra():\n    return 'hay'\n")
    asked = []

    def fake(prefer_local=False):
        asked.append(prefer_local)
        return embedder

    monkeypatch.setattr(app, "create_embedder", fake)
    assert app.main(["-q", "zebra", "--local-dir", str(tmp_path), "--local-embeddings"]) == 0
    printed = capsys.readouterr().out
    assert "zoo.py:1-2" in printed and "connection.py" not in printed
    assert asked == [True] and "WordEmbedder" in printed


def test_a_failed_answer_keeps_the_results_and_explains(monkeypatch, retriever, capsys):
    def broken(_):
        raise ValueError("Unknown model 'gpt-x'")

    monkeypatch.setattr(app, "is_openai_configured", lambda: True)
    monkeypatch.setattr(retriever, "query", broken)
    app.CodebaseSearchApp(retriever, "here").run_query("compute_delay", 1, synthesize=True)
    printed = capsys.readouterr().out
    assert "connection.py:56-59" in printed and "Unknown model 'gpt-x'" in printed


def test_an_empty_branch_line_in_the_env_file_means_main(monkeypatch):
    for name in ("GITHUB_TOKEN", "GITHUB_REPO_OWNER", "GITHUB_REPO_NAME"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("GITHUB_BRANCH", "")
    assert GitHubRepoConfig.from_env().branch == "main"


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("retry_with_backoff", "retry_with_backoff retry with backoff"),
        ("RetryPolicy", "RetryPolicy Retry Policy"),
        ("parseHTTPResponse2", "parseHTTPResponse2 parse HTTP Response 2"),
        ("ERR_CONN_002", "ERR_CONN_002 ERR CONN 002"),
        ("plain words stay", "plain words stay"),
    ],
)
def test_identifiers_are_also_indexed_by_their_words(text, words):
    assert split_identifiers(text) == words


def test_keyword_search_finds_a_function_by_the_words_in_its_name(retriever):
    top = retriever.retrieve("validating the config", mode="keyword")[0].node
    assert top.metadata["scope_path"] == "validate_config"
    assert "validate_config" in top.text and "validate config" not in top.text


def test_the_words_inside_a_name_in_the_question_count_too(retriever):
    top = retriever.retrieve("validateConfig", mode="keyword")[0].node
    assert top.metadata["scope_path"] == "validate_config"


def test_keyword_search_returns_nothing_when_no_word_matches(retriever):
    assert retriever.retrieve("zebra umbrella", mode="keyword") == []


def test_previews_end_at_a_whole_line_and_say_how_much_is_left():
    hit = {"rank": 1, "score": 0.03, "line_reference": "m.py:1-14", "scope_path": "f",
           "text": "\n".join(f"line_{n} = {n}" for n in range(1, 15))}
    shown = app.format_results([hit], max_lines=12).splitlines()
    assert shown[-2].strip() == "line_12 = 12"
    assert shown[-1].strip() == "… 2 more lines"
    assert "more line" not in app.format_results([hit], max_lines=14)


def test_search_prints_results_without_log_lines():
    code = (
        "import logging, src.week4_hybrid_github.app;"
        "logging.getLogger('bm25s').debug('noise'); logging.getLogger('src').info('noise');"
        "logging.getLogger('src').warning('problem')"
    )
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True,
                          text=True, check=True)
    assert "noise" not in done.stderr and "problem" in done.stderr
