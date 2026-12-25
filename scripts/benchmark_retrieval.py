"""
Measure how often search finds the right function.

    python -m scripts.benchmark_retrieval

The code searched is part of Python's standard library, with every docstring hidden.
Each question is the first line of one function's docstring, and search has to find that
function. CodeSearchNet (https://arxiv.org/abs/1909.09436) pairs docstrings and code the
same way. Questions that contain every word of the function's name are left out.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import platform
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from llama_index.core import Document
from llama_index.core.schema import BaseNode, TextNode

from src.week1_foundations.config import is_openai_configured
from src.week2_standard_rag.embedder import create_embedder
from src.week2_standard_rag.pipeline import FixedSizeCharacterSplitter
from src.week3_ast_rag.parser import hide_metadata, split_documents
from src.week4_hybrid_github.hybrid_retriever import HybridRetriever, words_in

# Settings were chosen on "dev". The published numbers are from "test".
MODULES = {
    "dev": ("calendar.py", "cmd.py", "copy.py", "csv.py", "fractions.py", "glob.py",
            "heapq.py", "json/decoder.py", "json/encoder.py", "mailbox.py", "netrc.py",
            "plistlib.py", "sched.py", "shelve.py", "textwrap.py", "wave.py"),
    "test": ("argparse.py", "bdb.py", "configparser.py", "difflib.py", "ftplib.py", "gzip.py",
             "http/cookiejar.py", "imaplib.py", "inspect.py", "shutil.py", "smtplib.py",
             "statistics.py", "tarfile.py", "tempfile.py", "tokenize.py", "trace.py",
             "urllib/request.py", "zipfile.py"),
}
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


class Question(NamedTuple):
    text: str
    file: str
    start: int
    end: int
    code: tuple[str, ...]


def code_lines(text: str) -> tuple[str, ...]:
    """The lines that hold code, without indentation."""
    lines = (line.strip() for line in text.splitlines())
    return tuple(line for line in lines if line not in ("", "..."))


def hide_docstrings(source: str) -> str:
    """Replace every docstring with "..." and keep each line where it was."""
    lines = source.encode().split(b"\n")
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Module, ast.ClassDef, *FUNCTIONS)):
            continue
        if ast.get_docstring(node) is None:
            continue
        text = node.body[0]
        first, last = text.lineno - 1, text.end_lineno - 1
        after = lines[last][text.end_col_offset :]
        lines[first] = lines[first][: text.col_offset] + b"..." + (after if last == first else b"")
        for i in range(first + 1, last + 1):
            lines[i] = b""
    return b"\n".join(lines).decode()


def questions(file: str, source: str) -> list[Question]:
    """The first docstring line of every function, unless it gives the name away."""
    found = []
    hidden = hide_docstrings(source).split("\n")
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, FUNCTIONS) or not ast.get_docstring(node):
            continue
        text = ast.get_docstring(node).splitlines()[0].strip()
        name = {word.lower() for word in words_in(node.name)}
        given_away = name <= {word.lower() for word in words_in(text)}
        if len(re.findall(r"\w+", text)) >= 4 and not given_away:
            code = code_lines("\n".join(hidden[node.lineno - 1 : node.end_lineno]))
            found.append(Question(text, file, node.lineno, node.end_lineno, code))
    return sorted(found, key=lambda question: question.start)


def flat_nodes(documents: list[Document], size: int = 500, overlap: int = 50) -> list[BaseNode]:
    """Week 2's fixed-size chunks, with line numbers."""
    nodes = []
    for document in documents:
        text = document.text
        for chunk in FixedSizeCharacterSplitter(size, overlap).split(text):
            node = TextNode(text=chunk.text, metadata={
                "file_path": document.metadata["file_path"],
                "start_line": text.count("\n", 0, chunk.start_char) + 1,
                "end_line": text.count("\n", 0, chunk.end_char - 1) + 1,
            })
            hide_metadata(node)
            nodes.append(node)
    return nodes


def shows(question: Question, file: str, start: int, end: int, text: str) -> bool:
    """
    Whether a chunk shows the function: more than half of it, or little else.

    Line numbers alone are not enough. The outline of a file or class spans every
    function inside it, but holds only their signatures.
    """
    if file != question.file or start > question.end or end < question.start:
        return False
    chunk = code_lines(text)
    shared = sum((Counter(chunk) & Counter(question.code)).values())
    return 2 * shared > min(len(chunk), len(question.code))


def score(asked: list[Question], search: Callable[[str], list[tuple]]) -> dict:
    """Recall and mean reciprocal rank of the first chunk that shows the function."""
    ranks = []
    for question in asked:
        right = (i for i, hit in enumerate(search(question.text), 1) if shows(question, *hit))
        ranks.append(next(right, 0))
    return {
        "recall@1": sum(rank == 1 for rank in ranks) / len(ranks),
        "recall@5": sum(0 < rank <= 5 for rank in ranks) / len(ranks),
        "MRR": sum(1 / rank for rank in ranks if rank) / len(ranks),
    }


def load(split: str) -> tuple[list[Document], list[Question]]:
    library = Path(ast.__file__).parent
    documents, asked = [], []
    for file in MODULES[split]:
        source = (library / file).read_text(encoding="utf-8")
        documents.append(Document(text=hide_docstrings(source), metadata={"file_path": file}))
        asked += questions(file, source)
    times = Counter(question.text for question in asked)
    return documents, [question for question in asked if times[question.text] == 1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure how often search finds the function.")
    parser.add_argument("--split", choices=MODULES, default="test")
    parser.add_argument("--openai", action="store_true", help="OpenAI embeddings (costs money)")
    parser.add_argument("--out", type=Path, help="where to save the scores as JSON "
                        "(default: docs/results/retrieval.json for the test split, else nowhere)")
    args = parser.parse_args(argv)
    if args.openai and not is_openai_configured():
        parser.error("--openai needs OPENAI_API_KEY")
    if args.out is None and args.split == "test":
        args.out = Path("docs/results/retrieval.json")
    logging.disable(logging.INFO)

    documents, asked = load(args.split)
    embedder = create_embedder(prefer_local=not args.openai)
    print(f"{len(asked)} questions about {len(documents)} files of Python "
          f"{platform.python_version()}, {type(embedder).__name__}\n")
    print(f"{'chunks':22}{'search':10}{'recall@1':>10}{'recall@5':>10}{'MRR':>8}")

    rows = []
    for name, nodes in (("fixed 500 characters", flat_nodes(documents)),
                        ("classes and functions", split_documents(documents))):
        started = time.time()
        retriever = HybridRetriever(documents, embedder=embedder, nodes=nodes)
        for mode in ("vector", "keyword", "hybrid"):
            def search(text: str, retriever=retriever, mode=mode) -> list[tuple]:
                found = [hit.node for hit in retriever.retrieve(text, 10, mode=mode)]
                return [(node.metadata["file_path"], node.metadata["start_line"],
                         node.metadata["end_line"], node.text) for node in found]

            result = score(asked, search)
            rows.append({"chunks": name, "count": len(nodes), "search": mode, **result})
            print(f"{name:22}{mode:10}{result['recall@1']:10.1%}{result['recall@5']:10.1%}"
                  f"{result['MRR']:8.3f}", flush=True)
        print(f"  {len(nodes)} chunks, {time.time() - started:.0f} s")

    if args.out is None:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "split": args.split, "questions": len(asked), "files": len(documents),
        "python": platform.python_version(), "embedder": type(embedder).__name__, "rows": rows,
    }, indent=1) + "\n")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
