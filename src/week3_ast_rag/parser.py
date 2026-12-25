"""AST-aware code parsing using LlamaIndex CodeHierarchyNodeParser."""

from __future__ import annotations

import ast
import importlib.util
import logging
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Optional

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, MetadataMode, TextNode


def _load_code_hierarchy_parser_class():
    """Load the parser class without triggering the deprecated package initializer."""
    module_name = "llama_index.packs.code_hierarchy.code_hierarchy"
    try:
        module = __import__(module_name, fromlist=["CodeHierarchyNodeParser"])
    except Exception:
        module_path = None
        for base in sys.path:
            package = Path(base) / "llama_index" / "packs" / "code_hierarchy"
            candidate = package / "code_hierarchy.py"
            if candidate.exists():
                module_path = candidate
                break
        if module_path is None:
            raise
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load parser module from {module_path}") from None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module.CodeHierarchyNodeParser


CodeHierarchyNodeParser = _load_code_hierarchy_parser_class()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CODE_DIR = PROJECT_ROOT / "sample_repo"

SUPPORTED_LANGUAGES = {"python", "javascript", "typescript", "java", "go"}


def load_code_documents(code_dir: Path) -> list[Document]:
    """Load Python source files from a directory as LlamaIndex Documents."""
    documents: list[Document] = []
    if not code_dir.exists():
        raise FileNotFoundError(f"Code directory not found: {code_dir}")

    for file_path in sorted(code_dir.rglob("*.py")):
        if file_path.name.startswith("."):
            continue
        text = file_path.read_text(encoding="utf-8")
        rel_path = file_path.relative_to(code_dir)
        documents.append(
            Document(
                text=text,
                metadata={
                    "file_path": str(rel_path),
                    "absolute_path": str(file_path),
                    "language": "python",
                },
            )
        )
        logger.debug("Loaded document: %s (%d chars)", rel_path, len(text))

    logger.info("Loaded %d Python files from %s", len(documents), code_dir)
    return documents


def create_code_hierarchy_parser(language: str = "python") -> CodeHierarchyNodeParser:
    """
    Initialize CodeHierarchyNodeParser for the target language.

    Every class, method and function becomes its own node. A class node keeps its
    signatures, with the bodies left out because they have nodes of their own.
    """
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language '{language}'. Choose from: {sorted(SUPPORTED_LANGUAGES)}"
        )
    # chunk_min_characters=0 keeps one-line functions as chunks of their own.
    return CodeHierarchyNodeParser(language=language, chunk_min_characters=0)


def _first_decorators(source: str) -> dict[int, int]:
    """The line of each decorated Python class or function -> the line of its first decorator."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # remarks about the searched code are not ours
            tree = ast.parse(source.removeprefix("\ufeff"))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {}
    kinds = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    return {
        node.lineno: node.decorator_list[0].lineno
        for node in ast.walk(tree)
        if isinstance(node, kinds) and node.decorator_list
    }


def _describe(node: BaseNode, source: bytes, decorators: dict[int, int]) -> None:
    """Add scope, decorators and line numbers to a parsed node, and tidy its text."""
    meta = node.metadata
    names = [scope["name"] for scope in meta.pop("inclusive_scopes", [])]
    start, end = meta.pop("start_byte"), meta.pop("end_byte")
    meta["scope_path"] = ".".join(names) or None
    meta["parent_hierarchy"] = ".".join(names[:-1]) or None
    meta["hierarchy_level"] = len(names)
    line = source.count(b"\n", 0, start) + 1
    meta["end_line"] = line + source[start:end].rstrip().count(b"\n")
    # The parser marks each body it left out with a random node id, which is noise for search.
    text = re.sub(r"# Code replaced for brevity\. See node_id \S+", "...", node.text)
    # It also leaves decorators such as @app.route("/login") out of the function they belong to.
    meta["start_line"] = decorators.get(line, line) if names else line
    above = source.split(b"\n")[meta["start_line"] - 1 : line - 1]
    node.set_content(b"".join(part + b"\n" for part in above).decode() + text)
    hide_metadata(node)


def hide_metadata(node: BaseNode) -> None:
    """Let models see only the file and the scope, not line numbers or local folders."""
    hidden = [key for key in node.metadata if key not in ("file_path", "scope_path")]
    node.excluded_embed_metadata_keys = hidden
    node.excluded_llm_metadata_keys = hidden


def _whole_file(document: Document) -> TextNode:
    """One node for a file that cannot be parsed."""
    meta = {**document.metadata, "scope_path": None, "parent_hierarchy": None}
    meta |= {"hierarchy_level": 0, "start_line": 1, "end_line": len(document.text.splitlines())}
    node = TextNode(text=document.text, metadata=meta)
    hide_metadata(node)
    return node


def parse_documents(documents: list[Document], language: str = "python") -> list[BaseNode]:
    """Split source files into one node per class, method and function."""
    nodes: list[BaseNode] = []
    for document in documents:
        if not document.text.strip():
            continue
        try:
            parsed = create_code_hierarchy_parser(language).get_nodes_from_documents([document])
        except (ValueError, RecursionError) as error:
            logger.warning("%s kept whole: %s", document.metadata.get("file_path"), error)
            nodes.append(_whole_file(document))
            continue
        source = document.text.encode("utf-8")
        decorators = _first_decorators(document.text) if language == "python" else {}
        for node in parsed:
            _describe(node, source, decorators)
        nodes.extend(parsed)
    return nodes


def _sentences(text: str) -> list[str]:
    """The text cut after each sentence, with nothing left out.

    The splitter's default needs NLTK data, which NLTK refuses to read when pip installed
    it group-writable, as it does by default on Ubuntu.
    """
    return [part for part in re.split(r"(?<=[.!?]\s)", text) if part]


def split_documents(documents: list[Document]) -> list[BaseNode]:
    """Python files by class and function, every other file by passage."""
    code = [d for d in documents if d.metadata["file_path"].endswith(".py")]
    nodes = parse_documents(code)
    splitter = SentenceSplitter(
        chunk_size=256, chunk_overlap=32, chunking_tokenizer_fn=_sentences
    )
    for document in documents:
        if document in code or not document.text.strip():
            continue
        for node in splitter.get_nodes_from_documents([document]):
            start = node.start_char_idx or 0
            end = node.end_char_idx or len(document.text)
            node.metadata["start_line"] = document.text.count("\n", 0, start) + 1
            node.metadata["end_line"] = document.text.count("\n", 0, end) + 1
            hide_metadata(node)
            nodes.append(node)
    return nodes


def parse_code_to_nodes(
    code_dir: Optional[Path] = None,
    language: str = "python",
) -> list[BaseNode]:
    """
    Parse all Python files in code_dir into AST-aware semantic nodes.

    Each node carries its scope (such as RetryPolicy.execute) and its line numbers.
    """
    target_dir = code_dir or DEFAULT_CODE_DIR
    nodes = parse_documents(load_code_documents(target_dir), language)
    logger.info("Parsed %d AST-aware nodes from %s", len(nodes), target_dir)
    return nodes


def summarize_node_hierarchy(nodes: list[BaseNode]) -> list[dict[str, Any]]:
    """Extract hierarchy metadata from parsed nodes for inspection."""
    summaries: list[dict[str, Any]] = []

    for node in nodes:
        meta = node.metadata or {}
        summaries.append(
            {
                "node_id": node.node_id,
                "file_path": meta.get("file_path", "unknown"),
                "hierarchy_level": meta.get("hierarchy_level"),
                "parent_hierarchy": meta.get("parent_hierarchy"),
                "scope_path": meta.get("scope_path"),
                "start_line": meta.get("start_line"),
                "end_line": meta.get("end_line"),
                "char_count": len(node.get_content(metadata_mode=MetadataMode.NONE)),
                "preview": node.get_content(metadata_mode=MetadataMode.NONE)[:120],
            }
        )

    return summaries
