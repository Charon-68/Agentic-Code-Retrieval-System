"""Terminal interface for hybrid codebase search."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Optional

from src.week1_foundations.config import is_openai_configured
from src.week2_standard_rag.embedder import BaseEmbedder, create_embedder
from src.week4_hybrid_github.github_loader import (
    GitHubRepoConfig,
    load_documents_from_local,
    load_repository_documents,
)
from src.week4_hybrid_github.hybrid_retriever import HybridRetriever, HybridSearchConfig

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("bm25s").setLevel(logging.WARNING)  # It turns on its own debug output.
logger = logging.getLogger(__name__)

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║         Agentic Codebase RAG — Hybrid Search CLI             ║
║   Semantic concepts  +  Exact keywords (BM25 fusion)         ║
╚══════════════════════════════════════════════════════════════╝
"""

EXAMPLE_QUERIES = [
    "ERROR_CODE_AUTH_FAILURE",
    "RetryPolicy exponential backoff",
    "How does DatabaseConnection handle retries?",
    "validate_config missing keys",
    "architectural layout of database connection module",
]


def format_results(results: list[dict], max_lines: int = 12) -> str:
    """Format retrieval results for terminal output."""
    if not results:
        return "  (no results)"

    lines: list[str] = []
    for item in results:
        code = item["text"].splitlines()
        lines.append(f"\n  [{item['rank']}] score={item['score']} | {item['line_reference']}")
        if item.get("scope_path"):
            lines.append(f"      scope: {item['scope_path']}")
        lines.append("      ─────────────────────────────────────")
        lines += [f"      {line}" for line in code[:max_lines]]
        if len(code) > max_lines:
            left = len(code) - max_lines
            lines.append(f"      … {left} more line{'s' if left > 1 else ''}")

    return "\n".join(lines)


class CodebaseSearchApp:
    """Interactive terminal runtime for hybrid codebase queries."""

    def __init__(
        self,
        retriever: HybridRetriever,
        source: str,
    ) -> None:
        self.retriever = retriever
        self.source = source

    def run_query(self, query: str, top_k: int = 5, synthesize: bool = False) -> None:
        """Execute a single query and print fused results."""
        print(f"\n🔍 Query: {query}")
        print(f"   Source: {self.source}")
        print("─" * 60)

        results = self.retriever.retrieve_with_references(query, top_k=top_k)
        print(format_results(results))

        if synthesize and not is_openai_configured():
            print("\n--synthesize needs OPENAI_API_KEY. The search results above do not.")
        elif synthesize:
            print("\n💡 Synthesized Answer:")
            print("─" * 60)
            try:
                print(f"   {self.retriever.query(query)}")
            except Exception as error:  # a bad key or model name must not hide the results
                print(f"   Could not write an answer: {error}")

    def run_interactive(self, top_k: int = 5, synthesize: bool = False) -> None:
        """REPL loop for continuous querying."""
        print(BANNER)
        print(f"Indexed source: {self.source}")
        print("\nExample queries:")
        for i, q in enumerate(EXAMPLE_QUERIES, 1):
            print(f"  {i}. {q}")
        print("\nCommands: 'quit'/'exit' to leave, 'examples' to reprint samples\n")

        while True:
            try:
                user_input = input("codebase> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if not user_input:
                continue
            if user_input.lower() in {"quit", "exit", "q"}:
                print("Goodbye.")
                break
            if user_input.lower() == "examples":
                for i, q in enumerate(EXAMPLE_QUERIES, 1):
                    print(f"  {i}. {q}")
                continue

            self.run_query(user_input, top_k=top_k, synthesize=synthesize)


def build_app(
    github_config: Optional[GitHubRepoConfig] = None,
    local_dir: Optional[Path] = None,
    search_config: Optional[HybridSearchConfig] = None,
    embedder: Optional[BaseEmbedder] = None,
) -> CodebaseSearchApp:
    """Load documents and construct the search application."""
    if local_dir:
        documents, source = load_documents_from_local(local_dir), f"local:{local_dir}"
    else:
        documents, source = load_repository_documents(config=github_config)
    if not documents:
        raise RuntimeError("No documents loaded for indexing")

    retriever = HybridRetriever(documents=documents, config=search_config, embedder=embedder)
    return CodebaseSearchApp(retriever=retriever, source=source)


async def arun_query(app: CodebaseSearchApp, query: str, top_k: int = 5) -> None:
    """Async wrapper for non-blocking query execution in async contexts."""
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, app.run_query, query, top_k, False)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for Week 4 hybrid search app."""
    parser = argparse.ArgumentParser(
        description="Hybrid codebase search — vector + BM25 fusion",
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Single query (omit for interactive mode)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of fused results to return",
    )
    parser.add_argument(
        "--synthesize",
        action="store_true",
        help="Also generate an LLM-synthesized answer",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        help="Folder to search (default: the GitHub repo in .env, or the bundled sample)",
    )
    parser.add_argument(
        "--local-embeddings",
        action="store_true",
        help="Use the free local model even when OPENAI_API_KEY is set",
    )
    args = parser.parse_args(argv)

    try:
        embedder = create_embedder(prefer_local=args.local_embeddings)
        print(f"Embeddings: {type(embedder).__name__}")
        app = build_app(local_dir=args.local_dir, embedder=embedder)
    except Exception as exc:
        logger.error("Failed to initialize app: %s", exc)
        return 1

    if args.query:
        app.run_query(args.query, top_k=args.top_k, synthesize=args.synthesize)
    else:
        app.run_interactive(top_k=args.top_k, synthesize=args.synthesize)

    return 0


if __name__ == "__main__":
    sys.exit(main())
