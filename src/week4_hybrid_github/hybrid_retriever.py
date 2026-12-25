"""Hybrid dense vector + sparse BM25 retrieval using LlamaIndex."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

from llama_index.core import VectorStoreIndex
from llama_index.core.indices.vector_store.retrievers import VectorIndexRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import (
    BaseNode,
    Document,
    MetadataMode,
    NodeWithScore,
    QueryBundle,
    TextNode,
)
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.retrievers.bm25 import BM25Retriever

from src.week1_foundations.config import get_settings
from src.week2_standard_rag.embedder import BaseEmbedder, create_embedder
from src.week3_ast_rag.embedding import LlamaIndexEmbedder
from src.week3_ast_rag.parser import split_documents

logger = logging.getLogger(__name__)


@dataclass
class HybridSearchConfig:
    """
    Configuration for hybrid retrieval fusion.

    Each search hands at least its ten best chunks to the merge, even when fewer results
    are wanted. A chunk that is sixth in both rankings should beat one that is fifth in one.
    """

    vector_top_k: int = 10
    bm25_top_k: int = 10
    fusion_top_k: int = 5
    fusion_mode: str = "reciprocal_rerank"


def words_in(name: str) -> list[str]:
    """The words of an identifier: "parseHTTPResponse2" -> parse, HTTP, Response, 2."""
    return re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", name)


def split_identifiers(text: str) -> str:
    """Add the words inside each identifier: "RetryPolicy" -> "RetryPolicy Retry Policy"."""

    def add_words(match: re.Match) -> str:
        words = words_in(match.group())
        return " ".join([match.group(), *words] if len(words) > 1 else [match.group()])

    return re.sub(r"\w+", add_words, text)


class KeywordRetriever(BaseRetriever):
    """
    BM25 over code, with identifiers also indexed by the words inside them.

    Chunks that share no word with the query are left out. BM25Retriever always returns
    k chunks, and rank fusion looks only at the order, so chunks with a score of zero
    would push real matches down.
    """

    def __init__(self, nodes: list[BaseNode], similarity_top_k: int = 5) -> None:
        self._nodes = {node.node_id: node for node in nodes}
        texts = [
            TextNode(id_=node.node_id, text=split_identifiers(node.get_content(MetadataMode.EMBED)))
            for node in nodes
        ]
        self._bm25 = BM25Retriever.from_defaults(
            nodes=texts, similarity_top_k=min(similarity_top_k, len(nodes))
        )
        super().__init__()

    @property
    def similarity_top_k(self) -> int:
        return self._bm25.similarity_top_k

    @similarity_top_k.setter
    def similarity_top_k(self, value: int) -> None:
        self._bm25.similarity_top_k = min(value, len(self._nodes))

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        found = self._bm25.retrieve(split_identifiers(query_bundle.query_str))
        return [
            NodeWithScore(node=self._nodes[hit.node.node_id], score=hit.score)
            for hit in found
            if hit.score > 0
        ]


class HybridRetriever:
    """
    Combines dense vector search with sparse BM25 lexical matching.

    Fusion retriever merges ranked results so exact keyword matches (error codes,
    class/method names) surface alongside semantically similar chunks. Python code is
    indexed by class and function, so every result is a whole one with its line numbers.
    """

    def __init__(
        self,
        documents: list[Document],
        config: Optional[HybridSearchConfig] = None,
        embedder: Optional[BaseEmbedder] = None,
        nodes: Optional[list[BaseNode]] = None,
    ) -> None:
        self.config = config or HybridSearchConfig()
        self.documents = documents
        self.nodes = split_documents(documents) if nodes is None else nodes
        if not self.nodes:
            raise ValueError("There is no text to index in these documents")

        self._index = VectorStoreIndex(
            self.nodes, embed_model=LlamaIndexEmbedder(embedder or create_embedder())
        )
        self._vector_retriever = VectorIndexRetriever(
            index=self._index, similarity_top_k=self.config.vector_top_k
        )
        self._bm25_retriever = KeywordRetriever(self.nodes, self.config.bm25_top_k)
        self._fusion_retriever = QueryFusionRetriever(
            retrievers=[self._vector_retriever, self._bm25_retriever],
            llm=MockLLM(),  # only used to rewrite queries, which num_queries=1 turns off
            similarity_top_k=self.config.fusion_top_k,
            num_queries=1,
            mode=self.config.fusion_mode,
            use_async=False,
        )
        logger.info("HybridRetriever ready with %d chunks", len(self.nodes))

    @property
    def index(self) -> VectorStoreIndex:
        return self._index

    def retrieve(
        self, query: str, top_k: Optional[int] = None, mode: str = "hybrid"
    ) -> list[NodeWithScore]:
        """Search by meaning ("vector"), by shared words ("keyword") or both ("hybrid")."""
        k = min(top_k or self.config.fusion_top_k, len(self.nodes))
        self._vector_retriever.similarity_top_k = max(k, self.config.vector_top_k)
        self._bm25_retriever.similarity_top_k = max(k, self.config.bm25_top_k)
        self._fusion_retriever.similarity_top_k = k
        chosen = {
            "vector": self._vector_retriever,
            "keyword": self._bm25_retriever,
            "hybrid": self._fusion_retriever,
        }[mode]
        return chosen.retrieve(query)[:k]

    def query(self, query: str) -> str:
        """Run full hybrid RAG query with LLM answer synthesis. Needs an OpenAI key."""
        settings = get_settings()
        if not settings.openai_api_key:
            raise ValueError("Writing an answer needs OPENAI_API_KEY. See .env.example")
        llm = LlamaOpenAI(
            model=settings.openai_model, temperature=0.0, api_key=settings.openai_api_key
        )
        engine = RetrieverQueryEngine(
            retriever=self._fusion_retriever,
            response_synthesizer=get_response_synthesizer(llm=llm),
        )
        return str(engine.query(query))

    def retrieve_with_references(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve fused results with file/line references for terminal display.

        Line numbers are extracted from node metadata when available.
        """
        nodes = self.retrieve(query, top_k=top_k)
        results: list[dict[str, Any]] = []

        for rank, node_with_score in enumerate(nodes, start=1):
            node = node_with_score.node
            meta = node.metadata or {}
            file_path = (
                meta.get("file_path")
                or meta.get("file_name")
                or meta.get("filename")
                or "unknown"
            )
            start_line = meta.get("start_line") or meta.get("line_number")
            end_line = meta.get("end_line")
            line_ref = (
                f"{file_path}:{start_line}-{end_line}"
                if start_line and end_line
                else f"{file_path}:{start_line}"
                if start_line
                else file_path
            )

            results.append(
                {
                    "rank": rank,
                    "score": round(node_with_score.score or 0.0, 4),
                    "file_path": file_path,
                    "line_reference": line_ref,
                    "scope_path": meta.get("scope_path"),
                    "text": node.get_content(),
                }
            )

        return results
