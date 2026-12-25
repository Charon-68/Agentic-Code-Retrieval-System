"""Hybrid dense vector + sparse BM25 retrieval using LlamaIndex."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from llama_index.core import VectorStoreIndex
from llama_index.core.indices.vector_store.retrievers import VectorIndexRetriever
from llama_index.core.llms import MockLLM
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import BaseNode, Document, NodeWithScore, QueryBundle
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.retrievers.bm25 import BM25Retriever

from src.week1_foundations.config import get_settings
from src.week2_standard_rag.embedder import BaseEmbedder, create_embedder
from src.week3_ast_rag.embedding import LlamaIndexEmbedder
from src.week3_ast_rag.parser import split_documents

logger = logging.getLogger(__name__)


@dataclass
class HybridSearchConfig:
    """Configuration for hybrid retrieval fusion."""

    vector_top_k: int = 5
    bm25_top_k: int = 5
    fusion_top_k: int = 5
    fusion_mode: str = "reciprocal_rerank"


class KeywordRetriever(BM25Retriever):
    """BM25 that leaves out chunks sharing no word with the query.

    BM25Retriever always returns k chunks, and rank fusion looks only at the order, so
    chunks with a score of zero would push real matches down.
    """

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return [node for node in super()._retrieve(query_bundle) if node.score > 0]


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
    ) -> None:
        self.config = config or HybridSearchConfig()
        self.documents = documents
        self.nodes: list[BaseNode] = split_documents(documents)
        if not self.nodes:
            raise ValueError("There is no text to index in these documents")

        self._index = VectorStoreIndex(
            self.nodes, embed_model=LlamaIndexEmbedder(embedder or create_embedder())
        )
        self._vector_retriever = VectorIndexRetriever(
            index=self._index, similarity_top_k=self.config.vector_top_k
        )
        self._bm25_retriever = KeywordRetriever.from_defaults(
            nodes=self.nodes, similarity_top_k=min(self.config.bm25_top_k, len(self.nodes))
        )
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

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[NodeWithScore]:
        """Run hybrid fusion retrieval without LLM synthesis."""
        k = min(top_k or self.config.fusion_top_k, len(self.nodes))
        self._vector_retriever.similarity_top_k = max(k, self.config.vector_top_k)
        self._bm25_retriever.similarity_top_k = min(
            max(k, self.config.bm25_top_k), len(self.nodes)
        )
        self._fusion_retriever.similarity_top_k = k
        return self._fusion_retriever.retrieve(query)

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
