"""Use this project's embedders inside LlamaIndex."""

from __future__ import annotations

from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.embeddings import BaseEmbedding

from src.week2_standard_rag.embedder import BaseEmbedder


class LlamaIndexEmbedder(BaseEmbedding):
    """Adapter from BaseEmbedder to the interface LlamaIndex expects."""

    _embedder: BaseEmbedder = PrivateAttr()

    def __init__(self, embedder: BaseEmbedder) -> None:
        super().__init__(model_name=type(embedder).__name__, embed_batch_size=32)
        self._embedder = embedder

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embedder.embed_query(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return await self._embedder.aembed_query(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embedder.embed_texts([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_texts(texts)
