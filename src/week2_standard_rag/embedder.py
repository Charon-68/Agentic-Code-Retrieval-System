"""Embedding generation wrapper for OpenAI and optional local models."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Sequence

import tiktoken
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from openai import AsyncOpenAI, OpenAI

from src.week1_foundations.config import (
    get_async_openai_client,
    get_openai_client,
    get_settings,
)

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_DIMENSIONS = 1536
MAX_OPENAI_TOKENS = 8192  # per text, for every OpenAI embedding model


class BaseEmbedder(ABC):
    """Abstract interface for text embedding providers."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts synchronously."""

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([query])[0]

    async def aembed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts without blocking the event loop."""
        return await asyncio.to_thread(self.embed_texts, texts)

    async def aembed_query(self, query: str) -> list[float]:
        """Asynchronously embed a single query string."""
        return (await self.aembed_texts([query]))[0]


def cut_to_token_limit(texts: Sequence[str]) -> list[str]:
    """Shorten texts that OpenAI would reject, such as a file that is one huge table."""
    cut = []
    for text in texts:
        # A token is at least one byte, so most texts need no counting.
        if len(text.encode()) > MAX_OPENAI_TOKENS:
            encoding = tiktoken.get_encoding("cl100k_base")
            tokens = encoding.encode(text, disallowed_special=())
            if len(tokens) > MAX_OPENAI_TOKENS:
                text = encoding.decode(tokens[:MAX_OPENAI_TOKENS])
        cut.append(text)
    return cut


class OpenAIEmbedder(BaseEmbedder):
    """Wrapper around OpenAI's text-embedding-3-small (or compatible) API."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        client: OpenAI | None = None,
        async_client: AsyncOpenAI | None = None,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self._client = client or get_openai_client()
        self._async_client = async_client or get_async_openai_client()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        logger.debug("Embedding %d texts with model=%s", len(texts), self.model)
        response = self._client.embeddings.create(
            model=self.model,
            input=cut_to_token_limit(texts),
            dimensions=self.dimensions,
        )
        return [item.embedding for item in response.data]

    async def aembed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        response = await self._async_client.embeddings.create(
            model=self.model,
            input=cut_to_token_limit(texts),
            dimensions=self.dimensions,
        )
        return [item.embedding for item in response.data]


class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Local embedding fallback using sentence-transformers.

    Requires: pip install sentence-transformers
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers"
            ) from exc

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        logger.info("Loaded local SentenceTransformer model: %s", model_name)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(list(texts), convert_to_numpy=True)
        return embeddings.tolist()


class LocalEmbedder(BaseEmbedder):
    """
    all-MiniLM-L6-v2 on the CPU, using the ONNX runtime that ChromaDB already installs.

    Free and private: no key, and no text leaves the machine. The model (80 MB) is
    downloaded once, on first use. It reads the first 256 tokens of each text.
    """

    def __init__(self) -> None:
        self._model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])

    @staticmethod
    def is_downloaded() -> bool:
        return (ONNXMiniLM_L6_V2.DOWNLOAD_PATH / "onnx" / "model.onnx").exists()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vector.tolist() for vector in self._model(list(texts))]


def create_embedder(prefer_local: bool = False) -> BaseEmbedder:
    """OpenAI embeddings when OPENAI_API_KEY is set, otherwise the free local model."""
    if prefer_local or not get_settings().openai_api_key:
        return LocalEmbedder()
    return OpenAIEmbedder()
