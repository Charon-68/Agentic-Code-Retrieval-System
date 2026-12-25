"""Shared helpers. No test needs an API key or makes a paid call."""

import re
import zlib

import pytest

from src.week1_foundations import config
from src.week2_standard_rag.embedder import BaseEmbedder

KEYS = (
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GITHUB_TOKEN", "GITHUB_REPO_OWNER",
    "GITHUB_REPO_NAME", "GITHUB_BRANCH",
)


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    """Remove every key, so that a test can never make a paid call."""
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


class WordEmbedder(BaseEmbedder):
    """Counts words into 256 buckets. Texts that share words are close to each other."""

    def embed_texts(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * 256
            for word in re.findall(r"[a-z]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).lower()):
                vector[zlib.crc32(word.encode()) % 256] += 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture
def embedder():
    return WordEmbedder()
