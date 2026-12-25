"""Load source files from a GitHub repository or a local folder."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath
from typing import Optional, Sequence

from dotenv import load_dotenv
from llama_index.core import Document

logger = logging.getLogger(__name__)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_FALLBACK = PROJECT_ROOT / "sample_repo"
SKIPPED_FOLDERS = {"__pycache__", "node_modules", "venv", "env", "build", "dist"}
SKIPPED_ON_GITHUB = SKIPPED_FOLDERS | {"tests", "test"}


@dataclass(frozen=True)
class GitHubRepoConfig:
    """Configuration for GitHub repository ingestion."""

    owner: str
    repo: str
    branch: str = "main"
    github_token: Optional[str] = None

    @classmethod
    def from_env(cls) -> Optional["GitHubRepoConfig"]:
        """Load GitHub repo settings from environment variables."""
        owner = os.getenv("GITHUB_REPO_OWNER", "").strip()
        repo = os.getenv("GITHUB_REPO_NAME", "").strip()
        token = os.getenv("GITHUB_TOKEN", "").strip() or None
        branch = os.getenv("GITHUB_BRANCH", "").strip() or "main"

        if not owner or not repo:
            return None

        return cls(owner=owner, repo=repo, branch=branch, github_token=token)

    @property
    def is_authenticated(self) -> bool:
        return bool(self.github_token)


def _is_skipped(path: PurePath, folders: set[str]) -> bool:
    """Whether a file is hidden, or inside a hidden folder or one of the given ones."""
    return any(part.startswith(".") for part in path.parts) or not folders.isdisjoint(
        path.parts[:-1]
    )


def load_documents_from_github(config: GitHubRepoConfig) -> list[Document]:
    """
    Ingest a GitHub repository using LlamaIndex GithubRepositoryReader.

    Raises if the token is missing or the API call fails.
    """
    from llama_index.readers.github import GithubClient, GithubRepositoryReader

    if not config.github_token:
        raise ValueError("GITHUB_TOKEN is required to read a GitHub repository")

    logger.info("Loading %s/%s (branch=%s)", config.owner, config.repo, config.branch)
    reader = GithubRepositoryReader(
        github_client=GithubClient(github_token=config.github_token),
        owner=config.owner,
        repo=config.repo,
        filter_file_extensions=(
            [".py", ".md", ".txt", ".yaml", ".yml", ".json"],
            GithubRepositoryReader.FilterType.INCLUDE,
        ),
        filter_directories=(
            # The reader compares the start of the path, so "test" would also skip test_utils.py.
            [f"{folder}/" for folder in sorted(SKIPPED_ON_GITHUB)],
            GithubRepositoryReader.FilterType.EXCLUDE,
        ),
    )
    documents = [
        document
        for document in reader.load_data(branch=config.branch)
        if not _is_skipped(PurePosixPath(document.metadata["file_path"]), SKIPPED_ON_GITHUB)
    ]
    logger.info("Loaded %d documents from GitHub", len(documents))
    return documents


def load_documents_from_local(
    directory: Path = DEFAULT_LOCAL_FALLBACK,
    extensions: Sequence[str] = (".py", ".md", ".txt"),
) -> list[Document]:
    """Load source files from a local directory, with paths relative to it."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a folder: {directory}")

    documents = []
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if _is_skipped(relative, SKIPPED_FOLDERS):
            continue
        if path.suffix not in extensions or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        documents.append(Document(text=text, metadata={"file_path": relative.as_posix()}))
    logger.info("Loaded %d documents from local path %s", len(documents), directory)
    return documents


def load_repository_documents(
    config: Optional[GitHubRepoConfig] = None,
    local_fallback: Path = DEFAULT_LOCAL_FALLBACK,
) -> tuple[list[Document], str]:
    """
    Load the configured GitHub repository, or a local folder when none is configured.

    A GitHub repository that cannot be read is an error. Searching some other code
    instead would give answers about the wrong project.

    Returns (documents, source_description).
    """
    cfg = config or GitHubRepoConfig.from_env()
    if cfg is None:
        return load_documents_from_local(local_fallback), f"local:{local_fallback}"

    try:
        documents = load_documents_from_github(cfg)
    except Exception as error:
        raise RuntimeError(f"Could not read GitHub repo {cfg.owner}/{cfg.repo}: {error}") from error
    return documents, f"github:{cfg.owner}/{cfg.repo}@{cfg.branch}"
