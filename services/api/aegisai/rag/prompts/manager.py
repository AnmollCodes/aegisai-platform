"""
AegisAI — Prompt & Retrieval Configuration Manager

Loads and formats versioned YAML prompts and retrieval configurations.
Ensures experiments and benchmarks are pinned to specific versions.
"""

from __future__ import annotations

from pathlib import Path

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel

from aegisai.logging import get_logger
from aegisai.rag.types import ScoredChunk

logger = get_logger(__name__)


class PromptTemplate(BaseModel):
    """Loaded prompt template structure."""

    version: str
    description: str = ""
    system_prompt: str
    user_template: str
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 1024


class RetrievalConfig(BaseModel):
    """Loaded retrieval configuration parameters."""

    version: str
    description: str = ""
    top_k: int = 5
    retrieval_mode: str = "hybrid"  # vector | fts | hybrid
    vector_weight: float = 0.6
    fts_weight: float = 0.4
    rrf_k: int = 60
    enable_reranking: bool = True
    chunk_size: int = 512
    chunk_overlap: int = 64
    embedding_model: str = "bge-small-en-v1.5"
    reranker_model: str = "bge-reranker-v2-m3"


class PromptManager:
    """Manages prompt template loading and context string compilation."""

    def __init__(self, prompts_dir: Path | None = None) -> None:
        if prompts_dir is not None:
            self.prompts_dir = prompts_dir
        else:
            # Locate root /prompts directory
            current = Path(__file__).resolve()
            # Climb until we find .git or reach repo root
            repo_root = current.parents[5] if len(current.parents) > 5 else current.parents[-1]
            for p in current.parents:
                if (p / "prompts" / "answer_v1.yaml").exists() or (p / ".git").exists():
                    repo_root = p
                    break
            self.prompts_dir = repo_root / "prompts"

        self._cached_prompts: dict[str, PromptTemplate] = {}

    def load_prompt(self, version: str = "answer_v1") -> PromptTemplate:
        """Load a prompt version from disk or cached dictionary."""
        if version in self._cached_prompts:
            return self._cached_prompts[version]

        file_path = self.prompts_dir / f"{version}.yaml"
        if file_path.exists():
            with open(file_path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
            prompt = PromptTemplate(**data)
            self._cached_prompts[version] = prompt
            return prompt

        # Fallback default prompt
        logger.warning(
            "prompt_version_not_found_using_default", version=version, path=str(file_path)
        )
        default_prompt = PromptTemplate(
            version="default",
            description="Default fallback prompt",
            system_prompt=(
                "You are AegisAI, an enterprise intelligence platform. "
                "Answer the user's question based strictly on the provided Context. "
                "Cite your sources with [1], [2] brackets. If the context does not contain "
                "sufficient information, state that you cannot answer."
            ),
            user_template="Context:\n{{ context }}\n\nQuestion: {{ query }}\n\nAnswer:",
        )
        self._cached_prompts[version] = default_prompt
        return default_prompt

    @staticmethod
    def build_context_string(chunks: list[ScoredChunk]) -> str:
        """Format retrieved passages into a clean enumerated context block."""
        if not chunks:
            return "[No relevant organizational context found]"

        passages: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            title = chunk.document_title or "Document"
            passage = f"[{i}] (Source: {title})\n{chunk.content.strip()}"
            passages.append(passage)

        return "\n\n".join(passages)

    def format_user_prompt(self, template: PromptTemplate, query: str, context: str) -> str:
        """Interpolate query and context into the prompt template."""
        formatted = template.user_template.replace("{{ query }}", query)
        return formatted.replace("{{ context }}", context)


class RetrievalConfigManager:
    """Manages retrieval configuration loading."""

    def __init__(self, configs_dir: Path | None = None) -> None:
        if configs_dir is not None:
            self.configs_dir = configs_dir
        else:
            current = Path(__file__).resolve()
            repo_root = current.parents[5] if len(current.parents) > 5 else current.parents[-1]
            for p in current.parents:
                if (p / "retrieval" / "config_v1.yaml").exists() or (p / ".git").exists():
                    repo_root = p
                    break
            self.configs_dir = repo_root / "retrieval"

        self._cached_configs: dict[str, RetrievalConfig] = {}

    def load_config(self, version: str = "config_v1") -> RetrievalConfig:
        """Load retrieval configuration by version name."""
        if version in self._cached_configs:
            return self._cached_configs[version]

        file_path = self.configs_dir / f"{version}.yaml"
        if file_path.exists():
            with open(file_path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
            config = RetrievalConfig(**data)
            self._cached_configs[version] = config
            return config

        # Fallback default configuration
        default_config = RetrievalConfig(version="default")
        self._cached_configs[version] = default_config
        return default_config
