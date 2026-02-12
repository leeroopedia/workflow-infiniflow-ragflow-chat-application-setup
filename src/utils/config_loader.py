"""
Load and merge YAML configuration files.

Reads the default config from ``config/default.yaml`` and optionally
overlays values from a user-provided config file.
"""

import logging
from pathlib import Path
from typing import Any

import yaml

from src.models.dialog import DialogConfig, LLMSettings, PromptConfig, RetrievalSettings

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CONFIG = _PROJECT_ROOT / "config" / "default.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*, returning a new dict."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration from YAML files.

    Reads ``config/default.yaml`` as the base, then merges in the optional
    *config_path* file. Returns the merged dict.

    Args:
        config_path: Path to an override YAML file. If ``None``, only
            defaults are used.

    Returns:
        Merged configuration dict.
    """
    with open(_DEFAULT_CONFIG, "r") as f:
        config = yaml.safe_load(f) or {}

    if config_path:
        path = Path(config_path)
        if path.exists():
            logger.info("Loading config override from %s", path)
            with open(path, "r") as f:
                override = yaml.safe_load(f) or {}
            config = _deep_merge(config, override)
        else:
            logger.warning("Config file not found: %s (using defaults)", path)

    return config


def config_to_dialog(config: dict[str, Any]) -> DialogConfig:
    """Convert a raw config dict into a :class:`DialogConfig`.

    Args:
        config: Dict loaded by :func:`load_config`.

    Returns:
        Validated DialogConfig instance.
    """
    dialog_section = config.get("dialog", {})
    llm_section = config.get("llm", {})
    retrieval_section = config.get("retrieval", {})
    prompt_section = config.get("prompt", {})

    return DialogConfig(
        name=dialog_section.get("name", "My RAG Chat"),
        description=dialog_section.get("description", "A RAG-powered chat application"),
        language=dialog_section.get("language", "English"),
        kb_ids=config.get("knowledge_bases", []),
        llm=LLMSettings(
            model_id=llm_section.get("model_id", ""),
            temperature=llm_section.get("temperature", 0.1),
            top_p=llm_section.get("top_p", 0.3),
            frequency_penalty=llm_section.get("frequency_penalty", 0.7),
            presence_penalty=llm_section.get("presence_penalty", 0.4),
            max_tokens=llm_section.get("max_tokens", 512),
        ),
        retrieval=RetrievalSettings(
            similarity_threshold=retrieval_section.get("similarity_threshold", 0.2),
            vector_similarity_weight=retrieval_section.get("vector_similarity_weight", 0.3),
            top_n=retrieval_section.get("top_n", 6),
            top_k=retrieval_section.get("top_k", 1024),
            rerank_id=retrieval_section.get("rerank_id", ""),
        ),
        prompt=PromptConfig(
            system=prompt_section.get("system", PromptConfig().system),
            prologue=prompt_section.get("prologue", PromptConfig().prologue),
            empty_response=prompt_section.get("empty_response", PromptConfig().empty_response),
        ),
    )
