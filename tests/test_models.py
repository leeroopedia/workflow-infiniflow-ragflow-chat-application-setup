"""Tests for data models and configuration validation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.dialog import DialogConfig, LLMSettings, PromptConfig, RetrievalSettings


def test_llm_settings_defaults():
    settings = LLMSettings()
    assert settings.temperature == 0.1
    assert settings.top_p == 0.3
    assert settings.frequency_penalty == 0.7
    assert settings.presence_penalty == 0.4
    assert settings.max_tokens == 512
    assert settings.model_id == ""


def test_retrieval_settings_defaults():
    settings = RetrievalSettings()
    assert settings.similarity_threshold == 0.2
    assert settings.vector_similarity_weight == 0.3
    assert settings.top_n == 6
    assert settings.top_k == 1024
    assert settings.rerank_id == ""


def test_prompt_config_defaults():
    prompt = PromptConfig()
    assert "{knowledge}" in prompt.system
    assert "assistant" in prompt.prologue.lower()
    assert "Sorry" in prompt.empty_response


def test_dialog_config_to_api_payload():
    config = DialogConfig(
        name="Test Chat",
        description="Test description",
        kb_ids=["kb1", "kb2"],
        llm=LLMSettings(model_id="gpt-4", temperature=0.5, max_tokens=1024),
        retrieval=RetrievalSettings(top_n=10, rerank_id="rerank-model"),
    )
    payload = config.to_api_payload()

    assert payload["name"] == "Test Chat"
    assert payload["kb_ids"] == ["kb1", "kb2"]
    assert payload["llm_id"] == "gpt-4"
    assert payload["llm_setting"]["temperature"] == 0.5
    assert payload["llm_setting"]["max_tokens"] == 1024
    assert payload["top_n"] == 10
    assert payload["rerank_id"] == "rerank-model"
    assert payload["prompt_config"]["parameters"] == [{"key": "knowledge", "optional": False}]


def test_dialog_config_payload_omits_empty_model_id():
    config = DialogConfig(name="Test", llm=LLMSettings(model_id=""))
    payload = config.to_api_payload()
    assert "llm_id" not in payload


def test_dialog_config_payload_omits_empty_rerank():
    config = DialogConfig(name="Test", retrieval=RetrievalSettings(rerank_id=""))
    payload = config.to_api_payload()
    assert "rerank_id" not in payload


if __name__ == "__main__":
    test_llm_settings_defaults()
    test_retrieval_settings_defaults()
    test_prompt_config_defaults()
    test_dialog_config_to_api_payload()
    test_dialog_config_payload_omits_empty_model_id()
    test_dialog_config_payload_omits_empty_rerank()
    print("All tests passed!")
