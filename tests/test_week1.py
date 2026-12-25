import json
from types import SimpleNamespace

import pytest

from src.week1_foundations import config
from src.week1_foundations.experiment import (
    TARGET_SENTENCE,
    _get_encoding,
    build_lost_in_the_middle_context,
    run_async_classification_demo,
)


def test_missing_keys_are_named():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        config.get_openai_client()
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        config.get_anthropic_client()


def test_default_models_can_be_changed_without_editing_code(monkeypatch):
    # claude-3-5-haiku-20241022 was retired in February 2026, so calls to it fail.
    assert config.get_settings().anthropic_model != "claude-3-5-haiku-20241022"
    monkeypatch.setenv("OPENAI_MODEL", "some-model")
    monkeypatch.setenv("ANTHROPIC_MODEL", "other-model")
    config.get_settings.cache_clear()
    settings = config.get_settings()
    assert (settings.openai_model, settings.anthropic_model) == ("some-model", "other-model")


def test_target_sentence_sits_in_the_middle():
    context, position = build_lost_in_the_middle_context(total_tokens=1000)
    assert context.count(TARGET_SENTENCE) == 1
    assert 450 < position < 520
    assert abs(len(_get_encoding().encode(context)) - 1000) <= 30  # tokens merge at the joins


async def test_classification_prompt_shows_valid_json_braces():
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        message = SimpleNamespace(content='{"label": "positive", "confidence": 0.9}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    answer = await run_async_classification_demo(client, "m", "Great!")
    assert json.loads(answer)["label"] == "positive"
    assert "{{" not in sent["messages"][1]["content"]
