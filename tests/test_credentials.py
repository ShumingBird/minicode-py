from pathlib import Path

import pytest

from minicode_py.config import AppConfig, ConfigError
from minicode_py.credentials import (
    CredentialStoreError,
    InMemoryCredentialStore,
    credential_target,
)


def test_memory_store_round_trip_isolated_by_provider_url_and_profile() -> None:
    store = InMemoryCredentialStore()
    store.set("openai", "https://api.openai.com/v1", "sk-openai", "work")
    store.set("deepseek", "https://api.deepseek.com", "sk-deepseek", "work")

    assert store.get("openai", "https://api.openai.com/v1", "work") == "sk-openai"
    assert store.get("openai", "https://api.openai.com/v1", "default") is None
    assert store.get("deepseek", "https://api.deepseek.com", "work") == "sk-deepseek"
    assert store.status("openai", "https://api.openai.com/v1", "work").last4 == "enai"


def test_memory_store_rejects_empty_or_oversized_secret() -> None:
    store = InMemoryCredentialStore()
    with pytest.raises(CredentialStoreError):
        store.set("openai", "https://example.com", "")
    with pytest.raises(CredentialStoreError):
        store.set("openai", "https://example.com", "x" * 16_385)


def test_credential_target_contains_no_secret() -> None:
    target = credential_target("custom", "https://example.com", "profile")
    assert "https" not in target
    assert "profile" in target


def test_config_priority_temporary_then_saved_then_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = InMemoryCredentialStore()
    store.set("deepseek", "https://api.deepseek.com", "saved-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "environment-key")

    temporary = AppConfig.default(
        data_dir=tmp_path,
        api_key_override="temporary-key",
        credential_store=store,
        prefer_credentials=True,
    )
    saved = AppConfig.default(data_dir=tmp_path, credential_store=store, prefer_credentials=True)
    environment = AppConfig.default(data_dir=tmp_path)

    assert temporary.provider.api_key == "temporary-key"
    assert saved.provider.api_key == "saved-key"
    assert environment.provider.api_key == "environment-key"


def test_config_missing_key_reports_environment_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="DEEPSEEK_API_KEY"):
        AppConfig.default(data_dir=tmp_path, credential_store=InMemoryCredentialStore())
