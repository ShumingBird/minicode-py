from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

from minicode_py.credentials import CredentialStore


class ConfigError(RuntimeError):
    pass


class ProviderConfig(BaseModel):
    type: str = "openai_compatible"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    api_key_env: str = "DEEPSEEK_API_KEY"
    profile: str = "default"
    api_key: str = Field(repr=False)


class AppConfig(BaseModel):
    data_dir: Path
    provider: ProviderConfig

    @classmethod
    def default(
        cls,
        *,
        data_dir: Path,
        provider: str = "deepseek",
        base_url: str | None = None,
        model: str | None = None,
        profile: str = "default",
        api_key_override: str | None = None,
        credential_store: CredentialStore | None = None,
        prefer_credentials: bool = False,
    ) -> AppConfig:
        defaults = {
            "deepseek": ("https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY"),
            "openai": ("https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY"),
        }
        default_url, default_model, key_name = defaults.get(
            provider.lower(), ("https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY")
        )
        resolved_url = base_url or os.getenv("MINICODE_PROVIDER_BASE_URL", default_url)
        resolved_model = model or os.getenv("MINICODE_PROVIDER_MODEL", default_model)
        assert resolved_url is not None
        assert resolved_model is not None
        api_key = api_key_override
        if not api_key and prefer_credentials and credential_store is not None:
            api_key = credential_store.get(provider, resolved_url, profile)
        if not api_key:
            api_key = os.getenv(key_name) or (
                os.getenv("DEEPSEEK_API_KEY") if provider == "deepseek" else None
            )
        if not api_key and not prefer_credentials and credential_store is not None:
            api_key = credential_store.get(provider, resolved_url, profile)
        if not api_key:
            raise ConfigError(f"{key_name} is not configured")
        return cls(
            data_dir=data_dir,
            provider=ProviderConfig(
                base_url=resolved_url,
                model=resolved_model,
                api_key_env=key_name,
                profile=profile,
                api_key=api_key,
            ),
        )

    def redacted_json(self) -> str:
        payload = self.model_dump(mode="json")
        payload["provider"]["api_key"] = "[REDACTED]"
        return json.dumps(payload, sort_keys=True)
