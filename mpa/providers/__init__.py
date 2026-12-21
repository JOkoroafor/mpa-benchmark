"""One adapter per provider, all behind the same interface (see base.py)."""
from __future__ import annotations

from ..common import MPAError
from ..config import Config, ModelEntry
from .base import Generation, Provider, ProviderError, Usage, usage_cost

__all__ = ["Generation", "Provider", "ProviderError", "Usage", "usage_cost", "make_provider"]


def make_provider(entry: ModelEntry, cfg: Config) -> Provider:
    """Build the adapter for a model or judge entry. SDKs are imported only when
    a provider is used, so a missing package affects only that provider."""
    timeout_s = float(cfg["run"]["request_timeout_s"])
    max_retries = int(cfg["run"]["max_retries"])
    try:
        if entry.provider == "anthropic":
            from .anthropic_provider import AnthropicProvider

            return AnthropicProvider(entry, timeout_s, max_retries)
        if entry.provider == "openai":
            from .openai_provider import OpenAIProvider

            return OpenAIProvider(entry, timeout_s, max_retries)
        if entry.provider == "openai_compatible":
            from .openai_provider import OpenAICompatProvider

            return OpenAICompatProvider(entry, timeout_s, max_retries)
        if entry.provider == "google":
            from .google_provider import GoogleProvider

            return GoogleProvider(entry, timeout_s, max_retries)
        if entry.provider == "mock":
            from .mock import MockProvider

            return MockProvider(entry, metadata_path=cfg.path("metadata"))
    except ImportError as e:
        raise MPAError(
            f"The SDK for provider '{entry.provider}' is not installed ({e}). "
            "Run: pip install -r requirements.txt"
        ) from e
    raise MPAError(f"Unknown provider {entry.provider!r} for '{entry.name}'")
