"""Provider environment names in credential resolution order."""

from __future__ import annotations

import os

from batchwork.types import BatchProvider

API_KEY_NAMES: dict[BatchProvider, tuple[str, ...]] = {
    BatchProvider.ANTHROPIC: ("ANTHROPIC_API_KEY",),
    BatchProvider.AZURE: ("AZURE_API_KEY", "AZURE_OPENAI_API_KEY"),
    BatchProvider.GOOGLE: ("GOOGLE_GENERATIVE_AI_API_KEY", "GEMINI_API_KEY"),
    BatchProvider.GROQ: ("GROQ_API_KEY",),
    BatchProvider.MISTRAL: ("MISTRAL_API_KEY",),
    BatchProvider.OPENAI: ("OPENAI_API_KEY",),
    BatchProvider.TOGETHER: ("TOGETHER_API_KEY",),
    BatchProvider.XAI: ("XAI_API_KEY", "GROK_API_KEY"),
}
BASE_URL_ENV = {
    provider: f"{names[0].removesuffix('_API_KEY')}_BASE_URL"
    for provider, names in API_KEY_NAMES.items()
}


def api_key_variable(provider: BatchProvider) -> str:
    """Keep the selected variable name on the route without storing the credential."""
    names = API_KEY_NAMES[provider]
    return next((name for name in names if os.getenv(name)), names[0])
