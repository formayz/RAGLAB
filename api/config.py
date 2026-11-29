"""Configuración de OpenRouter cargada solo cuando se necesita el proveedor."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ModelSettings:
    api_key: str
    api_base: str
    model: str


def load_model_settings() -> ModelSettings:
    """Lee las variables existentes sin requerirlas durante importación o health."""
    load_dotenv(PROJECT_ROOT / "secrets" / ".env")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Falta configurar OPENAI_API_KEY.")
    return ModelSettings(
        api_key=api_key,
        api_base="https://openrouter.ai/api/v1",
        model="openrouter/free",
    )