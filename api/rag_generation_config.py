"""Configuracion generativa independiente del agente PPA."""

import math
import re

from typing import Any

from langchain_openai import ChatOpenAI

from api.config import ModelSettings


class GenerationConfigError(ValueError):
    """Configuracion generativa PPA invalida."""


def validate_generation_config(
    config: dict[str, Any],
) -> None:
    """Valida los parametros y restricciones del agente PPA."""

    if not isinstance(config, dict):
        raise GenerationConfigError(
            "La configuracion generation debe ser un diccionario."
        )

    required_fields = {
        "provider",
        "model_name",
        "free_only",
        "temperature",
        "timeout_seconds",
        "max_retries",
        "reasoning",
        "routing",
    }

    if set(config) != required_fields:
        raise GenerationConfigError(
            "Campos de configuracion generativa invalidos."
        )

    if config["provider"] != "openrouter":
        raise GenerationConfigError(
            "El proveedor configurado debe ser OpenRouter."
        )

    if config["free_only"] is not True:
        raise GenerationConfigError(
            "El agente PPA exige modalidad gratuita."
        )

    model_name = config["model_name"]

    if (
        not isinstance(model_name, str)
        or not re.fullmatch(
            r"[A-Za-z0-9_.~-]+/[A-Za-z0-9_.~-]+:free",
            model_name,
        )
    ):
        raise GenerationConfigError(
            "Se requiere un modelo explicito con sufijo :free."
        )

    temperature = config["temperature"]

    if (
        type(temperature) not in (int, float)
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 1
    ):
        raise GenerationConfigError(
            "Temperatura fuera del rango permitido."
        )

    timeout = config["timeout_seconds"]

    if (
        type(timeout) not in (int, float)
        or not math.isfinite(timeout)
        or not 0 < timeout <= 300
    ):
        raise GenerationConfigError(
            "Tiempo de espera invalido."
        )

    if (
        type(config["max_retries"]) is not int
        or config["max_retries"] != 0
    ):
        raise GenerationConfigError(
            "No se permiten reintentos automaticos."
        )

    reasoning = config["reasoning"]

    if (
        not isinstance(reasoning, dict)
        or set(reasoning) != {"enabled"}
        or reasoning["enabled"] is not False
    ):
        raise GenerationConfigError(
            "El razonamiento debe estar deshabilitado."
        )

    routing = config["routing"]

    if (
        not isinstance(routing, dict)
        or set(routing) != {
            "require_parameters",
            "allow_fallbacks",
        }
        or routing["require_parameters"] is not True
        or routing["allow_fallbacks"] is not False
    ):
        raise GenerationConfigError(
            "Restricciones de enrutamiento invalidas."
        )


def create_ppa_model(
    settings: ModelSettings,
    config: dict[str, Any],
) -> ChatOpenAI:
    """Construye el modelo especializado sin alterar RAGLAB."""

    validate_generation_config(config)

    if settings.api_base.rstrip("/") != (
        "https://openrouter.ai/api/v1"
    ):
        raise GenerationConfigError(
            "La URL de la API no corresponde a OpenRouter."
        )

    if settings.model != config["model_name"]:
        raise GenerationConfigError(
            "El modelo solicitado no coincide con la configuracion."
        )

    return ChatOpenAI(
        base_url=settings.api_base,
        api_key=settings.api_key,
        model=config["model_name"],
        temperature=config["temperature"],
        timeout=config["timeout_seconds"],
        max_retries=config["max_retries"],
        extra_body={
            "reasoning": dict(config["reasoning"]),
            "provider": dict(config["routing"]),
        },
    )
