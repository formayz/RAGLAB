"""Control estimado del presupuesto de contexto del agente PPA."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

import tiktoken


BUDGET_FIELDS = (
    "max_prompt_tokens",
    "max_evidence_tokens",
    "max_question_history_tokens",
    "reserved_output_tokens",
    "safety_margin_tokens",
)


class ContextBudgetError(ValueError):
    """Configuracion invalida o presupuesto insuficiente."""


@dataclass(frozen=True)
class ContextBudgetResult:
    selected_chunks: list[dict[str, Any]]
    retrieved_count: int
    selected_count: int
    excluded_count: int
    prompt_tokens: int
    question_history_tokens: int
    evidence_tokens: int
    estimated_input_tokens: int
    reserved_output_tokens: int
    safety_margin_tokens: int
    estimated_total_tokens: int
    max_total_tokens: int
    warnings: list[str]
    count_is_estimated: bool = True


def validate_budget_config(
    config: dict[str, Any],
) -> None:
    if not isinstance(config, dict):
        raise ContextBudgetError(
            "La configuracion debe ser un diccionario."
        )

    for key in (
        "enabled",
        "count_is_estimated",
        "preserve_complete_chunks",
        "preserve_table_groups",
    ):
        if type(config.get(key)) is not bool:
            raise ContextBudgetError(
                f"Configuracion booleana invalida: {key}."
            )

    for key in (
        "count_is_estimated",
        "preserve_complete_chunks",
        "preserve_table_groups",
    ):
        if not config[key]:
            raise ContextBudgetError(
                f"La configuracion requiere activar {key}."
            )

    tokenizer = config.get("tokenizer")

    if not isinstance(tokenizer, str) or not tokenizer.strip():
        raise ContextBudgetError(
            "Tokenizador no especificado."
        )

    for key in (*BUDGET_FIELDS, "max_total_tokens"):
        value = config.get(key)

        if type(value) is not int or value <= 0:
            raise ContextBudgetError(
                f"Presupuesto invalido: {key}."
            )

    total = sum(config[key] for key in BUDGET_FIELDS)

    if total != config["max_total_tokens"]:
        raise ContextBudgetError(
            "La suma de presupuestos no coincide con el total."
        )


@lru_cache(maxsize=4)
def get_tokenizer(name: str):
    return tiktoken.get_encoding(name)


def count_tokens(
    text: str,
    tokenizer: str = "cl100k_base",
) -> int:
    if not isinstance(text, str):
        raise ContextBudgetError(
            "El contenido debe ser textual."
        )

    encoder = get_tokenizer(tokenizer)

    return len(
        encoder.encode(
            text,
            disallowed_special=(),
        )
    )


def group_chunk_indices(
    chunks: list[dict[str, Any]],
) -> list[list[int]]:
    groups = {}

    for index, chunk in enumerate(chunks):
        metadata = chunk.get("metadata") or {}

        if metadata.get("element_type") == "table":
            source = metadata.get("source")
            element_id = metadata.get("element_id")

            if not source or not element_id:
                raise ContextBudgetError(
                    "Tabla sin identificacion documental suficiente."
                )

            key = (
                "table",
                str(source),
                str(element_id),
            )
        else:
            key = ("chunk", index)

        groups.setdefault(key, []).append(index)

    return list(groups.values())


def apply_context_budget(
    chunks: list[dict[str, Any]],
    prompt: str,
    question_history: str,
    config: dict[str, Any],
    render_context: Callable[
        [list[dict[str, Any]]], str
    ],
) -> ContextBudgetResult:
    validate_budget_config(config)

    tokenizer = config["tokenizer"]

    prompt_tokens = count_tokens(
        prompt,
        tokenizer,
    )

    question_history_tokens = count_tokens(
        question_history,
        tokenizer,
    )

    warnings = []

    if config["enabled"]:
        if prompt_tokens > config["max_prompt_tokens"]:
            raise ContextBudgetError(
                "El prompt supera su presupuesto."
            )

        if (
            question_history_tokens
            > config["max_question_history_tokens"]
        ):
            raise ContextBudgetError(
                "La pregunta y el historial superan su presupuesto."
            )

        selected_indices = set()

        for group in group_chunk_indices(chunks):
            candidate_indices = (
                selected_indices | set(group)
            )

            candidate = [
                chunks[index]
                for index in sorted(candidate_indices)
            ]

            candidate_tokens = count_tokens(
                render_context(candidate),
                tokenizer,
            )

            if (
                candidate_tokens
                <= config["max_evidence_tokens"]
            ):
                selected_indices = candidate_indices

        selected_chunks = [
            chunks[index]
            for index in sorted(selected_indices)
        ]

        if chunks and not selected_chunks:
            raise ContextBudgetError(
                "Ningun grupo documental cabe en el presupuesto."
            )

    else:
        selected_chunks = list(chunks)

        warnings.append(
            "El control del presupuesto esta desactivado."
        )

    evidence_tokens = count_tokens(
        render_context(selected_chunks),
        tokenizer,
    )

    excluded_count = (
        len(chunks) - len(selected_chunks)
    )

    if excluded_count:
        warnings.append(
            f"Se excluyeron {excluded_count} fragmentos "
            "por restricciones del presupuesto de contexto."
        )

    estimated_input_tokens = (
        prompt_tokens
        + question_history_tokens
        + evidence_tokens
    )

    estimated_total_tokens = (
        estimated_input_tokens
        + config["reserved_output_tokens"]
        + config["safety_margin_tokens"]
    )

    if (
        config["enabled"]
        and estimated_total_tokens
        > config["max_total_tokens"]
    ):
        raise ContextBudgetError(
            "El contexto supera el presupuesto total."
        )

    return ContextBudgetResult(
        selected_chunks=selected_chunks,
        retrieved_count=len(chunks),
        selected_count=len(selected_chunks),
        excluded_count=excluded_count,
        prompt_tokens=prompt_tokens,
        question_history_tokens=question_history_tokens,
        evidence_tokens=evidence_tokens,
        estimated_input_tokens=estimated_input_tokens,
        reserved_output_tokens=config[
            "reserved_output_tokens"
        ],
        safety_margin_tokens=config[
            "safety_margin_tokens"
        ],
        estimated_total_tokens=estimated_total_tokens,
        max_total_tokens=config["max_total_tokens"],
        warnings=warnings,
    )
