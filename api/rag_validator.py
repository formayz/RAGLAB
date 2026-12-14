
"""Validación estructural de respuestas RAG para el agente PPA.

Este módulo no modifica las bases tensoriales ni realiza
consultas a modelos externos.
"""

import re
from dataclasses import dataclass, field
from typing import Any


ABSTENTION_MESSAGE = (
    "No existe evidencia suficiente en los fragmentos recuperados."
)

CITATION_PATTERN = re.compile(r"\[(F\d+)\]")

ALTERNATIVE_CITATION_PATTERN = re.compile(r"【(F\d+)】")


@dataclass
class ValidationResult:
    """Resultado de la validación estructural."""

    answer: str
    status: str
    abstained: bool = False
    sources_cited: list[dict[str, Any]] = field(
        default_factory=list
    )
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    semantic_verified: bool = False


def normalize_citations(answer: str) -> str:
    """Normaliza formatos alternativos de citación."""

    return ALTERNATIVE_CITATION_PATTERN.sub(
        r"[\1]", answer
    )


def split_answer_and_sources(
    answer: str,
) -> tuple[str, str | None]:
    """Separa la respuesta del listado final de fuentes."""

    parts = re.split(
        r"Fuentes\s+usadas\s*:",
        answer,
        maxsplit=1,
        flags=re.IGNORECASE,
    )

    body = parts[0].strip()

    if len(parts) == 2:
        return body, parts[1].strip()

    return body, None


def validate_structure(
    answer: str,
    sources: list[dict[str, Any]],
) -> ValidationResult:
    """Comprueba citas, fuentes y abstención estructural."""

    errors = []
    warnings = []

    if not isinstance(answer, str) or not answer.strip():
        return ValidationResult(
            answer="",
            status="invalid",
            errors=["La respuesta está vacía o no es textual."],
        )

    normalized = normalize_citations(answer.strip())

    if normalized != answer.strip():
        warnings.append(
            "Se normalizaron formatos alternativos de citas."
        )

    body, declared_sources = split_answer_and_sources(
        normalized
    )

    known_ids = {source["id"] for source in sources}

    body_ids = set(CITATION_PATTERN.findall(body))

    declared_ids = set(
        CITATION_PATTERN.findall(declared_sources or "")
    )

    invalid_ids = (
        body_ids | declared_ids
    ) - known_ids

    if invalid_ids:
        errors.append(
            "Referencias inexistentes: "
            + ", ".join(sorted(invalid_ids))
        )

    full_abstention = (
        body.rstrip(".").casefold()
        == ABSTENTION_MESSAGE.rstrip(".").casefold()
    )

    if full_abstention:
        if declared_ids:
            errors.append(
                "La abstención total no debe atribuirse "
                "a fuentes utilizadas."
            )

        return ValidationResult(
            answer=ABSTENTION_MESSAGE,
            status="invalid" if errors else "abstained",
            abstained=True,
            errors=errors,
            warnings=warnings,
        )

    if not body_ids:
        errors.append(
            "La respuesta no contiene citas en su contenido."
        )

    if declared_sources is None:
        warnings.append(
            "No se encontró el listado final de fuentes."
        )

    elif body_ids != declared_ids:
        errors.append(
            "Las citas del contenido no coinciden "
            "con el listado final de fuentes."
        )

    if ABSTENTION_MESSAGE.casefold() in body.casefold():
        warnings.append(
            "La respuesta contiene una declaración de "
            "evidencia insuficiente. Requiere revisión "
            "para determinar si corresponde a una "
            "abstención parcial."
        )

    cited_sources = [
        source
        for source in sources
        if source["id"] in body_ids
    ]

    if errors:
        return ValidationResult(
            answer=normalized,
            status="invalid",
            sources_cited=[],
            errors=errors,
            warnings=warnings,
        )

    warnings.append(
        "La estructura de las citas fue comprobada, "
        "pero su correspondencia semántica y científica "
        "todavía no ha sido verificada."
    )

    return ValidationResult(
        answer=normalized,
        status="structurally_valid",
        sources_cited=cited_sources,
        warnings=warnings,
        semantic_verified=False,
    )
