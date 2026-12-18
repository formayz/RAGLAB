"""Validacion estructural de respuestas RAG para el agente PPA.

Este modulo no modifica las bases tensoriales ni realiza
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

CANONICAL_FOOTER = "Fuentes usadas:"

FOOTER_LABEL = (
    r"Fuentes[ \t]+"
    r"(?:usadas|utilizadas|consultadas|citadas|empleadas)"
)

FOOTER_PATTERN = re.compile(
    r"(?:^[ \t]*|(?<=[.!?])[ \t]+)"
    r"(?P<header>"
    r"(?:"
    r"\*\*" + FOOTER_LABEL + r"[ \t]*:\*\*"
    r"|\*\*" + FOOTER_LABEL + r"\*\*[ \t]*:"
    r"|" + FOOTER_LABEL + r"[ \t]*:"
    r")"
    r")",
    flags=re.IGNORECASE | re.MULTILINE,
)

VALID_FOOTER_PATTERN = re.compile(
    r"\s*\[F\d+\]"
    r"(?:\s*[,;]?\s*\[F\d+\])*\s*"
)


@dataclass
class ValidationResult:
    """Resultado de la validacion estructural."""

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
    """Normaliza formatos alternativos de citacion."""

    return ALTERNATIVE_CITATION_PATTERN.sub(
        r"[\1]", answer
    )


def find_source_footers(answer: str) -> list[re.Match]:
    """Identifica encabezados reconocidos de fuentes."""

    return list(FOOTER_PATTERN.finditer(answer))


def normalize_source_footer(answer: str) -> str:
    """Normaliza el encabezado sin modificar el cuerpo."""

    matches = find_source_footers(answer)

    if len(matches) != 1:
        return answer

    match = matches[0]

    start, end = match.span("header")

    return (
        answer[:start]
        + CANONICAL_FOOTER
        + answer[end:]
    )


def split_answer_and_sources(
    answer: str,
) -> tuple[str, str | None]:
    """Separa el cuerpo del listado final de fuentes."""

    matches = find_source_footers(answer)

    if not matches:
        return answer.strip(), None

    match = matches[0]

    body = answer[:match.start()].strip()

    declared_sources = answer[match.end():].strip()

    return body, declared_sources


def validate_structure(
    answer: str,
    sources: list[dict[str, Any]],
) -> ValidationResult:
    """Comprueba citas, fuentes y abstencion estructural."""

    errors = []
    warnings = []

    if not isinstance(answer, str) or not answer.strip():

        return ValidationResult(
            answer="",
            status="invalid",
            errors=[
                "La respuesta está vacía o no es textual."
            ],
        )

    normalized = normalize_citations(answer.strip())

    if normalized != answer.strip():

        warnings.append(
            "Se normalizaron formatos alternativos de citas."
        )

    # No interpretar respuestas con multiples listados.

    if len(find_source_footers(normalized)) > 1:

        return ValidationResult(
            answer=normalized,
            status="invalid",
            errors=[
                "Se detectaron múltiples listados de fuentes."
            ],
            warnings=warnings,
        )

    # Normalizar exclusivamente el encabezado.

    canonical = normalize_source_footer(normalized)

    if canonical != normalized:

        warnings.append(
            "Se normalizó el encabezado del listado de fuentes."
        )

    normalized = canonical

    body, declared_sources = split_answer_and_sources(
        normalized
    )

    known_ids = {
        source["id"]
        for source in sources
    }

    body_ids = set(
        CITATION_PATTERN.findall(body)
    )

    declared_ids = set(
        CITATION_PATTERN.findall(
            declared_sources or ""
        )
    )

    invalid_ids = (
        body_ids | declared_ids
    ) - known_ids

    if invalid_ids:

        errors.append(
            "Referencias inexistentes: "
            + ", ".join(sorted(invalid_ids))
        )

    # Abstencion total.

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

        elif declared_sources not in (None, "", "[]"):

            errors.append(
                "La abstención total contiene texto "
                "o formatos no admitidos en el listado."
            )

        return ValidationResult(
            answer=(
                normalized
                if errors
                else ABSTENTION_MESSAGE
            ),
            status=(
                "invalid"
                if errors
                else "abstained"
            ),
            abstained=True,
            errors=errors,
            warnings=warnings,
        )

    # Una respuesta sustantiva requiere citas en el cuerpo.

    if not body_ids:

        errors.append(
            "La respuesta no contiene citas en su contenido."
        )

    # Comprobar el listado final.

    if declared_sources is None:

        warnings.append(
            "No se encontró el listado final de fuentes."
        )

    else:

        if declared_sources not in ("", "[]"):

            if not VALID_FOOTER_PATTERN.fullmatch(
                declared_sources
            ):

                errors.append(
                    "El listado final contiene texto "
                    "o formatos no admitidos."
                )

        if body_ids != declared_ids:

            errors.append(
                "Las citas del contenido no coinciden "
                "con el listado final de fuentes."
            )

    # Conservar evidencia parcial.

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
