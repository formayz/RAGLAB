
"""Reparación formal y conservadora de citas RAG para PPA.

Este módulo:
- No consulta modelos externos.
- No modifica bases tensoriales.
- No inventa referencias.
- No modifica afirmaciones científicas.
- No certifica la correspondencia semántica.
- Revalida toda respuesta reparada.
"""

import re

from dataclasses import dataclass, field
from typing import Any

from api.rag_validator import (
    ABSTENTION_MESSAGE,
    CITATION_PATTERN,
    VALID_FOOTER_PATTERN,
    find_source_footers,
    normalize_citations,
    normalize_source_footer,
    split_answer_and_sources,
    validate_structure,
)


GROUPED_CITATION_PATTERN = re.compile(
    r"\[(F\d+(?:\s*[,;]\s*F\d+)+)\]"
)

GROUPED_ALTERNATIVE_PATTERN = re.compile(
    r"【(F\d+(?:\s*[,;]\s*F\d+)+)】"
)

REFERENCE_ID_PATTERN = re.compile(r"\bF\d+\b")

AMBIGUOUS_REFERENCE_PATTERN = re.compile(
    r"\[[^\]\n]*\bF\d+[^\]\n]*\]"
    r"|【[^】\n]*\bF\d+[^】\n]*】"
    r"|\([^)\n]*\bF\d+[^)\n]*\)"
)



@dataclass
class CitationRepairResult:
    """Resultado auditable de la reparación formal."""

    original_answer: str

    answer: str

    status: str

    repaired: bool = False

    actions: list[str] = field(default_factory=list)

    errors: list[str] = field(default_factory=list)

    warnings: list[str] = field(default_factory=list)

    body_ids: list[str] = field(default_factory=list)

    declared_ids: list[str] = field(default_factory=list)

    final_ids: list[str] = field(default_factory=list)

    semantic_verified: bool = False


def unique_ids(ids: list[str]) -> list[str]:
    """Elimina duplicados conservando el orden."""

    return list(dict.fromkeys(ids))


def normalize_grouped_citations(text: str) -> str:
    """Normaliza grupos explícitos sin interpretar rangos."""

    def replace_group(match: re.Match) -> str:

        ids = REFERENCE_ID_PATTERN.findall(
            match.group(1)
        )

        return ", ".join(
            f"[{source_id}]"
            for source_id in ids
        )

    text = GROUPED_CITATION_PATTERN.sub(
        replace_group,
        text,
    )

    text = GROUPED_ALTERNATIVE_PATTERN.sub(
        replace_group,
        text,
    )

    return text


def has_ambiguous_references(text: str) -> bool:
    """Detecta referencias que no pueden normalizarse."""

    remaining = CITATION_PATTERN.sub("", text)

    return bool(
        AMBIGUOUS_REFERENCE_PATTERN.search(remaining)
        or REFERENCE_ID_PATTERN.search(remaining)
    )


def repair_citations(
    answer: str,
    sources: list[dict[str, Any]],
) -> CitationRepairResult:
    """Repara exclusivamente inconsistencias formales."""

    if not isinstance(answer, str) or not answer.strip():

        return CitationRepairResult(
            original_answer=(
                answer if isinstance(answer, str) else ""
            ),
            answer="",
            status="blocked",
            errors=[
                "La respuesta está vacía o no es textual."
            ],
        )

    original = answer

    result = CitationRepairResult(
        original_answer=original,
        answer=original,
        status="not_required",
    )

    known_ids = {
        source["id"]
        for source in sources
    }

    # No interpretar respuestas con varios listados finales.

    if len(find_source_footers(original)) > 1:

        result.status = "blocked"

        result.errors.append(
            "Se detectaron múltiples listados de fuentes."
        )

        return result

    # Normalización de citas individuales.

    normalized = normalize_citations(
        original.strip()
    )

    if normalized != original.strip():

        result.actions.append(
            "Normalización de citas individuales."
        )

    # Normalización de grupos explícitos.

    grouped = normalize_grouped_citations(
        normalized
    )

    if grouped != normalized:

        result.actions.append(
            "Normalización de citas agrupadas explícitas."
        )

    canonical = normalize_source_footer(grouped)

    if canonical != grouped:

        result.actions.append(
            "Normalizacion del encabezado del listado de fuentes."
        )

    grouped = canonical

    body, declared_sources = (
        split_answer_and_sources(grouped)
    )

    result.body_ids = unique_ids(
        CITATION_PATTERN.findall(body)
    )

    result.declared_ids = unique_ids(
        CITATION_PATTERN.findall(
            declared_sources or ""
        )
    )

    # Detectar referencias desconocidas antes de reparar.

    all_reference_ids = set(
        REFERENCE_ID_PATTERN.findall(grouped)
    )

    invalid_ids = all_reference_ids - known_ids

    if invalid_ids:

        result.status = "blocked"

        result.errors.append(
            "Referencias inexistentes: "
            + ", ".join(sorted(invalid_ids))
        )

        return result

    # No interpretar rangos ni formatos ambiguos.

    if has_ambiguous_references(grouped):

        result.status = "blocked"

        result.errors.append(
            "Se detectaron referencias ambiguas "
            "o formatos de citación no admitidos."
        )

        return result

    # Gestionar abstención total.

    full_abstention = (
        body.rstrip(".").casefold()
        == ABSTENTION_MESSAGE.rstrip(".").casefold()
    )

    if full_abstention:

        if (
            result.declared_ids
            or declared_sources not in (None, "", "[]")
        ):

            result.status = "blocked"

            result.errors.append(
                "La abstención total contiene "
                "un listado de fuentes inconsistente."
            )

            return result

        validation = validate_structure(
            grouped,
            sources,
        )

        if validation.status != "abstained":

            result.status = "blocked"

            result.errors.extend(
                validation.errors
            )

            result.warnings.extend(
                validation.warnings
            )

            return result

        result.answer = grouped

        result.repaired = bool(result.actions)

        result.status = (
            "repaired"
            if result.repaired
            else "not_required"
        )

        result.warnings.extend(
            validation.warnings
        )

        if result.repaired:

            result.warnings.append(
                "Se normalizo exclusivamente el formato "
                "de la abstencion. No se certifico "
                "su correspondencia semantica."
            )

        return result

    # Nunca inventar citas para respuestas sin referencias.

    if not result.body_ids:

        result.status = "blocked"

        result.errors.append(
            "La respuesta no contiene citas "
            "válidas en su contenido."
        )

        return result

    # No reconstruir listados que contengan texto adicional.

    if declared_sources not in (None, "", "[]"):

        if not VALID_FOOTER_PATTERN.fullmatch(
            declared_sources
        ):

            result.status = "blocked"

            result.errors.append(
                "El listado final contiene texto "
                "o formatos no admitidos."
            )

            return result

    # La ausencia del listado final se mantiene
    # como condición de revisión humana.

    if declared_sources is None:

        candidate = grouped

        result.warnings.append(
            "No se encontró el listado final de fuentes. "
            "Se conserva la condición de revisión."
        )

    # Reconstruir exclusivamente el listado final.

    elif set(result.body_ids) != set(
        result.declared_ids
    ):

        footer = ", ".join(
            f"[{source_id}]"
            for source_id in result.body_ids
        )

        candidate = (
            body
            + "\n\nFuentes usadas: "
            + footer
        )

        result.actions.append(
            "Reconstrucción del listado final "
            "a partir de las citas explícitas del cuerpo."
        )

    else:

        candidate = grouped

    # Revalidación obligatoria.

    validation = validate_structure(
        candidate,
        sources,
    )

    if validation.status != "structurally_valid":

        result.status = "blocked"

        result.errors.extend(
            validation.errors
        )

        result.warnings.extend(
            validation.warnings
        )

        return result

    # Comprobar que no se modificó el contenido científico.

    final_body, _ = split_answer_and_sources(
        validation.answer
    )

    if final_body != body:

        result.status = "blocked"

        result.errors.append(
            "La reparación alteró inesperadamente "
            "el cuerpo de la respuesta."
        )

        return result

    result.answer = validation.answer

    result.final_ids = unique_ids(
        CITATION_PATTERN.findall(final_body)
    )

    result.repaired = bool(result.actions)

    result.status = (
        "repaired"
        if result.repaired
        else "not_required"
    )

    result.warnings.extend(
        validation.warnings
    )

    if result.repaired:

        result.warnings.append(
            "Se realizó una reparación exclusivamente "
            "formal de citación. No se certificó "
            "la validez científica de las afirmaciones."
        )

    result.warnings = list(
        dict.fromkeys(result.warnings)
    )

    return result
