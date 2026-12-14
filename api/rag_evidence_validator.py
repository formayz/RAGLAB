
"""Validación preliminar de evidencia numérica para RAG PPA.

Comprueba la presencia de valores numéricos en los fragmentos
citados. No certifica causalidad, interpretación estadística
ni equivalencia semántica.

No utiliza modelos externos ni modifica bases tensoriales.
"""

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from api.rag_validator import (
    normalize_citations,
    split_answer_and_sources,
)


CITATION_PATTERN = re.compile(r"\[(F\d+)\]")

NUMBER_PATTERN = re.compile(
    r"(?<![\w.,])[-−]?(?:\d+(?:[.,]\d+)?|[.,]\d+)"
    r"(?!\d)"
)


@dataclass
class NumericFinding:
    """Resultado de una comprobación numérica."""

    claim: str
    value: str
    cited_ids: list[str]
    matching_ids: list[str]
    status: str


@dataclass
class EvidenceValidationResult:
    """Resultado de la revisión preliminar de evidencia."""

    status: str
    findings: list[NumericFinding] = field(
        default_factory=list
    )
    warnings: list[str] = field(default_factory=list)
    semantic_verified: bool = False


def normalize_number(value: str) -> Decimal:
    """Unifica separadores decimales y signos."""

    normalized = (
        value.strip()
        .replace(",", ".")
        .replace("−", "-")
    )

    return Decimal(normalized)


def extract_numbers(text: str) -> list[str]:
    """Extrae números sin confundirlos con IDs de citas."""

    clean_text = CITATION_PATTERN.sub("", text)

    return NUMBER_PATTERN.findall(clean_text)


def split_claims(answer: str) -> list[str]:
    """Divide el contenido en unidades preliminares de revisión."""

    normalized = normalize_citations(answer)

    body, _ = split_answer_and_sources(normalized)

    parts = re.split(
        r"\n+|(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ])",
        body,
    )

    return [
        part.strip()
        for part in parts
        if part.strip()
    ]


def build_evidence_map(
    chunks: list[dict[str, Any]],
) -> dict[str, str]:
    """Relaciona los fragmentos con los IDs F1, F2, etc."""

    return {
        f"F{index}": str(chunk.get("text", ""))
        for index, chunk in enumerate(chunks, start=1)
    }


def validate_numeric_evidence(
    answer: str,
    chunks: list[dict[str, Any]],
) -> EvidenceValidationResult:
    """Comprueba números frente a los fragmentos citados."""

    evidence = build_evidence_map(chunks)

    findings = []
    warnings = []

    for claim in split_claims(answer):

        cited_ids = list(
            dict.fromkeys(CITATION_PATTERN.findall(claim))
        )

        values = extract_numbers(claim)

        if not values:
            continue

        if not cited_ids:
            warnings.append(
                "Se encontró contenido numérico sin cita: "
                + claim
            )

        for value in values:

            target = normalize_number(value)

            matching_ids = []

            for source_id in cited_ids:

                source_text = evidence.get(source_id, "")

                source_values = {
                    normalize_number(number)
                    for number in extract_numbers(source_text)
                }

                if target in source_values:
                    matching_ids.append(source_id)

            if not cited_ids:
                status = "uncited_numeric_value"

            elif matching_ids:
                status = "numeric_match"

            else:
                status = "numeric_not_found"

            findings.append(
                NumericFinding(
                    claim=claim,
                    value=value,
                    cited_ids=cited_ids,
                    matching_ids=matching_ids,
                    status=status,
                )
            )

    if not findings:
        overall_status = "no_numeric_claims"

    elif any(
        finding.status != "numeric_match"
        for finding in findings
    ):
        overall_status = "requires_review"

    else:
        overall_status = "numeric_matches_found"

    warnings.append(
        "La coincidencia numérica no demuestra que "
        "la afirmación esté científicamente sustentada."
    )

    warnings.append(
        "Las conversiones, porcentajes derivados, "
        "unidades, intervalos de confianza y medidas "
        "estadísticas requieren controles adicionales."
    )

    return EvidenceValidationResult(
        status=overall_status,
        findings=findings,
        warnings=warnings,
        semantic_verified=False,
    )
