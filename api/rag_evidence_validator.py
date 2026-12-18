"""Validacion numerica y estadistica de evidencia para RAG PPA.

Aplica controles deterministicos sobre los fragmentos citados.
No certifica causalidad ni equivalencia semantica.
No utiliza modelos externos ni modifica bases vectoriales.
"""

import re

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from api.rag_validator import (
    normalize_citations,
    split_answer_and_sources,
)

from api.rag_statistical_validator import (
    NUMBER_TOKEN,
    StatisticalExpression,
    ConfidenceInterval,
    normalize_statistical_text,
    normalize_statistical_number,
    normalize_measure_text,
    CI_PATTERNS,
    extract_p_values,
    compare_p_value,
    extract_statistical_measures,
    compare_statistical_measure,
    extract_confidence_intervals,
    compare_confidence_interval,
    extract_quantities,
    compare_quantity,
    extract_effect_directions,
    compare_effect_direction,
)

from api.rag_statistical_tables import (
    extract_statistical_table_rows,
)


CITATION_PATTERN = re.compile(r"\[(F\d+)\]")

NUMBER_PATTERN = re.compile(
    r"(?<![\w.,])"
    + NUMBER_TOKEN
    + r"(?![\w]|[.,]\d)"
)


@dataclass
class NumericFinding:
    """Resultado de una comprobacion numerica."""

    claim: str
    value: str
    cited_ids: list[str]
    matching_ids: list[str]
    status: str


@dataclass
class EvidenceValidationResult:
    """Resultado de la revision de evidencia."""

    status: str
    findings: list[NumericFinding] = field(
        default_factory=list
    )
    warnings: list[str] = field(default_factory=list)
    semantic_verified: bool = False


def normalize_number(value: str) -> Decimal:
    return normalize_statistical_number(value)


def extract_numbers(text: str) -> list[str]:

    clean_text = CITATION_PATTERN.sub(
        "",
        normalize_citations(text),
    )

    clean_text = normalize_statistical_text(
        clean_text
    )

    return NUMBER_PATTERN.findall(clean_text)


def split_claims(answer: str) -> list[str]:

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

    return {
        f"F{index}": str(chunk.get("text", ""))
        for index, chunk in enumerate(
            chunks,
            start=1,
        )
    }


def extract_independent_quantities(
    text: str,
) -> list[StatisticalExpression]:
    """Excluye los intervalos del control de unidades."""

    normalized = normalize_measure_text(text)

    for pattern in CI_PATTERNS:

        normalized = pattern.sub(
            lambda match: " " * len(match.group(0)),
            normalized,
        )

    return extract_quantities(normalized)


def build_statistical_profile(
    text: str,
) -> dict[str, Any]:

    # Separar las filas Markdown de la evidencia narrativa.
    # Evita interpretar encabezados como resultados.

    narrative = "\n".join(
        line
        for line in text.splitlines()
        if not line.strip().startswith("|")
    )

    return {
        "p_values": extract_p_values(narrative),
        "measures": extract_statistical_measures(
            narrative
        ),
        "intervals": extract_confidence_intervals(
            narrative
        ),
        "quantities": extract_independent_quantities(narrative),
        "directions": extract_effect_directions(
            narrative
        ),
        "rows": extract_statistical_table_rows(text),
    }


def build_claim_checks(
    claim: str,
) -> list[tuple]:

    checks = []

    specifications = (
        (
            "p_values",
            extract_p_values,
            compare_p_value,
        ),
        (
            "measures",
            extract_statistical_measures,
            compare_statistical_measure,
        ),
        (
            "intervals",
            extract_confidence_intervals,
            compare_confidence_interval,
        ),
        (
            "quantities",
            extract_independent_quantities,
            compare_quantity,
        ),
        (
            "directions",
            extract_effect_directions,
            compare_effect_direction,
        ),
    )

    for kind, extractor, comparator in specifications:

        for expression in extractor(claim):

            checks.append(
                (kind, expression, comparator)
            )

    return checks


def row_profile(row) -> dict[str, list]:

    return {
        "p_values": [
            StatisticalExpression(
                kind="p_value",
                value=row.p_value,
                operator=row.p_operator,
                raw=row.raw,
            )
        ],
        "measures": [
            StatisticalExpression(
                kind=row.measure,
                value=row.estimate,
                operator="=",
                raw=row.raw,
            )
        ],
        "intervals": [
            ConfidenceInterval(
                level=row.confidence_level,
                lower=row.lower,
                upper=row.upper,
                raw=row.raw,
            )
        ],
        "quantities": [],
        "directions": [],
    }


def expression_values(expression) -> set[Decimal]:

    if isinstance(expression, ConfidenceInterval):

        return {
            expression.level,
            expression.lower,
            expression.upper,
        }

    return {expression.value}


def compare_check_with_source(
    check: tuple,
    profile: dict[str, Any],
    table_checks: list[tuple],
) -> str:

    kind, expression, comparator = check

    narrative_status = comparator(
        expression,
        profile[kind],
    )

    if kind not in {
        "p_values",
        "measures",
        "intervals",
    }:
        return narrative_status

    rows = profile["rows"]

    if not rows:
        return narrative_status

    # No combinar resultados de filas diferentes.
    # Cada fila se evalua como una unidad independiente.

    row_statuses = []

    for row in rows:

        candidate = row_profile(row)

        statuses = [
            table_comparator(
                table_expression,
                candidate[table_kind],
            )
            for (
                table_kind,
                table_expression,
                table_comparator,
            ) in table_checks
        ]

        if statuses and all(
            status == "numeric_match"
            for status in statuses
        ):
            row_statuses.append("numeric_match")

    if len(row_statuses) == 1:

        if narrative_status not in {
            "numeric_match",
            "numeric_not_found",
            "statistical_context_unverified",
        }:
            return "statistical_context_unverified"

        return "numeric_match"

    if len(row_statuses) > 1:
        return "statistical_context_unverified"

    # Si existen varias comprobaciones relacionadas,
    # no aceptar coincidencias aisladas de la tabla.

    if len(table_checks) > 1:
        return "statistical_context_unverified"

    candidates = []

    for row in rows:
        candidates.extend(
            row_profile(row)[kind]
        )

    table_status = comparator(
        expression,
        candidates,
    )

    if table_status == "numeric_match":
        return "statistical_context_unverified"

    if narrative_status == "numeric_match":
        return "statistical_context_unverified"

    if table_status != "statistical_context_unverified":
        return table_status

    return narrative_status


def combine_source_statuses(
    statuses: dict[str, str],
) -> tuple[str, list[str]]:

    matching_ids = [
        source_id
        for source_id, status in statuses.items()
        if status == "numeric_match"
    ]

    mismatches = {
        status
        for status in statuses.values()
        if status.endswith("_mismatch")
    }

    if matching_ids and mismatches:
        return "statistical_context_unverified", []

    if matching_ids:
        return "numeric_match", matching_ids

    if len(mismatches) == 1:
        return next(iter(mismatches)), []

    if len(mismatches) > 1:
        return "statistical_context_unverified", []

    if "statistical_context_unverified" in statuses.values():
        return "statistical_context_unverified", []

    return "numeric_not_found", []


def validate_numeric_evidence(
    answer: str,
    chunks: list[dict[str, Any]],
) -> EvidenceValidationResult:

    evidence = build_evidence_map(chunks)

    numeric_evidence = {
        source_id: {
            normalize_number(number)
            for number in extract_numbers(text)
        }
        for source_id, text in evidence.items()
    }

    profiles = {}

    findings = []
    warnings = []

    for claim in split_claims(answer):

        cited_ids = list(
            dict.fromkeys(
                CITATION_PATTERN.findall(claim)
            )
        )

        values = extract_numbers(claim)

        if not values:
            continue

        if not cited_ids:
            warnings.append(
                "Se encontro contenido numerico sin cita: "
                + claim
            )

        checks = build_claim_checks(claim)

        table_checks = [
            check
            for check in checks
            if check[0] in {
                "p_values",
                "measures",
                "intervals",
            }
        ]

        contextual_results = []

        for check in checks:

            kind, expression, comparator = check

            source_statuses = {}

            for source_id in cited_ids:

                if source_id not in profiles:

                    profiles[source_id] = (
                        build_statistical_profile(
                            evidence.get(source_id, "")
                        )
                    )

                source_statuses[source_id] = (
                    compare_check_with_source(
                        check,
                        profiles[source_id],
                        table_checks,
                    )
                )

            status, matching_ids = (
                combine_source_statuses(
                    source_statuses
                )
            )

            contextual_results.append(
                (
                    expression_values(expression),
                    status,
                    matching_ids,
                )
            )

        for value in values:

            target = normalize_number(value)

            matching_ids = [
                source_id
                for source_id in cited_ids
                if target in numeric_evidence.get(
                    source_id,
                    set(),
                )
            ]

            if not cited_ids:

                status = "uncited_numeric_value"

            elif matching_ids:

                status = "numeric_match"

            else:

                status = "numeric_not_found"

            related = [
                (check_status, check_ids)
                for (
                    check_values,
                    check_status,
                    check_ids,
                ) in contextual_results
                if target in check_values
            ]

            if cited_ids and related:

                failures = {
                    check_status
                    for check_status, _ in related
                    if check_status != "numeric_match"
                }

                mismatches = {
                    item
                    for item in failures
                    if item.endswith("_mismatch")
                }

                if len(mismatches) == 1:

                    status = next(iter(mismatches))
                    matching_ids = []

                elif len(mismatches) > 1:

                    status = "statistical_context_unverified"
                    matching_ids = []

                elif failures:

                    if not matching_ids:
                        status = "numeric_not_found"
                    else:
                        status = "statistical_context_unverified"

                    matching_ids = []

                else:

                    common_ids = set(cited_ids)

                    for _, check_ids in related:

                        common_ids.intersection_update(
                            check_ids
                        )

                    matching_ids = [
                        source_id
                        for source_id in cited_ids
                        if source_id in common_ids
                    ]

                    status = (
                        "numeric_match"
                        if matching_ids
                        else "statistical_context_unverified"
                    )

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
        "La coincidencia numerica y estadistica no "
        "demuestra equivalencia semantica ni causalidad."
    )

    warnings.append(
        "Las conversiones, porcentajes derivados, "
        "covariables ambiguas y tablas incompletas "
        "requieren revision especializada."
    )

    return EvidenceValidationResult(
        status=overall_status,
        findings=findings,
        warnings=warnings,
        semantic_verified=False,
    )
