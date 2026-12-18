"""Interpretacion conservadora de tablas estadisticas Markdown.

Conserva la asociacion entre covariables y resultados.
No infiere causalidad ni corrige automaticamente tablas.
"""

import re

from dataclasses import dataclass
from decimal import Decimal

from api.rag_statistical_validator import (
    NUMBER_TOKEN,
    normalize_measure_text,
    normalize_statistical_number,
    normalize_operator,
)


@dataclass(frozen=True)
class StatisticalTableRow:
    covariate: str
    measure: str
    estimate: Decimal
    confidence_level: Decimal
    lower: Decimal
    upper: Decimal
    p_operator: str
    p_value: Decimal
    raw: str


HEADER_PATTERN = re.compile(
    r"^(aOR|aRR|OR|RR|IRR|HR|PR)"
    r"\s*\(\s*"
    r"(\d+(?:[.,]\d+)?)\s*%"
    r"\s*(?:IC|CI)\s*\)$",
    flags=re.IGNORECASE,
)

MEASURE_NAMES = {
    "aor": "aOR",
    "arr": "aRR",
    "or": "OR",
    "rr": "RR",
    "irr": "IRR",
    "hr": "HR",
    "pr": "PR",
}

ESTIMATE_PATTERN = re.compile(
    r"^\s*(" + NUMBER_TOKEN + r")"
    r"\s*[\[(]\s*"
    r"(" + NUMBER_TOKEN + r")"
    r"\s*(?:[-–—;]|\bto\b|\ba\b|,\s+)\s*"
    r"(" + NUMBER_TOKEN + r")"
    r"\s*[\])]\s*$",
    flags=re.IGNORECASE,
)

P_CELL_PATTERN = re.compile(
    r"^\s*(<=|>=|!=|<|>|=|≤|≥|≠)?"
    r"\s*(" + NUMBER_TOKEN + r")\s*$"
)

COVARIATE_HEADERS = {
    "covariate",
    "covariates",
    "covariable",
    "covariables",
    "variable",
    "variables",
    "factor",
    "factors",
    "factores",
}

P_HEADERS = {
    "p",
    "p-value",
    "p value",
    "p-valor",
    "p valor",
    "valor p",
}


def split_table_cells(line: str) -> list[str]:
    """Divide una fila Markdown en celdas."""

    line = line.strip()

    if not line.startswith("|"):
        return []

    if not line.endswith("|"):
        return []

    return [
        cell.strip()
        for cell in line[1:-1].split("|")
    ]


def is_table_separator(cells: list[str]) -> bool:
    """Identifica separadores de encabezados Markdown."""

    return bool(cells) and all(
        re.fullmatch(r":?-{3,}:?", cell)
        for cell in cells
    )


def extract_statistical_table_rows(
    text: str,
) -> list[StatisticalTableRow]:
    """Extrae filas completas de tablas reconocidas."""

    lines = text.splitlines()

    results = []

    active_header = None

    for index, line in enumerate(lines):

        cells = split_table_cells(line)

        if not cells:
            active_header = None
            continue

        if is_table_separator(cells):
            continue

        if len(cells) != 3:
            active_header = None
            continue

        normalized = [
            normalize_measure_text(cell)
            for cell in cells
        ]

        measure_header = HEADER_PATTERN.fullmatch(
            normalized[1]
        )

        if (
            normalized[0].casefold()
            in COVARIATE_HEADERS
            and measure_header
            and normalized[2].casefold() in P_HEADERS
        ):

            next_cells = (
                split_table_cells(lines[index + 1])
                if index + 1 < len(lines)
                else []
            )

            if (
                len(next_cells) != 3
                or not is_table_separator(next_cells)
            ):
                active_header = None
                continue

            if measure_header.group(1) == "ARR":
                active_header = None
                continue

            measure = MEASURE_NAMES[
                measure_header.group(1).casefold()
            ]

            level = normalize_statistical_number(
                measure_header.group(2)
            )

            if not Decimal("0") < level < Decimal("100"):
                active_header = None
                continue

            active_header = (measure, level)

            continue

        if active_header is None:
            continue

        if not cells[0]:
            continue

        estimate_match = ESTIMATE_PATTERN.fullmatch(
            normalized[1]
        )

        p_match = P_CELL_PATTERN.fullmatch(
            normalized[2]
        )

        if not estimate_match or not p_match:
            continue

        estimate, lower, upper = [
            normalize_statistical_number(value)
            for value in estimate_match.groups()
        ]

        p_value = normalize_statistical_number(
            p_match.group(2)
        )

        p_operator = normalize_operator(
            p_match.group(1) or "="
        )

        if not Decimal("0") <= p_value <= Decimal("1"):
            continue

        if not Decimal("0") <= lower <= estimate <= upper:
            continue

        measure, level = active_header

        results.append(
            StatisticalTableRow(
                covariate=cells[0],
                measure=measure,
                estimate=estimate,
                confidence_level=level,
                lower=lower,
                upper=upper,
                p_operator=p_operator,
                p_value=p_value,
                raw=line,
            )
        )

    return results
