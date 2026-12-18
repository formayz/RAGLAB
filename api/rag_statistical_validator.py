"""Controles estadisticos deterministas para el agente RAG PPA.

No utiliza modelos externos.
No modifica las respuestas generadas.
No certifica equivalencia semantica ni causalidad.
"""

import re
import unicodedata

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


NUMBER_TOKEN = (
    r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)"
    r"(?:[eE][+-]?\d+)?"
)

P_VALUE_PATTERN = re.compile(
    r"(?<!\w)"
    r"p(?:[\s-]*(?:value|valor))?"
    r"\s*(<=|>=|!=|<|>|=|≤|≥|≠)\s*"
    r"(" + NUMBER_TOKEN + r")"
    r"(?![\w]|[.,]\d)",
    flags=re.IGNORECASE,
)

OPERATOR_MAP = {
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "<": "<",
    ">": ">",
    "=": "=",
    "<=": "<=",
    ">=": ">=",
    "!=": "!=",
}

SUPERSCRIPT_MAP = str.maketrans(
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺",
    "0123456789-+",
)


@dataclass(frozen=True)
class StatisticalExpression:
    """Expresion estadistica identificada."""

    kind: str
    value: Decimal
    operator: str
    raw: str


def normalize_statistical_text(text: str) -> str:
    """Normaliza signos y notacion sin alterar el original."""

    text = re.sub(
        r"10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)",
        lambda match: (
            "10^"
            + match.group(1).translate(SUPERSCRIPT_MAP)
        ),
        text,
    )

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("−", "-")

    text = re.sub(
        r"(" + NUMBER_TOKEN + r")"
        r"\s*[×x*]\s*10\s*\^\s*"
        r"\(?([+-]?\d+)\)?",
        lambda match: (
            match.group(1) + "e" + match.group(2)
        ),
        text,
    )

    return text


def normalize_statistical_number(value: str) -> Decimal:
    """Convierte una expresion numerica a Decimal."""

    normalized = normalize_statistical_text(
        value
    ).strip().replace(",", ".")

    try:
        number = Decimal(normalized)
    except InvalidOperation as exc:
        raise ValueError(
            "Expresion numerica no admitida."
        ) from exc

    if not number.is_finite():
        raise ValueError(
            "El valor numerico debe ser finito."
        )

    return number


def normalize_operator(operator: str) -> str:
    """Unifica operadores equivalentes."""

    normalized = operator.strip()

    if normalized not in OPERATOR_MAP:
        raise ValueError(
            "Operador estadistico no admitido."
        )

    return OPERATOR_MAP[normalized]


def extract_p_values(
    text: str,
) -> list[StatisticalExpression]:
    """Identifica valores p con operadores explicitos."""

    normalized = normalize_statistical_text(text)

    expressions = []

    for match in P_VALUE_PATTERN.finditer(normalized):

        expressions.append(
            StatisticalExpression(
                kind="p_value",
                value=normalize_statistical_number(
                    match.group(2)
                ),
                operator=normalize_operator(
                    match.group(1)
                ),
                raw=match.group(0),
            )
        )

    return expressions


def compare_p_value(
    claim: StatisticalExpression,
    evidence: list[StatisticalExpression],
) -> str:
    """Compara valores p sin inferir equivalencia semantica."""

    if claim.kind != "p_value":
        raise ValueError(
            "La expresion debe corresponder a un valor p."
        )

    if not Decimal("0") <= claim.value <= Decimal("1"):
        return "statistical_context_unverified"

    candidates = [
        item
        for item in evidence
        if item.kind == "p_value"
        and Decimal("0") <= item.value <= Decimal("1")
    ]

    if not candidates:
        return "statistical_context_unverified"

    same_value = [
        item
        for item in candidates
        if item.value == claim.value
    ]

    if not same_value:
        return "numeric_not_found"

    operators = {
        item.operator for item in same_value
    }

    if len(operators) > 1:
        return "statistical_context_unverified"

    if claim.operator in operators:
        return "numeric_match"

    return "operator_mismatch"


MEASURE_ALIASES = {
    "or": "OR",
    "odds ratio": "OR",
    "razon de momios": "OR",
    "razon de posibilidades": "OR",
    "rr": "RR",
    "relative risk": "RR",
    "risk ratio": "RR",
    "riesgo relativo": "RR",
    "irr": "IRR",
    "incidence rate ratio": "IRR",
    "razon de tasas de incidencia": "IRR",
    "hr": "HR",
    "hazard ratio": "HR",
    "pr": "PR",
    "prevalence ratio": "PR",
    "razon de prevalencias": "PR",
    "aor": "aOR",
    "adjusted odds ratio": "aOR",
    "odds ratio ajustado": "aOR",
    "arr": "aRR",
    "adjusted relative risk": "aRR",
    "adjusted risk ratio": "aRR",
    "riesgo relativo ajustado": "aRR",
}


def normalize_measure_text(text: str) -> str:
    """Normaliza etiquetas de medidas epidemiologicas."""

    text = normalize_statistical_text(text)

    text = unicodedata.normalize("NFD", text)

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return text


MEASURE_PATTERN = re.compile(
    r"(?<!\w)("
    + "|".join(
        re.escape(alias)
        for alias in sorted(
            MEASURE_ALIASES,
            key=len,
            reverse=True,
        )
    )
    + r")(?!\w)"
    + r"\s*(?:[:=]\s*|\s+)"
    + r"(" + NUMBER_TOKEN + r")"
    + r"(?![\w]|[.,]\d)",
    flags=re.IGNORECASE,
)


def extract_statistical_measures(
    text: str,
) -> list[StatisticalExpression]:
    """Extrae medidas con una cifra explicitamente asociada."""

    normalized = normalize_measure_text(text)

    expressions = []

    for match in MEASURE_PATTERN.finditer(normalized):

        label = match.group(1)
        key = label.casefold()

        # Evita interpretar palabras inglesas comunes
        # como abreviaturas epidemiologicas.
        if key in ("or", "pr", "arr"):
            if label not in ("OR", "PR", "aRR", "ARR"):
                continue

        # ARR tambien puede significar reduccion
        # absoluta del riesgo. No se presume equivalencia.
        if label == "ARR":
            continue

        expressions.append(
            StatisticalExpression(
                kind=MEASURE_ALIASES[key],
                value=normalize_statistical_number(
                    match.group(2)
                ),
                operator="=",
                raw=match.group(0),
            )
        )

    return expressions


def compare_statistical_measure(
    claim: StatisticalExpression,
    evidence: list[StatisticalExpression],
) -> str:
    """Compara la medida declarada y su valor numerico."""

    supported = set(MEASURE_ALIASES.values())

    if claim.kind not in supported:
        raise ValueError(
            "Medida estadistica no admitida."
        )

    if claim.value < 0:
        return "statistical_context_unverified"

    candidates = [
        item for item in evidence
        if item.kind in supported
        and item.value >= 0
    ]

    if not candidates:
        return "statistical_context_unverified"

    same_value = [
        item for item in candidates
        if item.value == claim.value
    ]

    if not same_value:
        return "numeric_not_found"

    measures = {
        item.kind for item in same_value
    }

    if len(measures) > 1:
        return "statistical_context_unverified"

    if claim.kind in measures:
        return "numeric_match"

    return "statistical_measure_mismatch"


@dataclass(frozen=True)
class ConfidenceInterval:
    """Intervalo de confianza identificado explicitamente."""

    level: Decimal
    lower: Decimal
    upper: Decimal
    raw: str


CI_LABEL = (
    r"(?:IC|CI|confidence interval|"
    r"intervalo de confianza)"
)

CI_LEVEL = r"(\d+(?:[.,]\d+)?)\s*%"

CI_BOUNDS = (
    r"\s*[:=]?\s*[\[(]?\s*"
    r"(" + NUMBER_TOKEN + r")"
    r"\s*(?:[-–—;]|\bto\b|\ba\b|"
    r"\bhasta\b|,\s+)\s*"
    r"(" + NUMBER_TOKEN + r")"
    r"\s*[\])]?"
)

CI_PATTERNS = (
    re.compile(
        r"(?<!\w)"
        + CI_LABEL
        + r"\s*(?:del\s+|de\s+|of\s+)?"
        + CI_LEVEL
        + CI_BOUNDS,
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)"
        + CI_LEVEL
        + r"\s*"
        + CI_LABEL
        + r"(?!\w)"
        + CI_BOUNDS,
        flags=re.IGNORECASE,
    ),
)


def extract_confidence_intervals(
    text: str,
) -> list[ConfidenceInterval]:
    """Extrae intervalos con nivel y limites explicitos."""

    normalized = normalize_measure_text(text)

    intervals = []
    seen_spans = set()

    for pattern in CI_PATTERNS:

        for match in pattern.finditer(normalized):

            if match.span() in seen_spans:
                continue

            seen_spans.add(match.span())

            intervals.append(
                ConfidenceInterval(
                    level=normalize_statistical_number(
                        match.group(1)
                    ),
                    lower=normalize_statistical_number(
                        match.group(2)
                    ),
                    upper=normalize_statistical_number(
                        match.group(3)
                    ),
                    raw=match.group(0),
                )
            )

    return intervals


def is_valid_confidence_interval(
    interval: ConfidenceInterval,
) -> bool:
    """Comprueba nivel de confianza y orden de limites."""

    return (
        Decimal("0") < interval.level < Decimal("100")
        and interval.lower <= interval.upper
    )


def compare_confidence_interval(
    claim: ConfidenceInterval,
    evidence: list[ConfidenceInterval],
) -> str:
    """Compara conjuntamente nivel y limites."""

    if not is_valid_confidence_interval(claim):
        return "confidence_interval_mismatch"

    candidates = [
        item for item in evidence
        if is_valid_confidence_interval(item)
    ]

    if not candidates:
        return "statistical_context_unverified"

    exact_matches = [
        item for item in candidates
        if item.level == claim.level
        and item.lower == claim.lower
        and item.upper == claim.upper
    ]

    if exact_matches:
        return "numeric_match"

    return "confidence_interval_mismatch"


UNIT_ALIASES = {
    "%": "percent",
    "percent": "percent",
    "percentage": "percent",
    "por ciento": "percent",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "kilogramo": "kg",
    "kilogramos": "kg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "gramo": "g",
    "gramos": "g",
    "mg": "mg",
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "kilometro": "km",
    "kilometros": "km",
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metro": "m",
    "metros": "m",
    "km2": "km2",
    "km^2": "km2",
    "m2": "m2",
    "m^2": "m2",
    "ha": "ha",
    "hectare": "ha",
    "hectares": "ha",
    "hectarea": "ha",
    "hectareas": "ha",
    "day": "day",
    "days": "day",
    "dia": "day",
    "dias": "day",
    "week": "week",
    "weeks": "week",
    "semana": "week",
    "semanas": "week",
    "month": "month",
    "months": "month",
    "mes": "month",
    "meses": "month",
    "year": "year",
    "years": "year",
    "ano": "year",
    "anos": "year",
    "hour": "hour",
    "hours": "hour",
    "hora": "hour",
    "horas": "hour",
    "°c": "celsius",
    "°f": "fahrenheit",
    "percentage point": "percentage_point",
    "percentage points": "percentage_point",
    "punto porcentual": "percentage_point",
    "puntos porcentuales": "percentage_point",
}

UNIT_PATTERN = re.compile(
    r"(?<![\w.,])"
    r"(" + NUMBER_TOKEN + r")"
    r"\s*("
    + "|".join(
        re.escape(alias)
        for alias in sorted(
            UNIT_ALIASES,
            key=len,
            reverse=True,
        )
    )
    + r")(?![\w/%^])",
    flags=re.IGNORECASE,
)


def extract_quantities(
    text: str,
) -> list[StatisticalExpression]:
    """Identifica cantidades con unidades explicitas."""

    normalized = normalize_measure_text(text)

    quantities = []

    for match in UNIT_PATTERN.finditer(normalized):

        # No interpretar unidades compuestas parcialmente.
        remaining = normalized[match.end():]

        if re.match(r"\s*/", remaining):
            continue

        quantities.append(
            StatisticalExpression(
                kind=UNIT_ALIASES[
                    match.group(2).casefold()
                ],
                value=normalize_statistical_number(
                    match.group(1)
                ),
                operator="=",
                raw=match.group(0),
            )
        )

    return quantities


def compare_quantity(
    claim: StatisticalExpression,
    evidence: list[StatisticalExpression],
) -> str:
    """Compara conjuntamente la cantidad y su unidad."""

    supported = set(UNIT_ALIASES.values())

    if claim.kind not in supported:
        raise ValueError("Unidad no admitida.")

    candidates = [
        item for item in evidence
        if item.kind in supported
    ]

    if not candidates:
        return "statistical_context_unverified"

    same_value = [
        item for item in candidates
        if item.value == claim.value
    ]

    if not same_value:
        return "statistical_context_unverified"

    units = {
        item.kind for item in same_value
    }

    if len(units) > 1:
        return "statistical_context_unverified"

    if claim.kind in units:
        return "numeric_match"

    return "unit_mismatch"


EFFECT_DIRECTION_ALIASES = {
    "increase": "increase",
    "increased": "increase",
    "increasing": "increase",
    "aumento": "increase",
    "aumentaron": "increase",
    "aumenta": "increase",
    "incremento": "increase",
    "incrementaron": "increase",
    "incrementa": "increase",
    "decrease": "decrease",
    "decreased": "decrease",
    "decreasing": "decrease",
    "reduction": "decrease",
    "reduced": "decrease",
    "reduccion": "decrease",
    "redujo": "decrease",
    "redujeron": "decrease",
    "disminucion": "decrease",
    "disminuyo": "decrease",
    "disminuyeron": "decrease",
}

EFFECT_DIRECTION_PATTERN = re.compile(
    r"(?<!\w)("
    + "|".join(
        re.escape(alias)
        for alias in sorted(
            EFFECT_DIRECTION_ALIASES,
            key=len,
            reverse=True,
        )
    )
    + r")(?!\w)"
    + r"\s+(?:by\s+|of\s+|del\s+|de\s+|"
    + r"en\s+(?:un\s+)?|un\s+)?"
    + r"(" + NUMBER_TOKEN + r")"
    + r"\s*(?:%|percent\b|por ciento\b)"
    + r"(?!\w)",
    flags=re.IGNORECASE,
)

NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|never|without|sin|"
    r"neither|nunca|ningun|ninguna)\b",
    flags=re.IGNORECASE,
)


def extract_effect_directions(
    text: str,
) -> list[StatisticalExpression]:
    """Extrae cambios porcentuales de direccion explicita."""

    normalized = normalize_measure_text(text)

    expressions = []

    for match in EFFECT_DIRECTION_PATTERN.finditer(
        normalized
    ):

        prefix = normalized[:match.start()]

        local_context = re.split(
            r"[.!?;\n]",
            prefix,
        )[-1]

        kind = EFFECT_DIRECTION_ALIASES[
            match.group(1).casefold()
        ]

        # La negacion impide afirmar una direccion.
        if NEGATION_PATTERN.search(local_context):
            kind = "direction_unverified"

        expressions.append(
            StatisticalExpression(
                kind=kind,
                value=normalize_statistical_number(
                    match.group(2)
                ),
                operator="=",
                raw=match.group(0),
            )
        )

    return expressions


def compare_effect_direction(
    claim: StatisticalExpression,
    evidence: list[StatisticalExpression],
) -> str:
    """Compara cambios porcentuales explicitamente descritos."""

    supported = {"increase", "decrease"}

    if claim.kind not in supported:
        return "statistical_context_unverified"

    if claim.value <= 0:
        return "statistical_context_unverified"

    same_value = [
        item for item in evidence
        if item.value == claim.value
    ]

    if not same_value:
        return "statistical_context_unverified"

    directions = {
        item.kind for item in same_value
    }

    if "direction_unverified" in directions:
        return "statistical_context_unverified"

    if len(directions) != 1:
        return "statistical_context_unverified"

    if claim.kind in directions:
        return "numeric_match"

    if directions.issubset(supported):
        return "effect_direction_mismatch"

    return "statistical_context_unverified"
