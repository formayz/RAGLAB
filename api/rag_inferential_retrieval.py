"""Recuperacion complementaria de evidencia tabular inferencial."""

import re
from copy import deepcopy
from typing import Any

from api.rag_table_expansion import (
    chunk_identity,
    table_identity,
    table_part,
    valid_similarity,
    extract_header,
    restore_header,
    expand_table_context,
    validate_expansion_config,
)


DEFAULT_CONFIG = {
    "enabled": False,
    "max_tables": 1,
    "max_additional_chunks": 8,
}


def validate_inferential_config(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Valida la configuracion de recuperacion inferencial."""

    if config is not None and not isinstance(config, dict):
        raise ValueError(
            "La configuracion inferencial debe ser un diccionario."
        )

    supplied = config or {}

    unknown = set(supplied) - set(DEFAULT_CONFIG)

    if unknown:
        raise ValueError(
            f"Parametros inferenciales desconocidos: {sorted(unknown)}"
        )

    settings = {**DEFAULT_CONFIG, **supplied}

    if type(settings["enabled"]) is not bool:
        raise ValueError("enabled debe ser booleano.")

    for field in ("max_tables", "max_additional_chunks"):

        value = settings[field]

        if type(value) is not int or value < 0:
            raise ValueError(
                f"{field} debe ser un entero no negativo."
            )

    return settings


def is_inferential_header(header: str) -> bool:
    """Reconoce encabezados con medidas, IC y valores p."""

    if not isinstance(header, str):
        return False

    text = header.casefold()

    measure = re.search(
        r"\b(or|rr|irr|hr|aor|arr|pr)\b",
        text,
        flags=re.IGNORECASE,
    )

    confidence = re.search(
        r"\b(ic|ci)\b",
        text,
    )

    p_value = re.search(
        r"\bp[\s-]*(value|valor)\b|\bvalor[\s-]*p\b",
        text,
    )

    return bool(measure and confidence and p_value)


def inferential_header(
    group: list[dict[str, Any]],
) -> tuple[str, str] | None:
    """Localiza un encabezado inferencial existente."""

    for chunk in sorted(group, key=table_part):

        header = extract_header(
            str(chunk.get("text", ""))
        )

        if header and is_inferential_header(header[0]):
            return header

    return None


def complete_table_group(
    group: list[dict[str, Any]],
) -> bool:
    """Comprueba integridad e identidad de un grupo tabular."""

    if not group:
        return False

    keys = {table_identity(c) for c in group}

    if None in keys or len(keys) != 1:
        return False

    identities = [chunk_identity(c) for c in group]

    if None in identities:
        return False

    if len(identities) != len(set(identities)):
        return False

    totals = [
        c.get("metadata", {}).get("table_parts")
        for c in group
    ]

    if any(
        type(value) is not int or value <= 0
        for value in totals
    ):
        return False

    if len(set(totals)) != 1:
        return False

    expected = totals[0]

    parts = sorted(table_part(c) for c in group)

    return (
        len(group) == expected
        and parts == list(range(1, expected + 1))
        and all(valid_similarity(c) for c in group)
    )


def rank_inferential_tables(
    corpus_chunks: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Ordena grupos inferenciales completos por similitud."""

    groups = {}

    for chunk in corpus_chunks:

        key = table_identity(chunk)

        if key is not None:
            groups.setdefault(key, []).append(chunk)

    eligible = [
        group
        for group in groups.values()
        if complete_table_group(group)
        and inferential_header(group) is not None
    ]

    eligible.sort(
        key=lambda group: max(
            float(c["score"]) for c in group
        ),
        reverse=True,
    )

    return deepcopy(eligible)


def supplement_inferential_context(
    retrieved_chunks: list[dict[str, Any]],
    corpus_chunks: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    expansion_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Complementa la recuperacion sin modificar los originales."""

    settings = validate_inferential_config(config)
    expansion = validate_expansion_config(expansion_config)

    results = deepcopy(retrieved_chunks)

    if not settings["enabled"]:
        return results

    if not expansion["enabled"]:
        return results

    if settings["max_tables"] == 0:
        return results

    seen = {
        chunk_identity(c)
        for c in results
        if chunk_identity(c) is not None
    }

    additional_count = 0

    ranked = rank_inferential_tables(corpus_chunks)

    for group in ranked[:settings["max_tables"]]:

        key = table_identity(group[0])
        header = inferential_header(group)

        missing = [
            c for c in group
            if chunk_identity(c) not in seen
        ]

        remaining = (
            settings["max_additional_chunks"]
            - additional_count
        )

        if len(missing) > remaining:
            continue

        anchor = max(
            group,
            key=lambda c: float(c["score"]),
        )

        expanded = expand_table_context(
            retrieved_chunks=[anchor],
            corpus_chunks=group,
            config={
                **expansion,
                "max_tables": 1,
                "max_additional_chunks": len(group),
            },
        )

        if not complete_table_group(expanded):
            continue

        existing_group = [
            chunk for chunk in results
            if table_identity(chunk) == key
        ]

        expected_parts = {
            chunk_identity(chunk): table_part(chunk)
            for chunk in group
        }

        if any(
            chunk_identity(chunk) not in expected_parts
            or expected_parts[chunk_identity(chunk)] != table_part(chunk)
            for chunk in existing_group
        ):
            continue

        additions = [
            deepcopy(chunk)
            for chunk in expanded
            if chunk_identity(chunk) not in seen
        ]

        combined_group = [
            *existing_group,
            *additions,
        ]

        if not complete_table_group(combined_group):
            continue

        if len(additions) > remaining:
            continue

        anchor_identity = chunk_identity(anchor)

        for chunk in additions:

            if chunk_identity(chunk) == anchor_identity:
                chunk["metadata"]["retrieval_method"] = (
                    "inferential_retrieval"
                )
                chunk["metadata"].pop(
                    "expansion_anchor_id", None
                )

        for index, chunk in enumerate(results):

            if (
                table_identity(chunk) == key
                and expansion["preserve_headers"]
            ):
                results[index] = restore_header(
                    chunk,
                    header,
                )

        for chunk in additions:

            identity = chunk_identity(chunk)

            results.append(chunk)
            seen.add(identity)
            additional_count += 1

    return results
