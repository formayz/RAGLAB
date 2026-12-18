"""Expansion contextual y trazable de tablas documentales."""

from copy import deepcopy
from math import isfinite
from typing import Any


DEFAULT_CONFIG = {
    "enabled": False,
    "max_tables": 2,
    "max_additional_chunks": 8,
    "include_all_parts": True,
    "preserve_headers": True,
    "include_notes": True,
    "deduplicate": True,
}


def validate_expansion_config(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Valida los parametros de expansion contextual."""

    settings = {**DEFAULT_CONFIG, **(config or {})}

    boolean_fields = (
        "enabled",
        "include_all_parts",
        "preserve_headers",
        "include_notes",
        "deduplicate",
    )

    for field in boolean_fields:
        if not isinstance(settings[field], bool):
            raise ValueError(f"{field} debe ser booleano.")

    for field in ("max_tables", "max_additional_chunks"):
        value = settings[field]

        if type(value) is not int or value < 0:
            raise ValueError(
                f"{field} debe ser un entero no negativo."
            )

    return settings


def chunk_identity(
    chunk: dict[str, Any],
) -> tuple[str, str] | None:
    """Identifica un fragmento dentro de su documento."""

    metadata = chunk.get("metadata") or {}

    source = metadata.get("source")
    chunk_id = metadata.get("id")

    if not source or not chunk_id:
        return None

    return str(source), str(chunk_id)


def table_identity(
    chunk: dict[str, Any],
) -> tuple[str, str] | None:
    """Identifica una tabla sin mezclar documentos."""

    metadata = chunk.get("metadata") or {}

    if metadata.get("element_type") != "table":
        return None

    source = metadata.get("source")
    element_id = metadata.get("element_id")

    if not source or not element_id:
        return None

    return str(source), str(element_id)


def table_part(chunk: dict[str, Any]) -> int:
    """Obtiene la posicion del fragmento en la tabla."""

    metadata = chunk.get("metadata") or {}

    value = metadata.get("table_part")

    if type(value) is int and value > 0:
        return value

    return 0


def valid_similarity(chunk: dict[str, Any]) -> bool:
    """Comprueba que la similitud sea numerica y finita."""

    try:
        score = float(chunk["score"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False

    return isfinite(score) and -1.0 <= score <= 1.0


def is_separator(line: str) -> bool:
    """Identifica una linea separadora de tabla Markdown."""

    stripped = line.strip()

    if not stripped.startswith("|"):
        return False

    cells = stripped.strip("|").split("|")

    return bool(cells) and all(
        bool(cell.strip())
        and set(cell.strip()).issubset({"-", ":"})
        and "-" in cell
        for cell in cells
    )


def column_count(line: str) -> int:
    """Cuenta las columnas de una fila Markdown."""

    return len(line.strip().strip("|").split("|"))


def extract_header(
    text: str,
) -> tuple[str, str] | None:
    """Extrae encabezados existentes sin inventar columnas."""

    lines = text.splitlines()

    for index in range(len(lines) - 1):
        current = lines[index].strip()
        following = lines[index + 1].strip()

        if (
            current.startswith("|")
            and not is_separator(current)
            and is_separator(following)
            and column_count(current) == column_count(following)
        ):
            return current, following

    return None


def is_notes_fragment(chunk: dict[str, Any]) -> bool:
    """Identifica partes de tabla sin filas Markdown."""

    text = str(chunk.get("text", ""))

    return (
        table_identity(chunk) is not None
        and table_part(chunk) > 1
        and bool(text.strip())
        and not any(
            line.strip().startswith("|")
            for line in text.splitlines()
        )
    )


def restore_header(
    chunk: dict[str, Any],
    header: tuple[str, str] | None,
) -> dict[str, Any]:
    """Restaura encabezados solo si las columnas coinciden."""

    result = deepcopy(chunk)

    if header is None:
        return result

    text = result.get("text", "")

    if not isinstance(text, str) or extract_header(text):
        return result

    lines = text.splitlines()

    row_indices = [
        index
        for index, line in enumerate(lines)
        if line.strip().startswith("|")
        and not is_separator(line)
    ]

    if not row_indices:
        return result

    expected_columns = column_count(header[0])

    if any(
        column_count(lines[index]) != expected_columns
        for index in row_indices
    ):
        return result

    first_row = row_indices[0]

    lines[first_row:first_row] = [
        header[0],
        header[1],
    ]

    result["text"] = "\n".join(lines)

    result.setdefault("metadata", {})
    result["metadata"]["header_restored"] = True

    return result


def expand_table_context(
    retrieved_chunks: list[dict[str, Any]],
    corpus_chunks: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Amplia tablas relacionadas sin modificar el corpus original."""

    settings = validate_expansion_config(config)

    if not settings["enabled"]:
        return deepcopy(retrieved_chunks)

    results = []
    seen = set()
    selected_tables = {}

    for chunk in retrieved_chunks:
        identity = chunk_identity(chunk)

        if (
            settings["deduplicate"]
            and identity is not None
            and identity in seen
        ):
            continue

        result = deepcopy(chunk)

        result.setdefault("metadata", {})
        result["metadata"]["retrieval_method"] = "vector"

        results.append(result)

        if identity is not None:
            seen.add(identity)

        table_key = table_identity(chunk)

        if (
            table_key is not None
            and table_key not in selected_tables
            and len(selected_tables) < settings["max_tables"]
        ):
            selected_tables[table_key] = chunk

    table_groups = {
        key: [] for key in selected_tables
    }

    for chunk in corpus_chunks:
        key = table_identity(chunk)

        if key in table_groups:
            table_groups[key].append(chunk)

    additional_count = 0

    for key, anchor in selected_tables.items():
        group = sorted(
            table_groups[key],
            key=table_part,
        )

        header = None

        if settings["preserve_headers"]:
            for candidate in group:
                header = extract_header(
                    str(candidate.get("text", ""))
                )

                if header is not None:
                    break

            if header is not None:
                for index, result in enumerate(results):
                    if table_identity(result) == key:
                        results[index] = restore_header(
                            result,
                            header,
                        )

        for candidate in group:
            if additional_count >= settings["max_additional_chunks"]:
                break

            identity = chunk_identity(candidate)

            if identity is None or identity in seen:
                continue

            if not valid_similarity(candidate):
                continue

            part = table_part(candidate)

            if part <= 0:
                continue

            notes = is_notes_fragment(candidate)

            if notes and not settings["include_notes"]:
                continue

            if not notes and not settings["include_all_parts"]:
                continue

            result = deepcopy(candidate)

            if settings["preserve_headers"]:
                result = restore_header(result, header)

            result.setdefault("metadata", {})

            result["metadata"]["retrieval_method"] = (
                "table_expansion"
            )

            result["metadata"]["expansion_anchor_id"] = (
                anchor.get("metadata", {}).get("id")
            )

            results.append(result)
            seen.add(identity)
            additional_count += 1

    return results
