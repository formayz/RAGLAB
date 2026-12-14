"""Ingesta estructurada de PPA_COMPLEJO.pdf mediante Docling y Deep Lake.

La extracción conserva los elementos y su procedencia; no interpreta imágenes.
Ejecución: ``python IngestaDocling.py``. Requiere Docling, Deep Lake y
sentence-transformers ya instalados en el entorno activo.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent
PDF_PATH = PROJECT_ROOT / "PPA_COMPLEJO.pdf"
DATASET_PATH = PROJECT_ROOT / "deeplake_db" / "ppa_docling"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_CHUNK_CHARS = 1800
TABLE_CHUNK_CHARS = 1400


def _import_runtime() -> tuple[Any, Any, Any]:
    """Importa dependencias solo al ejecutar la ingesta, no al importar módulo."""
    try:
        from docling.document_converter import DocumentConverter
        import deeplake
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Falta una dependencia de ejecución (docling, deeplake o "
            "sentence-transformers). No se instalaron dependencias automáticamente."
        ) from exc
    return DocumentConverter, deeplake, SentenceTransformer


def _json_value(value: Any) -> Any:
    """Convierte metadatos/objetos Docling en JSON sin perder su representación."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return _json_value(value.model_dump(mode="json"))
        except (TypeError, ValueError):
            pass
    if hasattr(value, "dict"):
        try:
            return _json_value(value.dict())
        except (TypeError, ValueError):
            pass
    return str(value)


def _element_type(item: Any) -> str:
    label = getattr(item, "label", None)
    return str(getattr(label, "value", label) or type(item).__name__).lower()


def _provenance(item: Any) -> dict[str, Any]:
    provs = getattr(item, "prov", None) or []
    result = []
    pages = []
    for prov in provs:
        bbox = getattr(prov, "bbox", None)
        page_no = getattr(prov, "page_no", None)
        if page_no is not None and page_no not in pages:
            pages.append(page_no)
        bbox_value = _json_value(bbox)
        if not isinstance(bbox_value, (dict, list, str, int, float, bool, type(None))):
            bbox_value = {
                key: _json_value(getattr(bbox, key))
                for key in ("l", "t", "r", "b", "coord_origin")
                if hasattr(bbox, key)
            }
        if isinstance(bbox_value, str) and bbox is not None and not hasattr(bbox, "model_dump"):
            coordinates = {key: getattr(bbox, key) for key in ("l", "t", "r", "b") if hasattr(bbox, key)}
            if coordinates:
                coordinates["coord_origin"] = getattr(bbox, "coord_origin", None)
                bbox_value = _json_value(coordinates)
        result.append({
            "page_no": page_no,
            "bbox": bbox_value,
            "coord_origin": str(getattr(getattr(bbox, "coord_origin", None), "value", "")) or None,
        })
    metadata: dict[str, Any] = {"provenance": result, "pages": pages}
    if pages:
        # Docling page_no is one-based; the existing retriever adds one to `page`.
        metadata["page"] = int(pages[0]) - 1
        metadata["page_label"] = str(pages[0])
    return metadata


def _ref(item: Any) -> str | None:
    ref = getattr(item, "self_ref", None)
    return str(ref) if ref is not None else None


def _caption_text(item: Any, doc: Any) -> list[str]:
    captions = getattr(item, "captions", None) or []
    texts = []
    for caption in captions:
        try:
            resolved = doc.resolve_ref(caption)
            text = getattr(resolved, "text", resolved if isinstance(resolved, str) else None)
        except (AttributeError, KeyError, ValueError, TypeError):
            text = getattr(caption, "text", None)
        if text:
            texts.append(str(text))
    return texts


def _item_record(item: Any, doc: Any, index: int, level: int = 0) -> dict[str, Any]:
    kind = _element_type(item)
    record: dict[str, Any] = {
        "element_id": _ref(item) or f"item-{index}",
        "element_type": kind,
        "level": int(level),
        "parent": _json_value(getattr(item, "parent", None)),
        "children": _json_value(getattr(item, "children", None) or []),
        **_provenance(item),
    }
    captions = _caption_text(item, doc)
    if captions:
        record["captions"] = captions
    if "table" in kind:
        table = getattr(item, "data", None)
        record["table_data"] = _json_value(table)
        try:
            record["table_markdown"] = item.export_to_markdown(doc=doc)
        except (AttributeError, TypeError, ValueError):
            pass
    elif "picture" in kind or any(x in kind for x in ("figure", "chart", "graphic")):
        record["visual_asset"] = True
        record["semantic_interpretation"] = "not_performed"
        # Retain Docling's references and metadata; do not describe image content.
        record["image_metadata"] = _json_value(getattr(item, "data", None))
    else:
        record["text"] = str(getattr(item, "text", "") or "").strip()
    return record


def _is_visual(kind: str) -> bool:
    return any(token in kind for token in ("picture", "figure", "chart", "graphic", "diagram", "map"))


def _is_table(kind: str) -> bool:
    return "table" in kind


def _chunks(records: Iterable[dict[str, Any]], source: Path) -> list[dict[str, Any]]:
    """Agrupa narración por encabezados; tablas/visuales quedan como registros propios."""
    output: list[dict[str, Any]] = []
    section: list[str] = []
    section_ids: list[str] = []
    section_heading: dict[int, str] = {}
    section_pages: list[int] = []
    section_provenance: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal section, section_ids, section_pages, section_provenance
        text = "\n\n".join(section).strip()
        while text:
            part = text[:MAX_CHUNK_CHARS]
            if len(text) > MAX_CHUNK_CHARS:
                boundary = max(part.rfind("\n\n"), part.rfind(". "))
                if boundary > MAX_CHUNK_CHARS // 2:
                    part, text = text[:boundary + 1], text[boundary + 1:].lstrip()
                else:
                    text = text[MAX_CHUNK_CHARS:].lstrip()
            else:
                text = ""
            chunk_metadata = {
                "source": str(source), "element_type": "narrative",
                "section": " / ".join(section_heading[k] for k in sorted(section_heading)),
                "element_ids": list(section_ids), "pages": list(section_pages),
                "provenance": list(section_provenance),
                "content_kind": "extracted_text_not_image_interpretation",
            }
            if section_pages:
                chunk_metadata["page"] = int(section_pages[0]) - 1
                chunk_metadata["page_label"] = str(section_pages[0])
            output.append({"text": part.strip(), "metadata": chunk_metadata})
        section, section_ids, section_pages, section_provenance = [], [], [], []

    for record in records:
        kind = record["element_type"]
        if _is_visual(kind) or _is_table(kind):
            flush()
            metadata = {k: v for k, v in record.items() if k not in ("text", "table_markdown")}
            if "table" in kind:
                metadata["content_kind"] = "structured_table"
                metadata["section"] = " / ".join(section_heading[k] for k in sorted(section_heading))
                table_text = record.get("table_markdown") or json.dumps(
                    record.get("table_data"), ensure_ascii=False, default=str
                )
                # Divide large tables on row boundaries, repeating headers/context.
                lines = str(table_text).splitlines() or [str(table_text)]
                header = lines[:2] if len(lines) > 2 else lines[:1]
                rows = lines[len(header):]
                parts: list[str] = []
                current = list(header)
                for row in rows:
                    if sum(map(len, current)) + len(row) > TABLE_CHUNK_CHARS and len(current) > len(header):
                        parts.append("\n".join(current))
                        current = list(header)
                    current.append(row)
                if current:
                    parts.append("\n".join(current))
                for part_index, part in enumerate(parts, 1):
                    table_meta = dict(metadata)
                    table_meta.update({"table_part": part_index, "table_parts": len(parts)})
                    output.append({"text": part, "metadata": {"source": str(source), **table_meta}})
            else:
                metadata["content_kind"] = "visual_reference_only"
                metadata["section"] = " / ".join(section_heading[k] for k in sorted(section_heading))
                # Only an extracted caption is indexable; never synthesize a visual claim.
                caption_text = "\n".join(record.get("captions", []))
                if caption_text.strip():
                    output.append({"text": caption_text, "metadata": {"source": str(source), **metadata}})
        else:
            value = record.get("text", "")
            if not value:
                continue
            if "section_header" in kind or "title" in kind:
                flush()
                level = max(0, int(record.get("level", 0)))
                for old_level in [key for key in section_heading if key >= level]:
                    del section_heading[old_level]
                section_heading[level] = value
                # Heading is context, not a standalone evidence chunk.
                continue
            section.append(value)
            section_ids.append(record["element_id"])
            for prov in record.get("provenance", []):
                page_no = prov.get("page_no")
                if page_no is not None and page_no not in section_pages:
                    section_pages.append(page_no)
                section_provenance.append({"element_id": record["element_id"], **prov})
    flush()
    return output


def _extract(converter: Any, pdf_path: Path) -> list[dict[str, Any]]:
    result = converter.convert(str(pdf_path))
    doc = result.document
    records = []
    for i, pair in enumerate(doc.iterate_items(), 1):
        # Docling yields (item, level), while accepting an item-only iterator
        # keeps this helper compatible with lightweight adapters/tests.
        if isinstance(pair, tuple) and len(pair) == 2:
            item, level = pair
        else:
            item, level = pair, 0
        records.append(_item_record(item, doc, i, level))
    chunks = _chunks(records, pdf_path)
    visual_count = sum(1 for record in records if _is_visual(record["element_type"]))
    table_count = sum(1 for record in records if _is_table(record["element_type"]))
    narrative_count = sum(1 for chunk in chunks if chunk["metadata"]["content_kind"] == "extracted_text_not_image_interpretation")
    print(
        "Diagnóstico Docling: "
        f"{len(records)} elementos extraídos; {narrative_count} fragmentos narrativos; "
        f"{table_count} tablas; {visual_count} referencias visuales."
    )
    return chunks


def build_database(
    pdf_path: Path = PDF_PATH,
    dataset_path: Path = DATASET_PATH,
    *,
    converter: Any = None,
    embeddings_model: Any = None,
    deeplake_module: Any = None,
) -> int:
    """Extrae, fragmenta y crea una base local nueva; jamás sobrescribe una ruta."""
    pdf_path, dataset_path = Path(pdf_path), Path(dataset_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"No se encontró el PDF: {pdf_path}")
    if dataset_path.exists():
        raise FileExistsError(f"El destino ya existe; no se sobrescribirá: {dataset_path}")
    if converter is None or embeddings_model is None or deeplake_module is None:
        dc, dl, st = _import_runtime()
        converter = converter or dc()
        deeplake_module = deeplake_module or dl
        embeddings_model = embeddings_model or st(MODEL_NAME, device="cpu")
    chunks = [chunk for chunk in _extract(converter, pdf_path) if chunk["text"].strip()]
    if not chunks:
        raise ValueError("Docling no produjo fragmentos indexables.")
    vectors = embeddings_model.encode(
        [chunk["text"] for chunk in chunks], normalize_embeddings=True,
        convert_to_numpy=True,
    )
    # mkdir(exist_ok=False) sirve como reserva atómica y evita sobrescrituras.
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.mkdir(exist_ok=False)
    try:
        ds = deeplake_module.empty(str(dataset_path.resolve()), overwrite=False, verbose=False)
        ds.create_tensor("embedding", htype="embedding", dtype="float32")
        ds.create_tensor("text", htype="text")
        ds.create_tensor("metadata", htype="json")
        for chunk, vector in zip(chunks, vectors):
            metadata = {**chunk["metadata"], "id": str(uuid.uuid4()), "embedding_model": MODEL_NAME}
            ds.append({"embedding": vector, "text": chunk["text"], "metadata": metadata})
        return len(chunks)
    except Exception:
        # No eliminar restos: conservarlos permite investigar fallos y no arriesgar datos.
        raise


def main() -> None:
    count = build_database()
    print(f"Ingesta completada: {count} fragmentos en {DATASET_PATH}")
    print("Las figuras se almacenan como referencias extraídas; no se interpretaron semánticamente.")


if __name__ == "__main__":
    main()