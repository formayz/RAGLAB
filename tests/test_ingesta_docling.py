"""Pruebas focalizadas de extracción/fragmentación sin crear Deep Lake."""

from pathlib import Path
from types import SimpleNamespace

import IngestaDocling as ingesta


class FakeDoc:
    def __init__(self, pairs):
        self.pairs = pairs

    def iterate_items(self):
        # Réplica del formato Docling: cada entrada es (item, level).
        yield from self.pairs

    def resolve_ref(self, ref):
        return ref


class FakeConverter:
    def __init__(self, doc):
        self.doc = doc

    def convert(self, _path):
        return SimpleNamespace(document=self.doc)


def item(kind, text="", ref="#/items/0", page=1, bbox=(10, 20, 30, 40), **attrs):
    provenance = SimpleNamespace(
        page_no=page,
        bbox=SimpleNamespace(),
    )
    # Keep a simple bbox object; serializers must preserve its coordinates.
    provenance.bbox = SimpleNamespace(l=bbox[0], t=bbox[1], r=bbox[2], b=bbox[3], coord_origin=SimpleNamespace(value="TOPLEFT"))
    return SimpleNamespace(
        label=SimpleNamespace(value=kind), text=text, self_ref=ref,
        parent=None, children=[], prov=[provenance], **attrs,
    )


def test_extract_unpacks_item_level_and_preserves_hierarchy_and_provenance():
    title = item("section_header", "Capítulo", "#/items/0", page=1)
    sub = item("section_header", "Subsección", "#/items/1", page=1)
    para = item("text", "Hallazgo documentado.", "#/items/2", page=2)
    converter = FakeConverter(FakeDoc([(title, 0), (sub, 1), (para, 2)]))

    chunks = ingesta._extract(converter, Path("paper.pdf"))

    assert len(chunks) == 1
    metadata = chunks[0]["metadata"]
    assert metadata["section"] == "Capítulo / Subsección"
    assert metadata["element_ids"] == ["#/items/2"]
    assert metadata["pages"] == [2]
    assert metadata["page"] == 1  # Retriever adds one to page.
    assert metadata["page_label"] == "2"
    assert metadata["provenance"][0]["element_id"] == "#/items/2"
    assert metadata["provenance"][0]["bbox"]["l"] == 10


def test_tables_are_structured_and_visuals_without_caption_are_not_indexed(monkeypatch):
    monkeypatch.setattr(ingesta, "TABLE_CHUNK_CHARS", 18)
    header = item("section_header", "Resultados", "#/items/0")
    table = item(
        "table", ref="#/items/1", data={"cells": [1]},
    )
    table.export_to_markdown = lambda doc=None: "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    visual = item("picture", ref="#/items/2", captions=[])
    converter = FakeConverter(FakeDoc([(header, 0), (table, 1), (visual, 1)]))

    chunks = ingesta._extract(converter, Path("paper.pdf"))

    assert chunks
    assert all(c["metadata"]["content_kind"] == "structured_table" for c in chunks)
    assert all(c["metadata"]["section"] == "Resultados" for c in chunks)
    assert all(c["metadata"]["table_parts"] >= 1 for c in chunks)
    assert sum(c["metadata"]["table_part"] == 1 for c in chunks) == 1
    assert not any(c["metadata"]["content_kind"] == "visual_reference_only" for c in chunks)


def test_visual_caption_is_indexed_without_semantic_description():
    picture = item("picture", ref="#/items/0", captions=["Figura 1. Distribución"])
    chunks = ingesta._extract(FakeConverter(FakeDoc([(picture, 0)])), Path("paper.pdf"))
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Figura 1. Distribución"
    assert chunks[0]["metadata"]["content_kind"] == "visual_reference_only"
    assert chunks[0]["metadata"]["semantic_interpretation"] == "not_performed"
