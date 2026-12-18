"""Pruebas unitarias de expansion contextual de tablas."""

import unittest
from copy import deepcopy

from api.rag_table_expansion import (
    chunk_identity,
    table_identity,
    table_part,
    valid_similarity,
    extract_header,
    restore_header,
    is_notes_fragment,
    validate_expansion_config,
    expand_table_context,
)


HEADER = "| Covariates | OR (95% IC) | p-value |"
SEPARATOR = "|---|---|---|"


def make_chunk(
    chunk_id,
    part=1,
    text=None,
    source="documento_a.pdf",
    element_id="#/tables/3",
    element_type="table",
    score=0.80,
):
    """Construye fragmentos sinteticos con metadatos."""

    if text is None:
        text = (
            "Table 4. Regression model.\n\n"
            f"{HEADER}\n"
            f"{SEPARATOR}\n"
            "| Sex | 1.15 [1.08-1.22] | < .0001 |"
        )

    return {
        "text": text,
        "score": score,
        "metadata": {
            "id": chunk_id,
            "source": source,
            "element_id": element_id,
            "element_type": element_type,
            "table_part": part,
            "table_parts": 4,
            "page": 8,
            "page_label": "9",
        },
    }


class TestRagTableExpansion(unittest.TestCase):

    def setUp(self):

        self.part1 = make_chunk(
            "table-a-part-1",
            part=1,
            score=0.83,
        )

        self.part2 = make_chunk(
            "table-a-part-2",
            part=2,
            score=0.79,
            text=(
                "Table 4. Regression model.\n\n"
                "| Age | 0.66 [0.47-0.95] | .025 |\n"
                "| Education | 0.97 [0.97-0.98] | < .0001 |"
            ),
        )

        self.part3 = make_chunk(
            "table-a-part-3",
            part=3,
            score=0.82,
            text=(
                "Table 4. Regression model.\n\n"
                "| Movements | 1.64 [1.22-2.19] | .001 |"
            ),
        )

        self.part4 = make_chunk(
            "table-a-part-4",
            part=4,
            score=0.75,
            text=(
                "Table 4. Regression model.\n\n"
                "a IDM indicates Material Deprivation Index."
            ),
        )

        self.narrative = make_chunk(
            "narrative-1",
            element_type="narrative",
            element_id="#/texts/1",
            text="The farmer demographic characteristics.",
            score=0.90,
        )

        self.retrieved = [
            self.narrative,
            self.part1,
            self.part3,
        ]

        self.corpus = [
            self.narrative,
            self.part1,
            self.part2,
            self.part3,
            self.part4,
        ]

        self.config = {
            "enabled": True,
            "max_tables": 2,
            "max_additional_chunks": 8,
            "include_all_parts": True,
            "preserve_headers": True,
            "include_notes": True,
            "deduplicate": True,
        }

    def expand(self, retrieved=None, corpus=None, **overrides):

        config = {
            **self.config,
            **overrides,
        }

        return expand_table_context(
            self.retrieved if retrieved is None else retrieved,
            self.corpus if corpus is None else corpus,
            config,
        )

    def ids(self, chunks):

        return [
            chunk["metadata"]["id"]
            for chunk in chunks
        ]

    def get_chunk(self, chunks, chunk_id):

        return next(
            chunk
            for chunk in chunks
            if chunk["metadata"]["id"] == chunk_id
        )

    def test_01_default_configuration_disabled(self):

        settings = validate_expansion_config()

        self.assertFalse(settings["enabled"])

    def test_02_invalid_boolean_configuration(self):

        with self.assertRaises(ValueError):
            validate_expansion_config({
                "enabled": "true"
            })

    def test_03_invalid_negative_limit(self):

        with self.assertRaises(ValueError):
            validate_expansion_config({
                "max_additional_chunks": -1
            })

    def test_04_invalid_noninteger_limit(self):

        with self.assertRaises(ValueError):
            validate_expansion_config({
                "max_tables": 1.5
            })

    def test_05_chunk_identity(self):

        self.assertEqual(
            chunk_identity(self.part1),
            ("documento_a.pdf", "table-a-part-1"),
        )

    def test_06_table_identity(self):

        self.assertEqual(
            table_identity(self.part1),
            ("documento_a.pdf", "#/tables/3"),
        )

        self.assertIsNone(
            table_identity(self.narrative)
        )

    def test_07_table_part(self):

        self.assertEqual(
            table_part(self.part2),
            2,
        )

    def test_08_similarity_validation(self):

        self.assertTrue(
            valid_similarity(self.part1)
        )

        for invalid_score in (
            float("nan"),
            float("inf"),
            1.5,
            -1.5,
            None,
        ):

            invalid = deepcopy(self.part1)
            invalid["score"] = invalid_score

            self.assertFalse(
                valid_similarity(invalid)
            )

    def test_09_extract_existing_header(self):

        self.assertEqual(
            extract_header(self.part1["text"]),
            (HEADER, SEPARATOR),
        )

        self.assertIsNone(
            extract_header(self.part2["text"])
        )

    def test_10_restore_missing_header(self):

        result = restore_header(
            self.part2,
            (HEADER, SEPARATOR),
        )

        self.assertIn(
            HEADER,
            result["text"],
        )

        self.assertTrue(
            result["metadata"]["header_restored"]
        )

        self.assertIn(
            "| Education | 0.97 [0.97-0.98] | < .0001 |",
            result["text"],
        )

    def test_11_reject_incompatible_header(self):

        incompatible = deepcopy(self.part2)

        incompatible["text"] = "| Age | 0.66 |"

        result = restore_header(
            incompatible,
            (HEADER, SEPARATOR),
        )

        self.assertEqual(
            result["text"],
            incompatible["text"],
        )

        self.assertNotIn(
            "header_restored",
            result["metadata"],
        )

    def test_12_detect_notes_fragment(self):

        self.assertTrue(
            is_notes_fragment(self.part4)
        )

        self.assertFalse(
            is_notes_fragment(self.part2)
        )

        self.assertFalse(
            is_notes_fragment(self.narrative)
        )

    def test_13_expand_missing_table_parts(self):

        result = self.expand()

        self.assertEqual(
            len(result),
            5,
        )

        self.assertIn(
            "table-a-part-2",
            self.ids(result),
        )

        self.assertIn(
            "table-a-part-4",
            self.ids(result),
        )

    def test_14_preserve_initial_retrieval_order(self):

        result = self.expand()

        self.assertEqual(
            self.ids(result)[:3],
            self.ids(self.retrieved),
        )

    def test_15_no_duplicate_chunks(self):

        retrieved = [
            *self.retrieved,
            self.part1,
        ]

        result = self.expand(
            retrieved=retrieved
        )

        identities = self.ids(result)

        self.assertEqual(
            len(identities),
            len(set(identities)),
        )

    def test_16_document_isolation(self):

        foreign = make_chunk(
            "foreign-part-2",
            part=2,
            source="documento_b.pdf",
            score=0.95,
        )

        result = self.expand(
            corpus=[
                *self.corpus,
                foreign,
            ]
        )

        self.assertNotIn(
            "foreign-part-2",
            self.ids(result),
        )

    def test_17_table_isolation(self):

        foreign = make_chunk(
            "different-table",
            part=2,
            element_id="#/tables/8",
            score=0.95,
        )

        result = self.expand(
            corpus=[
                *self.corpus,
                foreign,
            ]
        )

        self.assertNotIn(
            "different-table",
            self.ids(result),
        )

    def test_18_limit_additional_chunks(self):

        result = self.expand(
            max_additional_chunks=1
        )

        self.assertEqual(
            len(result),
            len(self.retrieved) + 1,
        )

        self.assertIn(
            "table-a-part-2",
            self.ids(result),
        )

        self.assertNotIn(
            "table-a-part-4",
            self.ids(result),
        )

    def test_19_limit_number_of_tables(self):

        second_anchor = make_chunk(
            "table-b-part-1",
            element_id="#/tables/8",
            score=0.81,
        )

        second_part = make_chunk(
            "table-b-part-2",
            part=2,
            element_id="#/tables/8",
            score=0.78,
        )

        result = self.expand(
            retrieved=[
                *self.retrieved,
                second_anchor,
            ],
            corpus=[
                *self.corpus,
                second_anchor,
                second_part,
            ],
            max_tables=1,
        )

        self.assertIn(
            "table-b-part-1",
            self.ids(result),
        )

        self.assertNotIn(
            "table-b-part-2",
            self.ids(result),
        )

    def test_20_exclude_notes_when_disabled(self):

        result = self.expand(
            include_notes=False
        )

        self.assertIn(
            "table-a-part-2",
            self.ids(result),
        )

        self.assertNotIn(
            "table-a-part-4",
            self.ids(result),
        )

    def test_21_preserve_real_similarity(self):

        result = self.expand()

        expanded = self.get_chunk(
            result,
            "table-a-part-2",
        )

        self.assertEqual(
            expanded["score"],
            self.part2["score"],
        )

        self.assertNotEqual(
            expanded["score"],
            self.part1["score"],
        )

    def test_22_retrieval_traceability(self):

        result = self.expand()

        original = self.get_chunk(
            result,
            "table-a-part-1",
        )

        expanded = self.get_chunk(
            result,
            "table-a-part-2",
        )

        self.assertEqual(
            original["metadata"]["retrieval_method"],
            "vector",
        )

        self.assertEqual(
            expanded["metadata"]["retrieval_method"],
            "table_expansion",
        )

        self.assertEqual(
            expanded["metadata"]["expansion_anchor_id"],
            "table-a-part-1",
        )

        self.assertTrue(
            expanded["metadata"]["header_restored"]
        )

    def test_23_original_corpus_not_modified(self):

        corpus_before = deepcopy(self.corpus)
        retrieved_before = deepcopy(self.retrieved)

        self.expand()

        self.assertEqual(
            self.corpus,
            corpus_before,
        )

        self.assertEqual(
            self.retrieved,
            retrieved_before,
        )

    def test_24_disabled_expansion_preserves_results(self):

        result = self.expand(
            enabled=False
        )

        self.assertEqual(
            result,
            self.retrieved,
        )

        self.assertIsNot(
            result,
            self.retrieved,
        )


if __name__ == "__main__":
    unittest.main()
