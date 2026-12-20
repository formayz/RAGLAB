"""Pruebas unitarias de recuperacion inferencial complementaria."""

import unittest
from copy import deepcopy

from api.rag_inferential_retrieval import (
    validate_inferential_config,
    is_inferential_header,
    inferential_header,
    complete_table_group,
    rank_inferential_tables,
    supplement_inferential_context,
)

HEADER = "| Covariates | OR (95% IC) | p-value |"
SEPARATOR = "|---|---|---|"


def make_chunk(
    chunk_id,
    part=1,
    total=3,
    score=0.80,
    source="documento_a.pdf",
    element_id="#/tables/1",
    element_type="table",
    text=None,
):
    if text is None:
        text = (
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
            "table_parts": total,
            "page": 8,
            "page_label": "9",
        },
    }


class TestInferentialRetrieval(unittest.TestCase):

    def setUp(self):
        self.part1 = make_chunk("a1", part=1, score=0.83)

        self.part2 = make_chunk(
            "a2", part=2, score=0.79,
            text="| Age | 0.66 [0.47-0.95] | .025 |",
        )

        self.part3 = make_chunk(
            "a3", part=3, score=0.75,
            text="a Notes about the regression model.",
        )

        self.narrative = make_chunk(
            "n1",
            element_type="narrative",
            element_id="#/texts/1",
            score=0.90,
            text="Demographic characteristics of farmers.",
        )

        self.descriptive = make_chunk(
            "d1", total=1,
            element_id="#/tables/2",
            score=0.95,
            text=(
                "| Variable | Median | Frequency |\n"
                "|---|---|---|\n"
                "| Age | 55 | 20 |"
            ),
        )

        self.second_table = make_chunk(
            "b1", total=1,
            element_id="#/tables/3",
            score=0.78,
        )

        self.group = [self.part1, self.part2, self.part3]

        self.corpus = [
            self.narrative,
            self.descriptive,
            *self.group,
            self.second_table,
        ]

        self.retrieved = [self.narrative, self.descriptive]

        self.config = {
            "enabled": True,
            "max_tables": 1,
            "max_additional_chunks": 8,
        }

        self.expansion = {
            "enabled": True,
            "max_tables": 2,
            "max_additional_chunks": 8,
            "include_all_parts": True,
            "preserve_headers": True,
            "include_notes": True,
            "deduplicate": True,
        }

    def supplement(
        self, retrieved=None, corpus=None,
        expansion=None, **overrides,
    ):
        return supplement_inferential_context(
            self.retrieved if retrieved is None else retrieved,
            self.corpus if corpus is None else corpus,
            {**self.config, **overrides},
            self.expansion if expansion is None else expansion,
        )

    def ids(self, chunks):
        return [c["metadata"]["id"] for c in chunks]

    def get_chunk(self, chunks, chunk_id):
        return next(
            c for c in chunks
            if c["metadata"]["id"] == chunk_id
        )

    def test_01_default_disabled(self):
        self.assertFalse(validate_inferential_config()["enabled"])

    def test_02_invalid_config_type(self):
        with self.assertRaises(ValueError):
            validate_inferential_config("invalid")

    def test_03_unknown_config_key(self):
        with self.assertRaises(ValueError):
            validate_inferential_config({"unknown": True})

    def test_04_invalid_enabled(self):
        with self.assertRaises(ValueError):
            validate_inferential_config({"enabled": 1})

    def test_05_invalid_limits(self):
        for field in ("max_tables", "max_additional_chunks"):
            for value in (-1, 1.5, True, "8"):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        validate_inferential_config({field: value})

    def test_06_inferential_header(self):
        self.assertTrue(is_inferential_header(HEADER))

    def test_07_descriptive_header_rejected(self):
        self.assertFalse(is_inferential_header(
            "| Variable | Median | Frequency |"
        ))

    def test_08_missing_statistical_component(self):
        for header in (
            "| Variable | OR | p-value |",
            "| Variable | OR (95% CI) |",
            "| Variable | 95% CI | p-value |",
        ):
            with self.subTest(header=header):
                self.assertFalse(is_inferential_header(header))

    def test_09_statistical_aliases(self):
        for header in (
            "| Variable | RR (95% CI) | p-value |",
            "| Variable | IRR (95% CI) | p-value |",
            "| Variable | HR (95% IC) | valor p |",
        ):
            with self.subTest(header=header):
                self.assertTrue(is_inferential_header(header))

    def test_10_find_group_header(self):
        self.assertEqual(
            inferential_header(self.group),
            (HEADER, SEPARATOR),
        )

    def test_11_complete_group(self):
        self.assertTrue(complete_table_group(self.group))

    def test_12_incomplete_group(self):
        self.assertFalse(complete_table_group(self.group[:2]))

    def test_13_duplicate_identity(self):
        self.assertFalse(complete_table_group([
            self.part1, self.part1, self.part3,
        ]))

    def test_14_duplicate_part_number(self):
        duplicate = deepcopy(self.part2)
        duplicate["metadata"]["table_part"] = 1
        self.assertFalse(complete_table_group([
            self.part1, duplicate, self.part3,
        ]))

    def test_15_inconsistent_total(self):
        group = deepcopy(self.group)
        group[1]["metadata"]["table_parts"] = 4
        self.assertFalse(complete_table_group(group))

    def test_16_invalid_similarity(self):
        group = deepcopy(self.group)
        group[1]["score"] = float("nan")
        self.assertFalse(complete_table_group(group))

    def test_17_document_isolation(self):
        group = deepcopy(self.group)
        group[1]["metadata"]["source"] = "other.pdf"
        self.assertFalse(complete_table_group(group))

    def test_18_rank_inferential_groups(self):
        ranked = rank_inferential_tables(self.corpus)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(self.ids(ranked[0]), ["a1", "a2", "a3"])

    def test_19_disabled_supplement(self):
        result = self.supplement(enabled=False)
        self.assertEqual(result, self.retrieved)
        self.assertIsNot(result, self.retrieved)

    def test_20_disabled_expansion(self):
        result = self.supplement(
            expansion={**self.expansion, "enabled": False}
        )
        self.assertEqual(result, self.retrieved)

    def test_21_add_complete_inferential_table(self):
        result = self.supplement()
        self.assertEqual(
            self.ids(result),
            ["n1", "d1", "a1", "a2", "a3"],
        )

    def test_22_preserve_existing_order(self):
        result = self.supplement()
        self.assertEqual(result[:2], self.retrieved)

    def test_23_complete_partial_table(self):
        result = self.supplement(
            retrieved=[*self.retrieved, self.part2]
        )
        ids = self.ids(result)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("a1", ids)
        self.assertIn("a3", ids)

    def test_24_restore_existing_partial_header(self):
        result = self.supplement(
            retrieved=[*self.retrieved, self.part2]
        )
        restored = self.get_chunk(result, "a2")
        self.assertIn(HEADER, restored["text"])
        self.assertTrue(restored["metadata"]["header_restored"])

    def test_25_preserve_existing_traceability(self):
        existing = deepcopy(self.part2)
        existing["metadata"]["retrieval_method"] = "vector"

        result = self.supplement(
            retrieved=[*self.retrieved, existing]
        )

        restored = self.get_chunk(result, "a2")

        self.assertEqual(
            restored["metadata"]["retrieval_method"], "vector"
        )
        self.assertEqual(restored["score"], existing["score"])

    def test_26_limit_additional_chunks(self):
        result = self.supplement(max_additional_chunks=2)
        self.assertEqual(result, self.retrieved)

    def test_27_limit_number_of_tables(self):
        result = self.supplement(max_tables=1)
        self.assertNotIn("b1", self.ids(result))

        result = self.supplement(max_tables=2)
        self.assertIn("b1", self.ids(result))

    def test_28_preserve_expansion_traceability(self):
        result = self.supplement()
        expanded = self.get_chunk(result, "a2")

        self.assertEqual(
            expanded["metadata"]["retrieval_method"],
            "table_expansion",
        )
        self.assertEqual(
            expanded["metadata"]["expansion_anchor_id"], "a1"
        )
        self.assertEqual(expanded["score"], self.part2["score"])

    def test_29_reject_incomplete_expansion(self):
        result = self.supplement(
            expansion={**self.expansion, "include_notes": False}
        )
        self.assertEqual(result, self.retrieved)

    def test_30_original_inputs_not_modified(self):
        before = deepcopy(self.corpus)
        retrieved_before = deepcopy(self.retrieved)
        config_before = deepcopy(self.config)
        expansion_before = deepcopy(self.expansion)

        self.supplement()

        self.assertEqual(self.corpus, before)
        self.assertEqual(self.retrieved, retrieved_before)
        self.assertEqual(self.config, config_before)
        self.assertEqual(self.expansion, expansion_before)



    def test_31_new_anchor_traceability(self):
        result = self.supplement()
        anchor = self.get_chunk(result, "a1")
        self.assertEqual(
            anchor["metadata"]["retrieval_method"],
            "inferential_retrieval",
        )
        self.assertNotIn(
            "expansion_anchor_id", anchor["metadata"]
        )
        self.assertEqual(anchor["score"], self.part1["score"])

    def test_32_existing_anchor_preserves_method(self):
        anchor = deepcopy(self.part1)
        anchor["metadata"]["retrieval_method"] = "vector"
        result = self.supplement(
            retrieved=[*self.retrieved, anchor]
        )
        self.assertEqual(
            self.get_chunk(result, "a1")["metadata"]["retrieval_method"],
            "vector",
        )

    def test_33_conflicting_part_identity(self):
        conflict = deepcopy(self.part2)
        conflict["metadata"]["id"] = "conflicting-id"
        retrieved = [*self.retrieved, conflict]
        result = self.supplement(retrieved=retrieved)
        self.assertEqual(result, retrieved)

    def test_34_conflicting_part_number(self):
        conflict = deepcopy(self.part2)
        conflict["metadata"]["table_part"] = 1
        retrieved = [*self.retrieved, conflict]
        result = self.supplement(retrieved=retrieved)
        self.assertEqual(result, retrieved)

    def test_35_duplicate_existing_fragment(self):
        retrieved = [
            *self.retrieved, self.part1, self.part1
        ]
        result = self.supplement(retrieved=retrieved)
        self.assertEqual(result, retrieved)

    def test_36_identity_collision_other_table(self):
        conflict = deepcopy(self.part1)
        conflict["metadata"]["element_id"] = "#/tables/99"
        retrieved = [*self.retrieved, conflict]
        result = self.supplement(retrieved=retrieved)
        self.assertEqual(result, retrieved)

    def test_37_missing_chunk_identity(self):
        for field in ("id", "source"):
            with self.subTest(field=field):
                group = deepcopy(self.group)
                group[1]["metadata"].pop(field)
                self.assertFalse(complete_table_group(group))

    def test_38_no_inferential_tables(self):
        result = self.supplement(
            corpus=[self.narrative, self.descriptive]
        )
        self.assertEqual(result, self.retrieved)

    def test_39_already_complete_table(self):
        retrieved = [*self.retrieved, *self.group]
        result = self.supplement(retrieved=retrieved)
        self.assertEqual(self.ids(result), self.ids(retrieved))

    def test_40_zero_table_limit(self):
        result = self.supplement(max_tables=0)
        self.assertEqual(result, self.retrieved)

    def test_41_zero_additional_limit(self):
        result = self.supplement(max_additional_chunks=0)
        self.assertEqual(result, self.retrieved)

    def test_42_stable_ranking_with_equal_scores(self):
        second = deepcopy(self.second_table)
        second["score"] = self.part1["score"]

        ranked = rank_inferential_tables([
            second, *self.group
        ])

        self.assertEqual(self.ids(ranked[0]), ["b1"])
        self.assertEqual(
            self.ids(ranked[1]), ["a1", "a2", "a3"]
        )


if __name__ == "__main__":
    unittest.main()
