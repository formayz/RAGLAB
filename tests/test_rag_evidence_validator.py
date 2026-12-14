
"""Pruebas del validador de evidencia numérica del agente PPA."""

import unittest
from decimal import Decimal

from api.rag_evidence_validator import (
    normalize_number,
    extract_numbers,
    split_claims,
    build_evidence_map,
    validate_numeric_evidence,
)


def make_chunks():
    """Fragmentos simulados para pruebas controladas."""

    return [
        {
            "text": "The study evaluated demographic factors."
        },
        {
            "text": "Male farmers: estimate 1.15, p < .0001."
        },
        {
            "text": "Age increased by 5 years. Estimate 0.66."
        },
        {
            "text": "The dependent variable decreased by 34%."
        },
        {
            "text": "The estimated coefficient was -0.25."
        },
    ]


class RagEvidenceValidatorTests(unittest.TestCase):

    def setUp(self):
        self.chunks = make_chunks()

    def test_decimal_normalization(self):
        self.assertEqual(
            normalize_number("1,15"),
            normalize_number("1.15"),
        )

    def test_negative_number_normalization(self):
        self.assertEqual(
            normalize_number("−0,25"),
            Decimal("-0.25"),
        )

    def test_extract_numbers_excludes_citations(self):
        values = extract_numbers(
            "La estimación fue 1,15 [F2]."
        )

        self.assertEqual(values, ["1,15"])

    def test_extract_percentage(self):
        values = extract_numbers(
            "La reducción fue del 34% [F4]."
        )

        self.assertEqual(values, ["34"])

    def test_evidence_map_preserves_order(self):
        evidence = build_evidence_map(self.chunks)

        self.assertEqual(
            evidence["F2"],
            self.chunks[1]["text"],
        )

    def test_correct_numeric_citation(self):
        answer = (
            "La estimación fue 1,15 [F2]. "
            "Fuentes usadas: [F2]"
        )

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

        self.assertEqual(
            result.findings[0].matching_ids,
            ["F2"],
        )

    def test_incorrect_numeric_citation(self):
        answer = (
            "La estimación fue 1,15 [F1]. "
            "Fuentes usadas: [F1]"
        )

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

        self.assertEqual(
            result.findings[0].status,
            "numeric_not_found",
        )

    def test_invented_numeric_value(self):
        answer = "La estimación fue 9,87 [F2]."

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

    def test_uncited_numeric_claim(self):
        answer = "La estimación fue 1,15."

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.findings[0].status,
            "uncited_numeric_value",
        )

    def test_negative_numeric_match(self):
        answer = "El coeficiente fue −0,25 [F5]."

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_percentage_match(self):
        answer = "La reducción fue del 34% [F4]."

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_derived_percentage_requires_review(self):
        answer = "La reducción fue del 34% [F3]."

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

    def test_alternative_citation_format(self):
        answer = "La estimación fue 1,15 【F2】."

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_multiple_numeric_values(self):
        answer = (
            "Por cada 5 años adicionales, "
            "la estimación fue 0,66 [F3]."
        )

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

        self.assertEqual(len(result.findings), 2)

    def test_no_numeric_claims(self):
        answer = (
            "El estudio evaluó factores "
            "demográficos [F1]."
        )

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "no_numeric_claims",
        )

    def test_source_list_is_not_a_claim(self):
        answer = (
            "Existe evidencia [F1].\n"
            "Fuentes usadas: [F1]"
        )

        claims = split_claims(answer)

        self.assertEqual(len(claims), 1)
        self.assertNotIn("Fuentes usadas", claims[0])

    def test_semantic_verification_is_not_assumed(self):
        answer = "La estimación fue 1,15 [F2]."

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertFalse(result.semantic_verified)

    def test_mixed_numeric_evidence(self):
        answer = (
            "La estimación fue 1,15 [F2].\n"
            "La reducción fue del 99% [F4]."
        )

        result = validate_numeric_evidence(
            answer, self.chunks
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

        self.assertEqual(
            result.findings[0].status,
            "numeric_match",
        )

        self.assertEqual(
            result.findings[1].status,
            "numeric_not_found",
        )


if __name__ == "__main__":
    unittest.main()
