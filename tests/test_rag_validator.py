
"""Pruebas del validador estructural independiente del agente PPA."""

import unittest

from api.rag_validator import (
    ABSTENTION_MESSAGE,
    normalize_citations,
    validate_structure,
)


def make_sources():
    return [
        {
            "id": f"F{i}",
            "document": "PPA_COMPLEJO.pdf",
            "page": str(i),
            "similarity": 0.90 - i / 100,
        }
        for i in range(1, 11)
    ]


class RagValidatorTests(unittest.TestCase):

    def setUp(self):
        self.sources = make_sources()

    def test_valid_citations(self):
        answer = (
            "La evidencia indica una asociación [F2]. "
            "Fuentes usadas: [F2]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "structurally_valid")
        self.assertFalse(result.abstained)
        self.assertEqual(
            [s["id"] for s in result.sources_cited],
            ["F2"],
        )

    def test_alternative_citation_format(self):
        answer = "Existe evidencia 【F7】."

        self.assertEqual(
            normalize_citations(answer),
            "Existe evidencia [F7].",
        )

    def test_normalized_response(self):
        answer = (
            "Existe una asociación 【F7】. "
            "Fuentes usadas: [F7]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "structurally_valid")
        self.assertIn("[F7]", result.answer)
        self.assertNotIn("【F7】", result.answer)
        self.assertTrue(result.warnings)

    def test_unknown_citation(self):
        answer = (
            "Afirmación no sustentada [F99]. "
            "Fuentes usadas: [F99]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "invalid")
        self.assertEqual(result.sources_cited, [])
        self.assertTrue(result.errors)

    def test_unknown_alternative_citation(self):
        answer = (
            "Afirmación no sustentada 【F99】. "
            "Fuentes usadas: [F99]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "invalid")

    def test_missing_body_citations(self):
        answer = (
            "Existe una asociación epidemiológica. "
            "Fuentes usadas: [F2]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "invalid")

    def test_mismatched_source_list(self):
        answer = (
            "Existe evidencia [F2]. "
            "Fuentes usadas: [F7]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "invalid")
        self.assertTrue(result.errors)

    def test_missing_source_list(self):
        answer = "Existe evidencia [F2]."

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "structurally_valid")
        self.assertTrue(result.warnings)

    def test_full_abstention(self):
        answer = (
            ABSTENTION_MESSAGE
            + "\n\nFuentes usadas: []"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "abstained")
        self.assertTrue(result.abstained)
        self.assertEqual(result.sources_cited, [])

    def test_abstention_with_incorrect_sources(self):
        answer = (
            ABSTENTION_MESSAGE
            + "\n\nFuentes usadas: [F2]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "invalid")
        self.assertTrue(result.abstained)
        self.assertEqual(result.sources_cited, [])

    def test_partial_evidence_is_preserved(self):
        answer = (
            "El sexo masculino estuvo asociado "
            "con el resultado estudiado [F7]. "
            + ABSTENTION_MESSAGE
            + "\n\nFuentes usadas: [F7]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "structurally_valid")
        self.assertFalse(result.abstained)
        self.assertIn("[F7]", result.answer)
        self.assertTrue(result.warnings)

    def test_empty_answer(self):
        result = validate_structure("", self.sources)

        self.assertEqual(result.status, "invalid")
        self.assertTrue(result.errors)

    def test_invalid_answer_preserved_for_audit(self):
        answer = "Afirmación incorrecta [F99]."

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "invalid")
        self.assertEqual(result.answer, answer)

    def test_semantic_validation_is_not_assumed(self):
        answer = (
            "Existe una asociación [F2]. "
            "Fuentes usadas: [F2]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "structurally_valid")
        self.assertFalse(result.semantic_verified)

    def test_multiple_valid_citations(self):
        answer = (
            "Primera asociación [F2]. "
            "Segunda asociación [F7]. "
            "Tercera asociación [F10]. "
            "Fuentes usadas: [F2], [F7], [F10]"
        )

        result = validate_structure(answer, self.sources)

        self.assertEqual(result.status, "structurally_valid")
        self.assertEqual(
            [s["id"] for s in result.sources_cited],
            ["F2", "F7", "F10"],
        )




    # Pruebas adicionales de encabezados y seguridad.

    def test_footer_utilizadas(self):
        answer = (
            "Existe evidencia [F2].\n\n"
            "Fuentes utilizadas: [F2]"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "structurally_valid")
        self.assertIn("Fuentes usadas:", result.answer)

    def test_footer_consultadas(self):
        answer = (
            "Existe evidencia [F2].\n\n"
            "Fuentes consultadas: [F2]"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "structurally_valid")
        self.assertIn("Fuentes usadas:", result.answer)

    def test_footer_citadas(self):
        answer = (
            "Existe evidencia [F2].\n\n"
            "Fuentes citadas: [F2]"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "structurally_valid")
        self.assertIn("Fuentes usadas:", result.answer)

    def test_footer_empleadas(self):
        answer = (
            "Existe evidencia [F2].\n\n"
            "Fuentes empleadas: [F2]"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "structurally_valid")
        self.assertIn("Fuentes usadas:", result.answer)

    def test_footer_markdown_bold(self):
        for header in (
            "**Fuentes utilizadas:**",
            "**Fuentes utilizadas**:",
        ):
            with self.subTest(header=header):
                answer = (
                    "Existe evidencia [F2].\n\n"
                    + header + " [F2]"
                )
                result = validate_structure(
                    answer, self.sources
                )
                self.assertEqual(
                    result.status, "structurally_valid"
                )
                self.assertNotIn("**", result.answer)
                self.assertIn(
                    "Fuentes usadas:", result.answer
                )

    def test_footer_uppercase(self):
        answer = (
            "Existe evidencia [F2].\n\n"
            "FUENTES UTILIZADAS: [F2]"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "structurally_valid")
        self.assertIn("Fuentes usadas:", result.answer)

    def test_footer_extra_spaces(self):
        answer = (
            "Existe evidencia [F2].\n\n"
            "Fuentes   utilizadas  : [F2]"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "structurally_valid")
        self.assertIn("Fuentes usadas:", result.answer)

    def test_multiple_different_footers(self):
        answer = (
            "Existe evidencia [F2].\n\n"
            "Fuentes usadas: [F2]\n\n"
            "Fuentes utilizadas: [F2]"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "invalid")
        self.assertTrue(result.errors)

    def test_abstention_alternative_footer(self):
        answer = (
            ABSTENTION_MESSAGE
            + "\n\nFuentes utilizadas: []"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "abstained")
        self.assertTrue(result.abstained)
        self.assertEqual(result.sources_cited, [])

    def test_abstention_footer_with_extra_text(self):
        answer = (
            ABSTENTION_MESSAGE
            + "\n\nFuentes utilizadas: informacion externa"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "invalid")
        self.assertTrue(result.errors)

    def test_unknown_reference_alternative_footer(self):
        answer = (
            "Existe evidencia [F2].\n\n"
            "Fuentes utilizadas: [F2], [F99]"
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "invalid")
        self.assertTrue(result.errors)

    def test_footer_expression_inside_sentence(self):
        answer = (
            "El estudio describe las fuentes utilizadas: "
            "registros epidemiologicos [F2]."
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "structurally_valid")
        self.assertEqual(result.answer, answer)
        self.assertTrue(
            any(
                "listado final" in warning
                for warning in result.warnings
            )
        )

    def test_footer_invalid_extra_content(self):
        answer = (
            "Existe evidencia [F2].\n\n"
            "Fuentes utilizadas: [F2], informacion externa."
        )
        result = validate_structure(answer, self.sources)
        self.assertEqual(result.status, "invalid")
        self.assertTrue(result.errors)

    def test_footer_scientific_content_preserved(self):
        from api.rag_validator import split_answer_and_sources

        body = (
            "La estimacion fue 1.15 "
            "(IC 95 %: 1.08-1.22; p < 0.0001) [F2]."
        )
        answer = body + "\n\nFuentes utilizadas: [F2]"
        result = validate_structure(answer, self.sources)
        validated_body, _ = split_answer_and_sources(
            result.answer
        )
        self.assertEqual(result.status, "structurally_valid")
        self.assertEqual(validated_body, body)
        self.assertFalse(result.semantic_verified)

    def test_footer_normalization_idempotent(self):
        from api.rag_validator import normalize_source_footer

        answer = (
            "Existe evidencia [F2].\n\n"
            "**FUENTES UTILIZADAS:** [F2]"
        )
        first = normalize_source_footer(answer)
        second = normalize_source_footer(first)
        self.assertEqual(first, second)
        self.assertIn("Fuentes usadas:", first)


if __name__ == "__main__":
    unittest.main()
