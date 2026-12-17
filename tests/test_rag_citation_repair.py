
"""Pruebas unitarias del reparador formal de citas RAG PPA."""

import unittest

from unittest.mock import patch

from api.rag_citation_repair import repair_citations

from api.rag_validator import (
    ABSTENTION_MESSAGE,
    split_answer_and_sources,
    validate_structure,
)


class TestCitationRepair(unittest.TestCase):

    def setUp(self):

        self.sources = [
            {
                "id": "F1",
                "document": "PPA_PRUEBA.pdf",
                "page": "8",
                "similarity": 0.85,
            },
            {
                "id": "F2",
                "document": "PPA_PRUEBA.pdf",
                "page": "9",
                "similarity": 0.82,
            },
            {
                "id": "F3",
                "document": "PPA_PRUEBA.pdf",
                "page": "10",
                "similarity": 0.79,
            },
        ]

    # 01. Respuesta correctamente citada.

    def test_valid_answer_unchanged(self):

        answer = (
            "El estudio identificó factores asociados [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "not_required")
        self.assertEqual(result.answer, answer)
        self.assertFalse(result.repaired)
        self.assertEqual(result.final_ids, ["F1"])

    # 02. Normalización de citas individuales alternativas.

    def test_alternative_citations(self):

        answer = (
            "Se identificaron factores asociados 【F1】."
            "\n\nFuentes usadas: 【F1】"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "repaired")
        self.assertIn("[F1]", result.answer)
        self.assertNotIn("【F1】", result.answer)
        self.assertTrue(result.repaired)

    # 03. Citas agrupadas con comas.

    def test_grouped_citations_comma(self):

        answer = (
            "Se identificaron asociaciones [F1, F2]."
            "\n\nFuentes usadas: [F1, F2]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "repaired")
        self.assertIn("[F1], [F2]", result.answer)
        self.assertEqual(result.final_ids, ["F1", "F2"])

    # 04. Citas agrupadas con punto y coma.

    def test_grouped_citations_semicolon(self):

        answer = (
            "Se identificaron asociaciones [F1; F2]."
            "\n\nFuentes usadas: [F1]; [F2]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "repaired")
        self.assertEqual(result.final_ids, ["F1", "F2"])

    # 05. Citas agrupadas con corchetes alternativos.

    def test_grouped_alternative_citations(self):

        answer = (
            "Se identificaron asociaciones 【F1, F2】."
            "\n\nFuentes usadas: 【F1, F2】"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "repaired")
        self.assertEqual(result.final_ids, ["F1", "F2"])

    # 06. Fuente omitida en el listado final.

    def test_missing_footer_reference(self):

        answer = (
            "Se identificaron asociaciones [F1], [F2]."
            "\n\nFuentes usadas: [F1]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "repaired")
        self.assertTrue(
            result.answer.endswith(
                "Fuentes usadas: [F1], [F2]"
            )
        )

    # 07. Fuente adicional no citada en el contenido.

    def test_extra_footer_reference(self):

        answer = (
            "Se identificaron asociaciones [F1]."
            "\n\nFuentes usadas: [F1], [F2]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "repaired")
        self.assertEqual(result.final_ids, ["F1"])
        self.assertTrue(
            result.answer.endswith("Fuentes usadas: [F1]")
        )

    # 08. Referencia desconocida en el cuerpo.

    def test_unknown_body_reference(self):

        answer = (
            "Se identificaron asociaciones [F99]."
            "\n\nFuentes usadas: [F99]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.errors)
        self.assertFalse(result.repaired)

    # 09. Referencia desconocida en el listado final.

    def test_unknown_footer_reference(self):

        answer = (
            "Se identificaron asociaciones [F1]."
            "\n\nFuentes usadas: [F1], [F99]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.errors)

    # 10. Rangos ambiguos de referencias.

    def test_ambiguous_reference_range(self):

        answer = (
            "Se identificaron asociaciones [F1-F3]."
            "\n\nFuentes usadas: [F1], [F2], [F3]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.errors)

    # 11. Referencias sin delimitadores.

    def test_bare_reference(self):

        answer = (
            "Se identificaron asociaciones F1."
            "\n\nFuentes usadas: [F1]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "blocked")

    # 12. Respuesta sin citas en el contenido.

    def test_answer_without_body_citations(self):

        answer = (
            "Se identificaron asociaciones."
            "\n\nFuentes usadas: [F1]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "blocked")
        self.assertFalse(result.repaired)

    # 13. Abstención total correcta.

    def test_valid_abstention(self):

        answer = (
            ABSTENTION_MESSAGE
            + "\n\nFuentes usadas: []"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "not_required")
        self.assertEqual(result.answer, answer)
        self.assertFalse(result.repaired)
        self.assertEqual(result.final_ids, [])

    # 14. Abstención total con citas indebidas.

    def test_abstention_with_citations(self):

        answer = (
            ABSTENTION_MESSAGE
            + "\n\nFuentes usadas: [F1]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.errors)

    # 15. Ausencia del listado final.

    def test_missing_footer(self):

        answer = "Se identificaron asociaciones [F1]."

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "not_required")
        self.assertTrue(result.warnings)
        self.assertNotIn("Fuentes usadas:", result.answer)

        self.assertTrue(
            any(
                "listado final" in warning
                for warning in result.warnings
            )
        )

    # 16. Preservación de afirmaciones científicas.

    def test_scientific_content_preserved(self):

        body = (
            "La razón de tasas estimada fue 1.15 "
            "(IC 95 %: 1.08-1.22; p < 0.0001) [F1]. "
            "La asociación no demuestra causalidad [F2]."
        )

        answer = body + "\n\nFuentes usadas: [F1]"

        result = repair_citations(answer, self.sources)

        repaired_body, _ = split_answer_and_sources(
            result.answer
        )

        self.assertEqual(result.status, "repaired")
        self.assertEqual(repaired_body, body)
        self.assertEqual(result.original_answer, answer)

    # 17. Respuesta vacía.

    def test_empty_answer(self):

        result = repair_citations("", self.sources)

        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.errors)

    # 18. Entrada no textual.

    def test_non_text_answer(self):

        result = repair_citations(None, self.sources)

        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.errors)

    # 19. Múltiples listados finales.

    def test_duplicate_footers(self):

        answer = (
            "Se identificaron asociaciones [F1]."
            "\n\nFuentes usadas: [F1]"
            "\n\nFuentes usadas: [F2]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "blocked")

    # 20. Texto adicional indebido en el listado final.

    def test_invalid_footer_text(self):

        answer = (
            "Se identificaron asociaciones [F1]."
            "\n\nFuentes usadas: [F1], información externa."
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.errors)

    # 21. Conservación del orden y eliminación de duplicados.

    def test_reference_order_and_duplicates(self):

        answer = (
            "Primera asociación [F2]. "
            "Segunda asociación [F1]. "
            "Tercera asociación [F2]."
            "\n\nFuentes usadas: [F3]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "repaired")
        self.assertEqual(result.final_ids, ["F2", "F1"])

        self.assertTrue(
            result.answer.endswith(
                "Fuentes usadas: [F2], [F1]"
            )
        )

    # 22. Registro auditable de la reparación.

    def test_repair_audit_information(self):

        answer = (
            "Se identificaron asociaciones [F1], [F2]."
            "\n\nFuentes usadas: [F1]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.original_answer, answer)
        self.assertEqual(result.body_ids, ["F1", "F2"])
        self.assertEqual(result.declared_ids, ["F1"])
        self.assertEqual(result.final_ids, ["F1", "F2"])
        self.assertTrue(result.actions)
        self.assertTrue(result.warnings)

    # 23. Prohibición de certificación semántica.

    def test_no_semantic_certification(self):

        answer = (
            "Se identificaron asociaciones [F1]."
            "\n\nFuentes usadas: [F2]"
        )

        result = repair_citations(answer, self.sources)

        self.assertEqual(result.status, "repaired")
        self.assertFalse(result.semantic_verified)

    # 24. Revalidación estructural posterior a la reparación.

    def test_structural_revalidation(self):

        answer = (
            "Se identificaron asociaciones [F1, F2]."
            "\n\nFuentes usadas: [F3]"
        )

        result = repair_citations(answer, self.sources)

        validation = validate_structure(
            result.answer,
            self.sources,
        )

        self.assertEqual(result.status, "repaired")
        self.assertEqual(
            validation.status,
            "structurally_valid",
        )

        self.assertFalse(validation.semantic_verified)

    # 25. Bloqueo ante alteración inesperada del contenido.

    def test_unexpected_body_modification_blocked(self):

        answer = (
            "La razón de tasas fue 1.15 [F1]."
            "\n\nFuentes usadas: [F2]"
        )

        altered_answer = (
            "La razón de tasas fue 9.99 [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        altered_validation = validate_structure(
            altered_answer,
            self.sources,
        )

        with patch(
            "api.rag_citation_repair.validate_structure",
            return_value=altered_validation,
        ):

            result = repair_citations(
                answer,
                self.sources,
            )

        self.assertEqual(result.status, "blocked")
        self.assertTrue(result.errors)
        self.assertFalse(result.repaired)


if __name__ == "__main__":

    unittest.main()
