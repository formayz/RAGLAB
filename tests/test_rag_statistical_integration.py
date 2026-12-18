import unittest

from decimal import Decimal

from api.rag_evidence_validator import (
    extract_numbers,
    normalize_number,
    validate_numeric_evidence,
)


TABLE = (
    "| Covariates | OR (95% IC) | p-value |\n"
    "| --- | --- | --- |\n"
    "| Sex (Male vs Female) | "
    "1.15 [1.08-1.22] | < .0001 |\n"
    "| Age (by 5 years) | "
    "0.66 [0.47-0.95] | .025 |\n"
    "| Educational level | "
    "0.97 [0.97-0.98] | < .0001 |"
)


class StatisticalIntegrationTests(unittest.TestCase):

    def validate(self, claim, *sources):

        chunks = [
            {"text": source}
            for source in sources
        ]

        return validate_numeric_evidence(
            claim,
            chunks,
        )

    def statuses(self, result):

        return {
            finding.status
            for finding in result.findings
        }

    def test_scientific_number_extraction(self):

        values = extract_numbers(
            "p < 1e-4 [F1]"
        )

        self.assertEqual(values, ["1e-4"])

        self.assertEqual(
            normalize_number(values[0]),
            Decimal("0.0001"),
        )

    def test_p_value_match(self):

        result = self.validate(
            "p < 0.0001 [F1].",
            "p < .0001",
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_p_operator_mismatch(self):

        result = self.validate(
            "p = 0.0001 [F1].",
            "p < .0001",
        )

        self.assertIn(
            "operator_mismatch",
            self.statuses(result),
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

    def test_scientific_p_equivalence(self):

        result = self.validate(
            "p < 1e-4 [F1].",
            "p < .0001",
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_measure_match(self):

        result = self.validate(
            "OR = 1.15 [F1].",
            "OR = 1.15",
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_measure_mismatch(self):

        result = self.validate(
            "RR = 1.15 [F1].",
            "OR = 1.15",
        )

        self.assertIn(
            "statistical_measure_mismatch",
            self.statuses(result),
        )

    def test_adjusted_measure_mismatch(self):

        result = self.validate(
            "aOR = 1.15 [F1].",
            "OR = 1.15",
        )

        self.assertIn(
            "statistical_measure_mismatch",
            self.statuses(result),
        )

    def test_confidence_interval_match(self):

        result = self.validate(
            "IC 95%: 1.08-1.22 [F1].",
            "95% CI: 1.08-1.22",
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_confidence_interval_mismatch(self):

        result = self.validate(
            "IC 95%: 1.08-1.35 [F1].",
            "95% CI: 1.08-1.22",
        )

        self.assertIn(
            "confidence_interval_mismatch",
            self.statuses(result),
        )

    def test_unit_match(self):

        result = self.validate(
            "5 años [F1].",
            "5 years",
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_unit_mismatch(self):

        result = self.validate(
            "5 meses [F1].",
            "5 years",
        )

        self.assertIn(
            "unit_mismatch",
            self.statuses(result),
        )

    def test_effect_direction_match(self):

        result = self.validate(
            "Reduccion del 34% [F1].",
            "Decreased by 34%",
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_effect_direction_mismatch(self):

        result = self.validate(
            "Aumento del 34% [F1].",
            "Decreased by 34%",
        )

        self.assertIn(
            "effect_direction_mismatch",
            self.statuses(result),
        )

    def test_table_complete_row(self):

        result = self.validate(
            "Sexo: OR = 1.15; "
            "IC 95%: 1.08-1.22; "
            "p < .0001 [F1].",
            TABLE,
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_table_age_row(self):

        result = self.validate(
            "Edad: OR = 0.66; "
            "IC 95%: 0.47-0.95; "
            "p = .025 [F1].",
            TABLE,
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_table_education_row(self):

        result = self.validate(
            "Nivel educativo: OR = 0.97; "
            "IC 95%: 0.97-0.98; "
            "p < .0001 [F1].",
            TABLE,
        )

        self.assertEqual(
            result.status,
            "numeric_matches_found",
        )

    def test_cross_row_combination_rejected(self):

        result = self.validate(
            "OR = 1.15; "
            "IC 95%: 0.47-0.95; "
            "p = .025 [F1].",
            TABLE,
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

    def test_ambiguous_table_p_value(self):

        result = self.validate(
            "p < .0001 [F1].",
            TABLE,
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

    def test_conflicting_cited_sources(self):

        result = self.validate(
            "OR = 1.15 [F1] [F2].",
            "OR = 1.15",
            "RR = 1.15",
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

    def test_semantic_verification_remains_false(self):

        result = self.validate(
            "OR = 1.15 [F1].",
            "OR = 1.15",
        )

        self.assertFalse(
            result.semantic_verified
        )


if __name__ == "__main__":
    unittest.main()
