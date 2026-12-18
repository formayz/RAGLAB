import unittest

from decimal import Decimal

from api.rag_statistical_tables import (
    split_table_cells,
    is_table_separator,
    extract_statistical_table_rows,
)


HEADER = (
    "| Covariates | OR (95% IC) | p-value |\n"
    "| --- | --- | --- |\n"
)


class StatisticalTableTests(unittest.TestCase):

    def extract(self, rows, header=HEADER):
        return extract_statistical_table_rows(
            header + rows
        )

    def test_split_cells(self):
        self.assertEqual(
            split_table_cells("| Age | 0.66 | .025 |"),
            ["Age", "0.66", ".025"],
        )

    def test_non_table_text(self):
        self.assertEqual(
            split_table_cells("Ordinary text"),
            [],
        )

    def test_table_separator(self):
        self.assertTrue(
            is_table_separator(["---", ":---:", "---:"])
        )

    def test_invalid_separator(self):
        self.assertFalse(
            is_table_separator(["---", "Age", "---"])
        )

    def test_extract_complete_row(self):
        rows = self.extract(
            "| Sex | 1.15 (1.08-1.22) | < .0001 |"
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].covariate, "Sex")
        self.assertEqual(rows[0].measure, "OR")
        self.assertEqual(rows[0].estimate, Decimal("1.15"))
        self.assertEqual(rows[0].confidence_level, Decimal("95"))
        self.assertEqual(rows[0].lower, Decimal("1.08"))
        self.assertEqual(rows[0].upper, Decimal("1.22"))
        self.assertEqual(rows[0].p_operator, "<")
        self.assertEqual(rows[0].p_value, Decimal(".0001"))

    def test_multiple_covariates(self):
        rows = self.extract(
            "| Sex | 1.15 (1.08-1.22) | < .0001 |\n"
            "| Age | 0.66 (0.47-0.95) | .025 |"
        )

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].covariate, "Sex")
        self.assertEqual(rows[1].covariate, "Age")
        self.assertEqual(rows[1].estimate, Decimal("0.66"))
        self.assertEqual(rows[1].p_value, Decimal(".025"))

    def test_preserve_original_covariate(self):
        rows = self.extract(
            "| Sex (male vs female) | "
            "1.15 (1.08-1.22) | < .0001 |"
        )

        self.assertEqual(
            rows[0].covariate,
            "Sex (male vs female)",
        )

    def test_decimal_comma(self):
        rows = self.extract(
            "| Age | 0,66 (0,47-0,95) | 0,025 |"
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].estimate, Decimal("0.66"))
        self.assertEqual(rows[0].p_value, Decimal("0.025"))

    def test_unicode_operator(self):
        rows = self.extract(
            "| Sex | 1.15 (1.08-1.22) | ≤ .0001 |"
        )

        self.assertEqual(rows[0].p_operator, "<=")

    def test_implicit_p_equality(self):
        rows = self.extract(
            "| Age | 0.66 (0.47-0.95) | .025 |"
        )

        self.assertEqual(rows[0].p_operator, "=")

    def test_scientific_p_notation(self):
        rows = self.extract(
            "| Sex | 1.15 (1.08-1.22) | < 1e-4 |"
        )

        self.assertEqual(
            rows[0].p_value,
            Decimal("0.0001"),
        )

    def test_square_bracket_interval(self):
        rows = self.extract(
            "| Age | 0.66 [0.47-0.95] | .025 |"
        )

        self.assertEqual(len(rows), 1)

    def test_unicode_interval_separator(self):
        rows = self.extract(
            "| Age | 0.66 (0.47–0.95) | .025 |"
        )

        self.assertEqual(len(rows), 1)

    def test_relative_risk_header(self):
        rows = self.extract(
            "| Age | 0.66 (0.47-0.95) | .025 |",
            header=HEADER.replace("OR", "RR"),
        )

        self.assertEqual(rows[0].measure, "RR")

    def test_adjusted_odds_ratio_header(self):
        rows = self.extract(
            "| Age | 0.66 (0.47-0.95) | .025 |",
            header=HEADER.replace("OR", "aOR"),
        )

        self.assertEqual(rows[0].measure, "aOR")

    def test_confidence_level_preserved(self):
        rows = self.extract(
            "| Age | 0.66 (0.47-0.95) | .025 |",
            header=HEADER.replace("95%", "99%"),
        )

        self.assertEqual(
            rows[0].confidence_level,
            Decimal("99"),
        )

    def test_spanish_header(self):
        rows = self.extract(
            "| Edad | 0.66 (0.47-0.95) | .025 |",
            header=(
                "| Covariables | OR (95% IC) | valor p |\n"
                "| --- | --- | --- |\n"
            ),
        )

        self.assertEqual(len(rows), 1)

    def test_missing_header(self):
        rows = extract_statistical_table_rows(
            "| Age | 0.66 (0.47-0.95) | .025 |"
        )

        self.assertEqual(rows, [])

    def test_missing_header_separator(self):
        rows = self.extract(
            "| Age | 0.66 (0.47-0.95) | .025 |",
            header="| Covariates | OR (95% IC) | p-value |\n",
        )

        self.assertEqual(rows, [])

    def test_invalid_confidence_level(self):
        rows = self.extract(
            "| Age | 0.66 (0.47-0.95) | .025 |",
            header=HEADER.replace("95%", "105%"),
        )

        self.assertEqual(rows, [])

    def test_reversed_interval(self):
        rows = self.extract(
            "| Age | 0.66 (0.95-0.47) | .025 |"
        )

        self.assertEqual(rows, [])

    def test_estimate_outside_interval(self):
        rows = self.extract(
            "| Age | 1.66 (0.47-0.95) | .025 |"
        )

        self.assertEqual(rows, [])

    def test_invalid_p_values(self):
        for value in ("1.5", "-0.025"):
            with self.subTest(value=value):
                rows = self.extract(
                    f"| Age | 0.66 (0.47-0.95) | {value} |"
                )

                self.assertEqual(rows, [])

    def test_incomplete_rows(self):
        for row in (
            "| Age | 0.66 | .025 |",
            "| Age | 0.66 (0.47-0.95) | |",
            "| Age | 0.66 (0.47-0.95) | NA |",
        ):
            with self.subTest(row=row):
                self.assertEqual(
                    self.extract(row),
                    [],
                )

    def test_header_not_propagated_across_text(self):
        rows = self.extract(
            "| Sex | 1.15 (1.08-1.22) | < .0001 |\n"
            "Unrelated paragraph.\n"
            "| Age | 0.66 (0.47-0.95) | .025 |"
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].covariate, "Sex")


if __name__ == "__main__":
    unittest.main()
