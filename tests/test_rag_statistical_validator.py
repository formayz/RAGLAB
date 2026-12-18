"""Pruebas de los controles estadisticos del agente PPA."""

import unittest
from decimal import Decimal

from api.rag_statistical_validator import (
    normalize_statistical_text,
    normalize_statistical_number,
    normalize_operator,
    extract_p_values,
    compare_p_value,
    extract_statistical_measures,
    compare_statistical_measure,
    extract_confidence_intervals,
    is_valid_confidence_interval,
    compare_confidence_interval,
    extract_quantities,
    compare_quantity,
    extract_effect_directions,
    compare_effect_direction,
)


class RagStatisticalValidatorTests(unittest.TestCase):

    def compare(self, claim, evidence):
        expression = extract_p_values(claim)[0]
        candidates = extract_p_values(evidence)
        return compare_p_value(expression, candidates)

    def test_decimal_comma(self):
        self.assertEqual(
            normalize_statistical_number("0,0001"),
            Decimal("0.0001"),
        )

    def test_decimal_without_leading_zero(self):
        self.assertEqual(
            normalize_statistical_number(".0001"),
            Decimal("0.0001"),
        )

    def test_unicode_negative_sign(self):
        self.assertEqual(
            normalize_statistical_number("−0,25"),
            Decimal("-0.25"),
        )

    def test_scientific_notation(self):
        self.assertEqual(
            normalize_statistical_number("1e-4"),
            Decimal("0.0001"),
        )

    def test_scientific_notation_superscript(self):
        self.assertEqual(
            normalize_statistical_number("1 × 10⁻⁴"),
            Decimal("0.0001"),
        )

    def test_scientific_notation_caret(self):
        self.assertEqual(
            normalize_statistical_number("2 x 10^-3"),
            Decimal("0.002"),
        )

    def test_non_finite_number(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_statistical_number(value)

    def test_unicode_operators(self):
        for original, expected in (
            ("≤", "<="),
            ("≥", ">="),
            ("≠", "!="),
        ):
            with self.subTest(operator=original):
                self.assertEqual(
                    normalize_operator(original),
                    expected,
                )

    def test_invalid_operator(self):
        with self.assertRaises(ValueError):
            normalize_operator("approximately")

    def test_extract_p_value(self):
        result = extract_p_values(
            "Male farmers: estimate 1.15, p < .0001."
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].kind, "p_value")
        self.assertEqual(result[0].operator, "<")
        self.assertEqual(
            result[0].value,
            Decimal("0.0001"),
        )

    def test_extract_multiple_p_values(self):
        result = extract_p_values(
            "p < .0001; p = .025; p >= .05."
        )

        self.assertEqual(len(result), 3)

    def test_extract_p_value_english(self):
        result = extract_p_values("p-value = 0.025")
        self.assertEqual(len(result), 1)

    def test_extract_p_value_spanish(self):
        result = extract_p_values("p valor = 0,025")
        self.assertEqual(len(result), 1)

    def test_numeric_equivalence(self):
        self.assertEqual(
            self.compare(
                "p < 0,0001",
                "p < .0001",
            ),
            "numeric_match",
        )

    def test_operator_mismatch(self):
        self.assertEqual(
            self.compare(
                "p = 0.0001",
                "p < .0001",
            ),
            "operator_mismatch",
        )

    def test_reversed_operator(self):
        self.assertEqual(
            self.compare(
                "p > 0.05",
                "p < 0.05",
            ),
            "operator_mismatch",
        )

    def test_equivalent_operator(self):
        self.assertEqual(
            self.compare(
                "p ≤ 0.05",
                "p <= .05",
            ),
            "numeric_match",
        )

    def test_scientific_p_value(self):
        self.assertEqual(
            self.compare(
                "p < 1 × 10⁻⁴",
                "p < 0.0001",
            ),
            "numeric_match",
        )

    def test_missing_numeric_value(self):
        self.assertEqual(
            self.compare(
                "p = 0.025",
                "p = 0.043",
            ),
            "numeric_not_found",
        )

    def test_missing_statistical_context(self):
        self.assertEqual(
            self.compare(
                "p = 0.025",
                "The estimate was 0.025.",
            ),
            "statistical_context_unverified",
        )

    def test_invalid_p_value_above_one(self):
        self.assertEqual(
            self.compare(
                "p > 1.5",
                "p > 1.5",
            ),
            "statistical_context_unverified",
        )

    def test_invalid_negative_p_value(self):
        self.assertEqual(
            self.compare(
                "p = -0.05",
                "p = -0.05",
            ),
            "statistical_context_unverified",
        )

    def test_ambiguous_statistical_evidence(self):
        self.assertEqual(
            self.compare(
                "p = 0.05",
                "p = 0.05; p < 0.05",
            ),
            "statistical_context_unverified",
        )

    def test_no_p_values(self):
        self.assertEqual(
            extract_p_values(
                "The odds ratio was 1.15."
            ),
            [],
        )

    def test_normalization_idempotence(self):
        original = "p ≤ 1 × 10⁻⁴"
        normalized = normalize_statistical_text(original)

        self.assertEqual(
            normalize_statistical_text(normalized),
            normalized,
        )




class EpidemiologicalMeasureTests(unittest.TestCase):

    def compare(self, claim, evidence):
        expression = extract_statistical_measures(claim)[0]
        candidates = extract_statistical_measures(evidence)
        return compare_statistical_measure(
            expression, candidates
        )

    def test_extract_or(self):
        result = extract_statistical_measures("OR = 1.15")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].kind, "OR")
        self.assertEqual(result[0].value, Decimal("1.15"))

    def test_extract_rr(self):
        result = extract_statistical_measures("RR = 1.15")
        self.assertEqual(result[0].kind, "RR")

    def test_extract_irr(self):
        result = extract_statistical_measures("IRR = 1.64")
        self.assertEqual(result[0].kind, "IRR")

    def test_extract_hr(self):
        result = extract_statistical_measures("HR = 2.02")
        self.assertEqual(result[0].kind, "HR")

    def test_extract_pr(self):
        result = extract_statistical_measures("PR = 1.25")
        self.assertEqual(result[0].kind, "PR")

    def test_extract_adjusted_or(self):
        result = extract_statistical_measures("aOR = 2.02")
        self.assertEqual(result[0].kind, "aOR")

    def test_extract_adjusted_rr(self):
        result = extract_statistical_measures("aRR = 1.25")
        self.assertEqual(result[0].kind, "aRR")

    def test_full_english_measure_name(self):
        self.assertEqual(
            self.compare(
                "OR = 1.15",
                "Odds ratio = 1.15",
            ),
            "numeric_match",
        )

    def test_full_spanish_measure_name(self):
        self.assertEqual(
            self.compare(
                "RR = 1.15",
                "Riesgo relativo = 1,15",
            ),
            "numeric_match",
        )

    def test_accented_measure_name(self):
        self.assertEqual(
            self.compare(
                "IRR = 1.64",
                "Razón de tasas de incidencia = 1,64",
            ),
            "numeric_match",
        )

    def test_decimal_equivalence(self):
        self.assertEqual(
            self.compare("OR = 1,15", "OR = 1.15"),
            "numeric_match",
        )

    def test_or_rr_mismatch(self):
        self.assertEqual(
            self.compare("RR = 1.15", "OR = 1.15"),
            "statistical_measure_mismatch",
        )

    def test_irr_or_mismatch(self):
        self.assertEqual(
            self.compare("OR = 1.64", "IRR = 1.64"),
            "statistical_measure_mismatch",
        )

    def test_adjusted_unadjusted_mismatch(self):
        self.assertEqual(
            self.compare("OR = 2.02", "aOR = 2.02"),
            "statistical_measure_mismatch",
        )

    def test_invented_measure_value(self):
        self.assertEqual(
            self.compare("OR = 9.87", "OR = 1.15"),
            "numeric_not_found",
        )

    def test_missing_measure_context(self):
        self.assertEqual(
            self.compare(
                "OR = 1.15",
                "The estimate was 1.15.",
            ),
            "statistical_context_unverified",
        )

    def test_ambiguous_measure_evidence(self):
        self.assertEqual(
            self.compare(
                "OR = 1.15",
                "OR = 1.15; RR = 1.15",
            ),
            "statistical_context_unverified",
        )

    def test_negative_ratio_requires_review(self):
        self.assertEqual(
            self.compare("OR = -1.15", "OR = -1.15"),
            "statistical_context_unverified",
        )

    def test_english_conjunction_not_measure(self):
        self.assertEqual(
            extract_statistical_measures(
                "The study included 5 or 10 farms."
            ),
            [],
        )

    def test_ambiguous_arr_abbreviation(self):
        self.assertEqual(
            extract_statistical_measures("ARR = 0.25"),
            [],
        )




class ConfidenceIntervalTests(unittest.TestCase):

    def compare(self, claim, evidence):
        expression = extract_confidence_intervals(claim)[0]
        candidates = extract_confidence_intervals(evidence)

        return compare_confidence_interval(
            expression, candidates
        )

    def test_extract_spanish_interval(self):
        result = extract_confidence_intervals(
            "IC 95%: 1.08-1.22"
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].level, Decimal("95"))
        self.assertEqual(result[0].lower, Decimal("1.08"))
        self.assertEqual(result[0].upper, Decimal("1.22"))

    def test_extract_english_interval(self):
        result = extract_confidence_intervals(
            "95% CI: 1.08-1.22"
        )

        self.assertEqual(len(result), 1)

    def test_full_spanish_name(self):
        result = extract_confidence_intervals(
            "Intervalo de confianza del 95%: 1.08-1.22"
        )

        self.assertEqual(len(result), 1)

    def test_full_english_name(self):
        result = extract_confidence_intervals(
            "95% confidence interval: 1.08-1.22"
        )

        self.assertEqual(len(result), 1)

    def test_decimal_comma_equivalence(self):
        self.assertEqual(
            self.compare(
                "IC 95%: 1,08-1,22",
                "95% CI: 1.08-1.22",
            ),
            "numeric_match",
        )

    def test_unicode_dash(self):
        self.assertEqual(
            self.compare(
                "IC 95%: 1.08–1.22",
                "95% CI: 1.08-1.22",
            ),
            "numeric_match",
        )

    def test_bracketed_interval(self):
        result = extract_confidence_intervals(
            "95% CI [1.08, 1.22]"
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].upper, Decimal("1.22"))

    def test_parenthesized_interval(self):
        result = extract_confidence_intervals(
            "IC 95% (1.08; 1.22)"
        )

        self.assertEqual(len(result), 1)

    def test_spanish_range_separator(self):
        result = extract_confidence_intervals(
            "IC 95%: 1.08 a 1.22"
        )

        self.assertEqual(len(result), 1)

    def test_english_range_separator(self):
        result = extract_confidence_intervals(
            "95% CI: 1.08 to 1.22"
        )

        self.assertEqual(len(result), 1)

    def test_negative_bounds(self):
        result = extract_confidence_intervals(
            "95% CI: -0.25 to -0.10"
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].lower, Decimal("-0.25"))
        self.assertEqual(result[0].upper, Decimal("-0.10"))
        self.assertTrue(is_valid_confidence_interval(result[0]))

    def test_confidence_level_mismatch(self):
        self.assertEqual(
            self.compare(
                "IC 90%: 1.08-1.22",
                "95% CI: 1.08-1.22",
            ),
            "confidence_interval_mismatch",
        )

    def test_reversed_bounds(self):
        self.assertEqual(
            self.compare(
                "IC 95%: 1.22-1.08",
                "95% CI: 1.08-1.22",
            ),
            "confidence_interval_mismatch",
        )

    def test_lower_bound_mismatch(self):
        self.assertEqual(
            self.compare(
                "IC 95%: 1.01-1.22",
                "95% CI: 1.08-1.22",
            ),
            "confidence_interval_mismatch",
        )

    def test_upper_bound_mismatch(self):
        self.assertEqual(
            self.compare(
                "IC 95%: 1.08-1.35",
                "95% CI: 1.08-1.22",
            ),
            "confidence_interval_mismatch",
        )

    def test_invalid_confidence_levels(self):
        for level in ("0", "100", "105"):
            with self.subTest(level=level):
                result = extract_confidence_intervals(
                    f"IC {level}%: 1.08-1.22"
                )

                self.assertEqual(len(result), 1)

                self.assertFalse(
                    is_valid_confidence_interval(result[0])
                )

    def test_missing_interval_context(self):
        self.assertEqual(
            self.compare(
                "IC 95%: 1.08-1.22",
                "Values reported: 95%, 1.08 and 1.22.",
            ),
            "statistical_context_unverified",
        )

    def test_bounds_from_different_intervals(self):
        self.assertEqual(
            self.compare(
                "IC 95%: 1.08-1.35",
                "95% CI: 1.08-1.22; 95% CI: 1.15-1.35",
            ),
            "confidence_interval_mismatch",
        )

    def test_multiple_intervals(self):
        result = extract_confidence_intervals(
            "95% CI: 1.08-1.22; 99% CI: 1.01-1.35"
        )

        self.assertEqual(len(result), 2)

    def test_invalid_evidence_interval(self):
        self.assertEqual(
            self.compare(
                "IC 95%: 1.08-1.22",
                "95% CI: 1.22-1.08",
            ),
            "statistical_context_unverified",
        )




class QuantityValidationTests(unittest.TestCase):

    def compare(self, claim, evidence):
        expression = extract_quantities(claim)[0]
        candidates = extract_quantities(evidence)

        return compare_quantity(expression, candidates)

    def test_extract_percentage(self):
        result = extract_quantities("34%")

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].kind, "percent")
        self.assertEqual(result[0].value, Decimal("34"))

    def test_percentage_english(self):
        self.assertEqual(
            self.compare("34%", "34 percent"),
            "numeric_match",
        )

    def test_percentage_spanish(self):
        self.assertEqual(
            self.compare("34%", "34 por ciento"),
            "numeric_match",
        )

    def test_percentage_mass_mismatch(self):
        self.assertEqual(
            self.compare("34 kg", "34%"),
            "unit_mismatch",
        )

    def test_year_translation(self):
        self.assertEqual(
            self.compare("5 años", "5 years"),
            "numeric_match",
        )

    def test_year_month_mismatch(self):
        self.assertEqual(
            self.compare("5 meses", "5 years"),
            "unit_mismatch",
        )

    def test_day_translation(self):
        self.assertEqual(
            self.compare("10 días", "10 days"),
            "numeric_match",
        )

    def test_week_translation(self):
        self.assertEqual(
            self.compare("3 semanas", "3 weeks"),
            "numeric_match",
        )

    def test_hour_translation(self):
        self.assertEqual(
            self.compare("24 horas", "24 hours"),
            "numeric_match",
        )

    def test_mass_translation(self):
        self.assertEqual(
            self.compare("20 kilogramos", "20 kg"),
            "numeric_match",
        )

    def test_mass_unit_mismatch(self):
        self.assertEqual(
            self.compare("20 g", "20 kg"),
            "unit_mismatch",
        )

    def test_distance_translation(self):
        self.assertEqual(
            self.compare("10 kilómetros", "10 km"),
            "numeric_match",
        )

    def test_distance_unit_mismatch(self):
        self.assertEqual(
            self.compare("10 m", "10 km"),
            "unit_mismatch",
        )

    def test_square_kilometers(self):
        self.assertEqual(
            self.compare("20 km²", "20 km2"),
            "numeric_match",
        )

    def test_hectare_translation(self):
        self.assertEqual(
            self.compare("50 hectáreas", "50 hectares"),
            "numeric_match",
        )

    def test_percentage_point_mismatch(self):
        self.assertEqual(
            self.compare(
                "10 puntos porcentuales",
                "10%",
            ),
            "unit_mismatch",
        )

    def test_temperature_mismatch(self):
        self.assertEqual(
            self.compare("25 °C", "25 °F"),
            "unit_mismatch",
        )

    def test_conversion_requires_review(self):
        self.assertEqual(
            self.compare("1000 g", "1 kg"),
            "statistical_context_unverified",
        )

    def test_ambiguous_units(self):
        self.assertEqual(
            self.compare("20 kg", "20 kg; 20 g"),
            "statistical_context_unverified",
        )

    def test_compound_units_not_partially_extracted(self):
        for value in ("20 kg/m2", "10 mg/kg", "5 km/h"):
            with self.subTest(value=value):
                self.assertEqual(
                    extract_quantities(value),
                    [],
                )




class EffectDirectionTests(unittest.TestCase):

    def compare(self, claim, evidence):
        expression = extract_effect_directions(claim)[0]
        candidates = extract_effect_directions(evidence)

        return compare_effect_direction(
            expression, candidates
        )

    def test_extract_increase(self):
        result = extract_effect_directions(
            "Aumento del 20%"
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].kind, "increase")
        self.assertEqual(result[0].value, Decimal("20"))

    def test_extract_decrease(self):
        result = extract_effect_directions(
            "Reduccion del 34%"
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].kind, "decrease")
        self.assertEqual(result[0].value, Decimal("34"))

    def test_increase_translation(self):
        self.assertEqual(
            self.compare(
                "Aumento del 20%",
                "Increased by 20%",
            ),
            "numeric_match",
        )

    def test_decrease_translation(self):
        self.assertEqual(
            self.compare(
                "Disminucion del 34%",
                "Decreased by 34%",
            ),
            "numeric_match",
        )

    def test_accented_direction(self):
        self.assertEqual(
            self.compare(
                "Reducción del 34%",
                "Reduction of 34%",
            ),
            "numeric_match",
        )

    def test_increase_decrease_mismatch(self):
        self.assertEqual(
            self.compare(
                "Aumento del 34%",
                "Decreased by 34%",
            ),
            "effect_direction_mismatch",
        )

    def test_decrease_increase_mismatch(self):
        self.assertEqual(
            self.compare(
                "Reduccion del 20%",
                "Increased by 20%",
            ),
            "effect_direction_mismatch",
        )

    def test_decimal_equivalence(self):
        self.assertEqual(
            self.compare(
                "Reduccion del 3,5%",
                "Decreased by 3.5%",
            ),
            "numeric_match",
        )

    def test_different_effect_value(self):
        self.assertEqual(
            self.compare(
                "Reduccion del 40%",
                "Decreased by 34%",
            ),
            "statistical_context_unverified",
        )

    def test_missing_effect_context(self):
        self.assertEqual(
            self.compare(
                "Reduccion del 34%",
                "The estimate was 34%.",
            ),
            "statistical_context_unverified",
        )

    def test_ambiguous_effect_direction(self):
        self.assertEqual(
            self.compare(
                "Aumento del 20%",
                "Increased by 20%; decreased by 20%",
            ),
            "statistical_context_unverified",
        )

    def test_negated_english_evidence(self):
        self.assertEqual(
            self.compare(
                "Aumento del 20%",
                "The variable did not increase by 20%.",
            ),
            "statistical_context_unverified",
        )

    def test_negated_spanish_evidence(self):
        self.assertEqual(
            self.compare(
                "Aumento del 20%",
                "No hubo aumento del 20%.",
            ),
            "statistical_context_unverified",
        )

    def test_negated_claim(self):
        self.assertEqual(
            self.compare(
                "No hubo reduccion del 34%",
                "Decreased by 34%",
            ),
            "statistical_context_unverified",
        )

    def test_zero_effect(self):
        self.assertEqual(
            self.compare(
                "Aumento del 0%",
                "Increased by 0%",
            ),
            "statistical_context_unverified",
        )

    def test_negative_effect_value(self):
        self.assertEqual(
            self.compare(
                "Aumento del -20%",
                "Increased by -20%",
            ),
            "statistical_context_unverified",
        )

    def test_percentage_written_in_words(self):
        self.assertEqual(
            self.compare(
                "Reduccion del 34 por ciento",
                "Decreased by 34 percent",
            ),
            "numeric_match",
        )

    def test_no_inference_from_odds_ratio(self):
        self.assertEqual(
            extract_effect_directions("OR = 0.66"),
            [],
        )

    def test_no_inference_from_relative_risk(self):
        self.assertEqual(
            extract_effect_directions("RR = 1.34"),
            [],
        )

    def test_multiple_effect_expressions(self):
        result = extract_effect_directions(
            "Increased by 20%; decreased by 34%."
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].kind, "increase")
        self.assertEqual(result[1].kind, "decrease")


if __name__ == "__main__":
    unittest.main()
