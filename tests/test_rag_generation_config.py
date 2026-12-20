"""Pruebas de configuracion generativa del agente PPA."""

import json
import unittest

from copy import deepcopy
from pathlib import Path

from langchain_core.messages import HumanMessage

from api.config import ModelSettings

from api.rag_generation_config import (
    GenerationConfigError,
    create_ppa_model,
    validate_generation_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestPPAGenerationConfig(unittest.TestCase):

    def setUp(self):
        config = json.loads(
            (PROJECT_ROOT / "config_ppa.json").read_text(
                encoding="utf-8-sig"
            )
        )

        self.config = deepcopy(config["generation"])
        self.budget = deepcopy(config["context_budget"])

        self.settings = ModelSettings(
            api_key="clave-ficticia-pruebas-locales",
            api_base="https://openrouter.ai/api/v1",
            model=self.config["model_name"],
        )

    def test_valid_configuration(self):
        validate_generation_config(self.config)

    def test_invalid_configuration_type(self):
        with self.assertRaises(GenerationConfigError):
            validate_generation_config(None)

    def test_missing_field(self):
        del self.config["model_name"]

        with self.assertRaises(GenerationConfigError):
            validate_generation_config(self.config)

    def test_unknown_field(self):
        self.config["unknown"] = True

        with self.assertRaises(GenerationConfigError):
            validate_generation_config(self.config)

    def test_invalid_provider(self):
        self.config["provider"] = "other"

        with self.assertRaises(GenerationConfigError):
            validate_generation_config(self.config)

    def test_free_only_required(self):
        self.config["free_only"] = False

        with self.assertRaises(GenerationConfigError):
            validate_generation_config(self.config)

    def test_invalid_model_names(self):
        for name in (
            "openrouter/free",
            "nvidia/model",
            "model:free",
            "",
            None,
        ):
            with self.subTest(model=name):
                config = deepcopy(self.config)
                config["model_name"] = name

                with self.assertRaises(GenerationConfigError):
                    validate_generation_config(config)

    def test_invalid_temperatures(self):
        for value in (
            -0.1, 1.1, True, "0.0",
            float("nan"), float("inf"),
        ):
            with self.subTest(temperature=value):
                config = deepcopy(self.config)
                config["temperature"] = value

                with self.assertRaises(GenerationConfigError):
                    validate_generation_config(config)

    def test_invalid_timeouts(self):
        for value in (
            0, -1, 301, True, "120",
            float("nan"), float("inf"),
        ):
            with self.subTest(timeout=value):
                config = deepcopy(self.config)
                config["timeout_seconds"] = value

                with self.assertRaises(GenerationConfigError):
                    validate_generation_config(config)

    def test_invalid_retries(self):
        for value in (1, -1, False, 0.0, "0"):
            with self.subTest(retries=value):
                config = deepcopy(self.config)
                config["max_retries"] = value

                with self.assertRaises(GenerationConfigError):
                    validate_generation_config(config)

    def test_reasoning_must_be_disabled(self):
        self.config["reasoning"]["enabled"] = True

        with self.assertRaises(GenerationConfigError):
            validate_generation_config(self.config)

    def test_invalid_reasoning_structure(self):
        self.config["reasoning"] = {}

        with self.assertRaises(GenerationConfigError):
            validate_generation_config(self.config)

    def test_fallbacks_must_be_disabled(self):
        self.config["routing"]["allow_fallbacks"] = True

        with self.assertRaises(GenerationConfigError):
            validate_generation_config(self.config)

    def test_parameter_compatibility_required(self):
        self.config["routing"]["require_parameters"] = False

        with self.assertRaises(GenerationConfigError):
            validate_generation_config(self.config)

    def test_invalid_routing_structure(self):
        self.config["routing"] = {}

        with self.assertRaises(GenerationConfigError):
            validate_generation_config(self.config)

    def test_invalid_api_base(self):
        settings = ModelSettings(
            api_key="fake-key",
            api_base="https://example.com/api/v1",
            model=self.config["model_name"],
        )

        with self.assertRaises(GenerationConfigError):
            create_ppa_model(settings, self.config)

    def test_model_mismatch(self):
        settings = ModelSettings(
            api_key="fake-key",
            api_base="https://openrouter.ai/api/v1",
            model="other/model:free",
        )

        with self.assertRaises(GenerationConfigError):
            create_ppa_model(settings, self.config)

    def test_model_constructor(self):
        model = create_ppa_model(
            self.settings,
            self.config,
        )

        self.assertEqual(
            model.model_name,
            self.config["model_name"],
        )

        self.assertEqual(model.temperature, 0.0)
        self.assertEqual(model.request_timeout, 120)
        self.assertEqual(model.max_retries, 0)

        self.assertEqual(
            model.extra_body,
            {
                "reasoning": {"enabled": False},
                "provider": {
                    "require_parameters": True,
                    "allow_fallbacks": False,
                },
            },
        )

    def test_effective_request_payload(self):
        model = create_ppa_model(
            self.settings,
            self.config,
        )

        bound_model = model.bind(
            max_tokens=self.budget["reserved_output_tokens"]
        )

        payload = model._get_request_payload(
            [HumanMessage(content="Prueba local")],
            **bound_model.kwargs,
        )

        self.assertEqual(
            payload["model"],
            self.config["model_name"],
        )

        self.assertEqual(payload["temperature"], 0.0)

        token_limits = [
            payload[key]
            for key in ("max_tokens", "max_completion_tokens")
            if key in payload
        ]

        self.assertTrue(token_limits)

        for limit in token_limits:
            self.assertEqual(
                limit,
                self.budget["reserved_output_tokens"],
            )

        self.assertEqual(
            payload["extra_body"],
            {
                "reasoning": {"enabled": False},
                "provider": {
                    "require_parameters": True,
                    "allow_fallbacks": False,
                },
            },
        )

    def test_configuration_not_modified(self):
        original = deepcopy(self.config)

        create_ppa_model(
            self.settings,
            self.config,
        )

        self.assertEqual(self.config, original)


if __name__ == "__main__":
    unittest.main()
