"""Integracion generativa del orquestador PPA."""

import unittest

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from api.config import ModelSettings
from api.schemas import RAGChatRequest
from api.rag_retriever_ppa import load_ppa_config
from api.rag_wrapper import run_ppa_rag


class TestPPAGenerationIntegration(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):
        self.config = deepcopy(load_ppa_config())

        self.request = RAGChatRequest(
            question="Que indica el documento?",
            history=[],
        )

        self.settings = ModelSettings(
            api_key="clave-ficticia-local",
            api_base="https://openrouter.ai/api/v1",
            model="openrouter/free",
        )

        self.chunks = [
            {
                "text": (
                    "African swine fever affects pigs."
                ),
                "score": 0.85,
                "metadata": {
                    "id": "generation-test-001",
                    "source": "PPA_PRUEBA.pdf",
                    "page": 1,
                    "page_label": "1",
                    "pages": [1],
                    "section": "Introduction",
                    "element_type": "narrative",
                },
            }
        ]

        self.model = SimpleNamespace(
            model_name=self.config["generation"]["model_name"],
            ainvoke=AsyncMock(
                return_value=SimpleNamespace(
                    content=(
                        "La PPA afecta a los cerdos [F1]."
                        "\n\nFuentes usadas: [F1]"
                    ),
                    response_metadata={
                        "model_name": (
                            self.config["generation"]["model_name"]
                        ),
                        "finish_reason": "stop",
                    },
                )
            ),
            bind=Mock(),
        )

        self.model.bind.return_value = self.model

        self.config_mock = self.start_patch(
            "api.rag_wrapper.load_ppa_config",
            return_value=self.config,
        )

        self.retrieval_mock = self.start_patch(
            "api.rag_wrapper.retrieve_ppa_chunks",
            return_value=self.chunks,
        )

        self.settings_mock = self.start_patch(
            "api.rag_wrapper.load_model_settings",
            return_value=self.settings,
        )

        self.constructor_mock = self.start_patch(
            "api.rag_wrapper.create_ppa_model",
            return_value=self.model,
        )

    def start_patch(self, target, **kwargs):
        patcher = patch(target, **kwargs)
        mocked = patcher.start()
        self.addCleanup(patcher.stop)
        return mocked

    async def test_configured_model_initialization(self):
        result = await run_ppa_rag(self.request)

        self.settings_mock.assert_called_once()
        self.constructor_mock.assert_called_once()

        settings, generation = (
            self.constructor_mock.call_args.args
        )

        self.assertEqual(
            settings.model,
            self.config["generation"]["model_name"],
        )

        self.assertEqual(
            settings.api_base,
            self.settings.api_base,
        )

        self.assertEqual(
            generation,
            self.config["generation"],
        )

        self.model.bind.assert_called_once_with(
            max_tokens=(
                self.config["context_budget"]
                ["reserved_output_tokens"]
            )
        )

        self.model.ainvoke.assert_awaited_once()

        self.assertEqual(
            result.status,
            "validated_with_limitations",
        )

        self.assertEqual(
            result.model.requested_model,
            self.config["generation"]["model_name"],
        )

        self.assertEqual(
            result.model.actual_model,
            self.config["generation"]["model_name"],
        )

    async def test_injected_model_skips_constructor(self):
        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.settings_mock.assert_not_called()
        self.constructor_mock.assert_not_called()
        self.model.ainvoke.assert_awaited_once()

        self.assertEqual(
            result.status,
            "validated_with_limitations",
        )

    async def test_invalid_generation_configuration(self):
        self.config["generation"]["free_only"] = False

        result = await run_ppa_rag(self.request)

        self.assertEqual(
            result.status,
            "technical_error",
        )

        self.assertEqual(
            result.error_code,
            "ppa_configuration_error",
        )

        self.retrieval_mock.assert_not_called()
        self.settings_mock.assert_not_called()
        self.constructor_mock.assert_not_called()
        self.model.ainvoke.assert_not_awaited()

    async def test_empty_retrieval_skips_initialization(self):
        self.retrieval_mock.return_value = []

        result = await run_ppa_rag(self.request)

        self.assertTrue(result.abstained)
        self.assertEqual(result.status, "abstained")

        self.settings_mock.assert_not_called()
        self.constructor_mock.assert_not_called()
        self.model.ainvoke.assert_not_awaited()

    async def test_constructor_failure_is_controlled(self):
        self.constructor_mock.side_effect = ValueError(
            "Fallo simulado de inicializacion."
        )

        result = await run_ppa_rag(self.request)

        self.assertEqual(
            result.status,
            "technical_error",
        )

        self.assertEqual(
            result.error_code,
            "ppa_model_initialization_error",
        )

        self.model.ainvoke.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
