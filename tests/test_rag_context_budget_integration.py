import unittest

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from api.schemas import RAGChatRequest
from api.rag_wrapper import run_ppa_rag
from api.rag_retriever_ppa import load_ppa_config
from api.rag_validator import ABSTENTION_MESSAGE


class TestPPAContextBudgetIntegration(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):
        self.config = deepcopy(load_ppa_config())

        self.request = RAGChatRequest(
            question="Cual fue la asociacion epidemiologica?"
        )

        self.chunks = [
            self.make_chunk(
                "The estimated rate ratio was 1.15.",
                "chunk-001",
            )
        ]

        self.model = SimpleNamespace(
            model_name="test-model",
            ainvoke=AsyncMock(),
        )

        self.model.bind = Mock(
            return_value=self.model
        )

        self.set_answer(
            "La razon de tasas fue 1.15 [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        config_patch = patch(
            "api.rag_wrapper.load_ppa_config",
            return_value=self.config,
        )

        retrieval_patch = patch(
            "api.rag_wrapper.retrieve_ppa_chunks",
            return_value=self.chunks,
        )

        config_patch.start()
        self.retrieval = retrieval_patch.start()

        self.addCleanup(config_patch.stop)
        self.addCleanup(retrieval_patch.stop)

    def make_chunk(self, text, chunk_id):
        return {
            "text": text,
            "score": 0.85,
            "metadata": {
                "id": chunk_id,
                "source": "PPA_PRUEBA.pdf",
                "page": 7,
                "page_label": "8",
                "pages": [8],
                "element_type": "narrative",
                "section": "Discussion",
            },
        }

    def set_answer(self, answer, finish_reason="stop"):
        self.model.ainvoke.return_value = SimpleNamespace(
            content=answer,
            response_metadata={
                "model_name": "test-model",
                "finish_reason": finish_reason,
            },
        )

    def change_limit(self, key, value):
        budget = self.config["context_budget"]

        budget["max_total_tokens"] += (
            value - budget[key]
        )

        budget[key] = value

    async def execute(self):
        return await run_ppa_rag(
            self.request,
            model=self.model,
        )

    async def test_output_limit_bound(self):
        result = await self.execute()

        self.model.bind.assert_called_once_with(
            max_tokens=4096
        )

        self.model.ainvoke.assert_awaited_once()

        self.assertEqual(
            result.status,
            "validated_with_limitations",
        )

    async def test_budget_metrics_reported(self):
        result = await self.execute()

        self.assertTrue(
            any(
                "Presupuesto estimado de contexto:" in warning
                and "recuperados=1" in warning
                and "seleccionados=1" in warning
                and "excluidos=0" in warning
                for warning in result.warnings
            )
        )

    async def test_complete_system_prompt_counted(self):
        from api.rag_context_budget import count_tokens

        result = await self.execute()

        messages = self.model.ainvoke.call_args.args[0]

        expected = count_tokens(
            messages[0].content
        )

        self.assertTrue(
            any(
                f"prompt={expected};" in warning
                for warning in result.warnings
            )
        )

    async def test_prompt_budget_error(self):
        self.change_limit(
            "max_prompt_tokens", 1
        )

        result = await self.execute()

        self.assertEqual(
            result.status, "technical_error"
        )

        self.assertEqual(
            result.error_code,
            "ppa_context_budget_error",
        )

        self.assertFalse(result.abstained)
        self.model.ainvoke.assert_not_called()
        self.model.bind.assert_not_called()

    async def test_history_budget_error(self):
        self.request = RAGChatRequest(
            question="Cual fue el resultado?",
            history=[
                {
                    "user": "Pregunta anterior",
                    "assistant": " dato" * 1400,
                }
            ],
        )

        result = await self.execute()

        self.assertEqual(
            result.error_code,
            "ppa_context_budget_error",
        )

        self.assertFalse(result.abstained)
        self.model.ainvoke.assert_not_called()

    async def test_no_evidence_group_fits(self):
        self.change_limit(
            "max_evidence_tokens", 1
        )

        result = await self.execute()

        self.assertEqual(
            result.status, "technical_error"
        )

        self.assertEqual(
            result.error_code,
            "ppa_context_budget_error",
        )

        self.assertFalse(result.abstained)
        self.model.ainvoke.assert_not_called()

    async def test_excluded_evidence_not_sent(self):
        self.chunks.append(
            self.make_chunk(
                "EXCLUDED_MARKER " + " contenido" * 500,
                "chunk-002",
            )
        )

        self.change_limit(
            "max_evidence_tokens", 100
        )

        result = await self.execute()

        messages = self.model.ainvoke.call_args.args[0]

        self.assertNotIn(
            "EXCLUDED_MARKER",
            messages[-1].content,
        )

        self.assertEqual(
            len(result.sources_retrieved), 1
        )

        self.assertEqual(
            result.status, "requires_review"
        )

        self.assertTrue(
            result.human_review_required
        )

    async def test_excluded_numbers_not_validated(self):
        self.chunks.append(
            self.make_chunk(
                "The estimated rate ratio was 9.99. "
                + " contenido" * 500,
                "chunk-002",
            )
        )

        self.change_limit(
            "max_evidence_tokens", 100
        )

        self.set_answer(
            "La razon de tasas fue 9.99 [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        result = await self.execute()

        self.assertEqual(
            result.validation.numeric.status,
            "requires_review",
        )

        self.assertTrue(
            any(
                finding.status != "numeric_match"
                for finding
                in result.validation.numeric.findings
            )
        )

    async def test_citations_reassigned_after_selection(self):
        self.chunks.insert(
            0,
            self.make_chunk(
                " contenido" * 500,
                "chunk-excluded",
            ),
        )

        self.change_limit(
            "max_evidence_tokens", 100
        )

        result = await self.execute()

        self.assertEqual(
            result.sources_retrieved[0].id,
            "F1",
        )

        self.assertEqual(
            result.sources_retrieved[0].chunk_id,
            "chunk-001",
        )

        self.assertEqual(
            result.sources_cited[0].chunk_id,
            "chunk-001",
        )

    async def test_truncated_response_rejected(self):
        self.set_answer(
            "La razon de tasas fue 1.15 [F1].",
            finish_reason="length",
        )

        result = await self.execute()

        self.assertEqual(
            result.status, "technical_error"
        )

        self.assertEqual(
            result.error_code,
            "ppa_generation_error",
        )

        self.assertFalse(result.abstained)

        self.assertEqual(
            result.validation.numeric.status,
            "not_evaluated",
        )

    async def test_empty_retrieval_skips_generation(self):
        self.retrieval.return_value = []

        result = await self.execute()

        self.assertTrue(result.abstained)

        self.assertEqual(
            result.answer, ABSTENTION_MESSAGE
        )

        self.model.bind.assert_not_called()
        self.model.ainvoke.assert_not_called()

    async def test_disabled_budget_requires_review(self):
        self.config["context_budget"]["enabled"] = False

        result = await self.execute()

        self.assertEqual(
            result.status, "requires_review"
        )

        self.model.bind.assert_not_called()

        self.assertTrue(
            result.human_review_required
        )

    async def test_missing_budget_configuration(self):
        del self.config["context_budget"]

        result = await self.execute()

        self.assertEqual(
            result.status, "technical_error"
        )

        self.assertFalse(result.abstained)

        self.model.ainvoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
