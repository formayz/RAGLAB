
"""Pruebas unitarias del wrapper especializado RAG PPA.

Utiliza recuperación documental y modelos simulados.
No consume créditos de OpenRouter ni modifica bases tensoriales.
"""

import unittest

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
)

from api.schemas import RAGChatRequest

from api.rag_wrapper import run_ppa_rag

from api.rag_validator import ABSTENTION_MESSAGE


class TestPPARagWrapper(unittest.IsolatedAsyncioTestCase):

    def setUp(self):

        self.request = RAGChatRequest(
            question=(
                "¿Qué asociación se encontró "
                "con el sexo del productor?"
            )
        )

        self.chunks = [
            {
                "text": (
                    "The estimated rate ratio for male "
                    "farmers was 1.15 compared with "
                    "female farmers."
                ),
                "score": 0.85,
                "metadata": {
                    "id": "chunk-test-001",
                    "source": "PPA_PRUEBA.pdf",
                    "page": 7,
                    "page_label": "8",
                    "pages": [8],
                    "section": "4. Discussion",
                    "element_type": "narrative",
                },
            }
        ]

        self.model = SimpleNamespace(
            model_name="openrouter/free",
            ainvoke=AsyncMock(),
        )

        self.model.bind = Mock(
            return_value=self.model
        )

        self.retrieval_patch = patch(
            "api.rag_wrapper.retrieve_ppa_chunks",
            return_value=self.chunks,
        )

        self.mock_retrieval = (
            self.retrieval_patch.start()
        )

        self.addCleanup(
            self.retrieval_patch.stop
        )

    def set_model_answer(self, answer):

        self.model.ainvoke.return_value = (
            SimpleNamespace(
                content=answer,
                response_metadata={
                    "model_name": "test-model"
                },
            )
        )

    async def test_validated_with_limitations(self):

        self.set_model_answer(
            "La razón de tasas estimada fue 1.15 [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "validated_with_limitations",
        )

        self.assertFalse(result.abstained)

        self.assertEqual(
            result.validation.structural.status,
            "structurally_valid",
        )

        self.assertEqual(
            result.validation.numeric.status,
            "numeric_matches_found",
        )

        self.assertEqual(
            result.sources_cited[0].id,
            "F1",
        )

        self.assertTrue(
            result.human_review_required
        )

    async def test_numeric_requires_review(self):

        self.set_model_answer(
            "La razón de tasas estimada fue 9.99 [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

        self.assertEqual(
            result.validation.numeric.status,
            "requires_review",
        )

        self.assertTrue(
            any(
                finding.status == "numeric_not_found"
                for finding
                in result.validation.numeric.findings
            )
        )

        self.assertFalse(result.semantic_verified)

    async def test_invalid_citation_is_blocked(self):

        self.set_model_answer(
            "La razón de tasas fue 1.15 [F99]."
            "\n\nFuentes usadas: [F99]"
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "blocked",
        )

        self.assertFalse(result.abstained)

        self.assertEqual(
            result.validation.citation_repair.status,
            "blocked",
        )
        self.assertFalse(result.validation.citation_repair.repaired)
        self.assertTrue(result.validation.citation_repair.errors)
        self.assertTrue(
            any(
                "F99" in error
                for error in result.validation.citation_repair.errors
            )
        )
        self.assertEqual(
            result.validation.structural.status,
            "not_evaluated",
        )
        self.assertEqual(
            result.validation.numeric.status,
            "not_evaluated",
        )
        self.assertFalse(
            result.validation.citation_repair.semantic_verified
        )
        self.assertTrue(result.human_review_required)

        self.assertEqual(
            result.sources_cited,
            [],
        )

        self.assertNotIn(
            "1.15",
            result.answer,
        )

        self.assertEqual(
            result.error_code,
            "invalid_response_structure",
        )

    async def test_model_abstention(self):

        self.set_model_answer(
            ABSTENTION_MESSAGE
            + "\n\nFuentes usadas: []"
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "abstained",
        )

        self.assertTrue(result.abstained)

        self.assertEqual(
            result.answer,
            ABSTENTION_MESSAGE,
        )

        self.assertEqual(
            result.sources_cited,
            [],
        )

    async def test_provider_technical_error(self):

        self.model.ainvoke.side_effect = (
            RuntimeError("Error simulado del proveedor")
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "technical_error",
        )

        self.assertFalse(result.abstained)

        self.assertEqual(
            result.error_code,
            "ppa_generation_error",
        )

    async def test_empty_retrieval_skips_llm(self):

        self.mock_retrieval.return_value = []

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "abstained",
        )

        self.assertTrue(result.abstained)

        self.assertEqual(
            result.sources_retrieved,
            [],
        )

        self.model.ainvoke.assert_not_called()

    async def test_document_filter_rejected(self):

        request = RAGChatRequest(
            question="Consulta documental",
            document_ids=["documento-001"],
        )

        result = await run_ppa_rag(
            request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "technical_error",
        )

        self.assertEqual(
            result.error_code,
            "document_filter_not_implemented",
        )

        self.mock_retrieval.assert_not_called()

        self.model.ainvoke.assert_not_called()

    async def test_operational_prompt(self):

        self.set_model_answer(
            "Se identificó una asociación [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "validated_with_limitations",
        )

        messages = (
            self.model.ainvoke.call_args.args[0]
        )

        self.assertIsInstance(
            messages[0],
            SystemMessage,
        )

        self.assertIn(
            "REGLA DE CONTEXTO CONVERSACIONAL",
            messages[0].content,
        )

        self.assertIsInstance(
            messages[-1],
            HumanMessage,
        )

        self.assertIn(
            self.request.question,
            messages[-1].content,
        )

        self.assertIn(
            self.chunks[0]["text"],
            messages[-1].content,
        )

    async def test_source_traceability(self):

        self.set_model_answer(
            "Se identificó una asociación [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        source = result.sources_retrieved[0]

        self.assertEqual(source.id, "F1")

        self.assertEqual(
            source.document,
            "PPA_PRUEBA.pdf",
        )

        self.assertEqual(source.page, "8")

        self.assertEqual(source.pages, [8])

        self.assertEqual(
            source.section,
            "4. Discussion",
        )

        self.assertEqual(
            source.element_type,
            "narrative",
        )

        self.assertEqual(
            source.chunk_id,
            "chunk-test-001",
        )

        self.assertAlmostEqual(
            source.similarity,
            0.85,
        )

    async def test_semantic_validation_disabled(self):

        self.set_model_answer(
            "Se identificó una asociación [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertFalse(
            result.semantic_verified
        )

        self.assertFalse(
            result.validation.semantic.enabled
        )

        self.assertFalse(
            result.validation.semantic.verified
        )

        self.assertEqual(
            result.validation.semantic.status,
            "disabled",
        )

        self.assertTrue(
            result.human_review_required
        )

    async def test_model_traceability(self):

        self.set_model_answer(
            "Se identificó una asociación [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.model.requested_model,
            "openrouter/free",
        )

        self.assertEqual(
            result.model.actual_model,
            "test-model",
        )

        self.assertEqual(
            result.model.embedding_model,
            "intfloat/multilingual-e5-base",
        )

    async def test_conversation_history(self):

        request = RAGChatRequest(
            question="¿Cuál fue la asociación?",
            history=[
                {
                    "user": "Pregunta anterior",
                    "assistant": "Respuesta anterior",
                }
            ],
        )

        self.set_model_answer(
            "Se identificó una asociación [F1]."
            "\n\nFuentes usadas: [F1]"
        )

        result = await run_ppa_rag(
            request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "validated_with_limitations",
        )

        messages = (
            self.model.ainvoke.call_args.args[0]
        )

        self.assertEqual(len(messages), 4)

        self.assertIsInstance(
            messages[0],
            SystemMessage,
        )

        self.assertIsInstance(
            messages[1],
            HumanMessage,
        )

        self.assertIsInstance(
            messages[2],
            AIMessage,
        )

        self.assertIsInstance(
            messages[3],
            HumanMessage,
        )

    async def test_retrieval_technical_error(self):

        self.mock_retrieval.side_effect = (
            RuntimeError("Error simulado de recuperación")
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "technical_error",
        )

        self.assertFalse(result.abstained)

        self.assertEqual(
            result.error_code,
            "ppa_retrieval_error",
        )

        self.model.ainvoke.assert_not_called()

    async def test_missing_source_footer(self):

        self.set_model_answer(
            "Se identificó una asociación [F1]."
        )

        result = await run_ppa_rag(
            self.request,
            model=self.model,
        )

        self.assertEqual(
            result.status,
            "requires_review",
        )

        self.assertTrue(
            result.human_review_required
        )



    async def test_citation_repair_not_required(self):
        answer = (
            "La razon de tasas fue 1.15 [F1]."
            "\n\nFuentes usadas: [F1]"
        )
        self.set_model_answer(answer)
        result = await run_ppa_rag(self.request, model=self.model)

        self.assertEqual(
            result.validation.citation_repair.status,
            "not_required",
        )
        self.assertFalse(result.validation.citation_repair.repaired)
        self.assertEqual(result.answer, answer)
        self.assertFalse(result.semantic_verified)
        self.model.ainvoke.assert_awaited_once()

    async def test_citation_footer_repaired(self):
        self.set_model_answer(
            "La razon de tasas fue 1.15 [F1]."
            "\n\nFuentes usadas: []"
        )
        result = await run_ppa_rag(self.request, model=self.model)

        self.assertEqual(result.status, "requires_review")
        repair = result.validation.citation_repair
        self.assertEqual(repair.status, "repaired")
        self.assertTrue(repair.repaired)
        self.assertTrue(repair.actions)
        self.assertEqual(repair.body_ids, ["F1"])
        self.assertEqual(repair.final_ids, ["F1"])
        self.assertFalse(repair.semantic_verified)
        self.assertEqual(
            result.validation.structural.status,
            "structurally_valid",
        )
        self.assertEqual(
            result.validation.numeric.status,
            "numeric_matches_found",
        )
        self.assertEqual(
            [source.id for source in result.sources_cited],
            ["F1"],
        )
        self.assertTrue(result.human_review_required)
        self.model.ainvoke.assert_awaited_once()

    async def test_repaired_citation_numeric_review(self):
        self.set_model_answer(
            "La razon de tasas fue 9.99 [F1]."
            "\n\nFuentes usadas: []"
        )
        result = await run_ppa_rag(self.request, model=self.model)

        self.assertEqual(
            result.validation.citation_repair.status,
            "repaired",
        )
        self.assertEqual(
            result.validation.numeric.status,
            "requires_review",
        )
        self.assertEqual(result.status, "requires_review")
        self.assertTrue(result.human_review_required)
        self.assertFalse(result.semantic_verified)
        self.model.ainvoke.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
