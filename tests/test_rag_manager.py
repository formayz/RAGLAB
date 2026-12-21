"""Pruebas locales del gestor MultiRAG sin servicios externos."""

import asyncio
import unittest
from unittest.mock import AsyncMock

from api.schemas import RAGChatRequest
from api.rag_schemas_ppa import PPARAGResponse
from api.rag_manager import (
    KnowledgeBase,
    MultiRAGManager,
    UnknownKnowledgeBaseError,
    UnavailableKnowledgeBaseError,
    create_multirag_manager,
)
from api.rag_wrapper import run_ppa_rag


ABSTENTION = (
    "No existe evidencia suficiente "
    "en los fragmentos recuperados."
)


def make_response(answer, document):
    source = {
        "id": "F1",
        "document": document,
        "page": "1",
        "similarity": 0.95,
    }

    return PPARAGResponse(
        answer=answer,
        abstained=False,
        status="validated_with_limitations",
        sources_retrieved=[source],
        sources_cited=[source],
    )


class MultiRAGManagerTests(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):
        self.blue = AsyncMock(
            return_value=make_response(
                "Codigo AZUL [F1].",
                "azul.pdf",
            )
        )

        self.green = AsyncMock(
            return_value=make_response(
                "Codigo VERDE [F1].",
                "verde.pdf",
            )
        )

        self.disabled = AsyncMock()

        self.manager = MultiRAGManager([
            KnowledgeBase(
                "azul", "AZUL", "Prueba azul",
                True, self.blue,
            ),
            KnowledgeBase(
                "verde", "VERDE", "Prueba verde",
                True, self.green,
            ),
            KnowledgeBase(
                "disabled", "Deshabilitada",
                "Prueba", False, self.disabled,
            ),
        ])

        self.request = RAGChatRequest(
            question="Cual es el codigo?"
        )

    async def test_01_registry(self):
        bases = self.manager.list_bases()

        self.assertEqual(
            [base["id"] for base in bases],
            ["azul", "verde", "disabled"],
        )

        self.assertFalse(bases[2]["enabled"])
        self.assertNotIn("handler", bases[0])

    async def test_02_blue_exclusive(self):
        response = await self.manager.query(
            "azul", self.request
        )

        self.assertIn("AZUL", response.answer)
        self.assertEqual(
            response.sources_cited[0].document,
            "azul.pdf",
        )

        self.blue.assert_awaited_once()
        self.green.assert_not_called()
        self.disabled.assert_not_called()

    async def test_03_green_exclusive(self):
        response = await self.manager.query(
            "verde", self.request
        )

        self.assertIn("VERDE", response.answer)
        self.assertEqual(
            response.sources_cited[0].document,
            "verde.pdf",
        )

        self.green.assert_awaited_once()
        self.blue.assert_not_called()

    async def test_04_switch_base(self):
        first = await self.manager.query(
            "azul", self.request
        )

        second = await self.manager.query(
            "verde", self.request
        )

        self.assertNotIn("VERDE", first.answer)
        self.assertNotIn("AZUL", second.answer)

        self.blue.assert_awaited_once()
        self.green.assert_awaited_once()

    async def test_05_unknown_base(self):
        with self.assertRaises(
            UnknownKnowledgeBaseError
        ):
            await self.manager.query(
                "inexistente", self.request
            )

        self.blue.assert_not_called()
        self.green.assert_not_called()

    async def test_06_disabled_base(self):
        with self.assertRaises(
            UnavailableKnowledgeBaseError
        ):
            await self.manager.query(
                "disabled", self.request
            )

        self.disabled.assert_not_called()
        self.blue.assert_not_called()
        self.green.assert_not_called()

    async def test_07_history_isolation(self):
        request = RAGChatRequest(
            question="Consulta nueva",
            history=[
                {
                    "user": "Consulta AZUL",
                    "assistant": "Respuesta AZUL",
                }
            ],
        )

        await self.manager.query("verde", request)

        forwarded = self.green.await_args.args[0]

        self.assertEqual(forwarded.history, [])
        self.assertEqual(
            forwarded.question,
            request.question,
        )
        self.assertEqual(len(request.history), 1)

    async def test_08_no_fallback_on_abstention(self):
        self.blue.return_value = PPARAGResponse(
            answer=ABSTENTION,
            abstained=True,
            status="abstained",
        )

        response = await self.manager.query(
            "azul", self.request
        )

        self.assertTrue(response.abstained)
        self.assertEqual(response.answer, ABSTENTION)
        self.assertEqual(response.sources_cited, [])
        self.green.assert_not_called()

    async def test_09_no_fallback_on_error(self):
        self.blue.side_effect = RuntimeError(
            "Error simulado"
        )

        with self.assertRaises(RuntimeError):
            await self.manager.query(
                "azul", self.request
            )

        self.green.assert_not_called()

    async def test_10_concurrent_isolation(self):
        blue, green = await asyncio.gather(
            self.manager.query(
                "azul", self.request
            ),
            self.manager.query(
                "verde", self.request
            ),
        )

        self.assertEqual(
            blue.sources_retrieved[0].document,
            "azul.pdf",
        )

        self.assertEqual(
            green.sources_retrieved[0].document,
            "verde.pdf",
        )

    async def test_11_document_filter_rejected(self):
        request = RAGChatRequest(
            question="Consulta",
            document_ids=["otro.pdf"],
        )

        with self.assertRaises(ValueError):
            await self.manager.query(
                "azul", request
            )

        self.blue.assert_not_called()

    async def test_12_duplicate_base_rejected(self):
        base = KnowledgeBase(
            "azul", "AZUL", "Prueba",
            True, self.blue,
        )

        with self.assertRaises(ValueError):
            MultiRAGManager([base, base])

    async def test_13_invalid_identifier(self):
        for base_id in ["", " azul", "verde "]:
            with self.subTest(base_id=base_id):
                with self.assertRaises(ValueError):
                    MultiRAGManager([
                        KnowledgeBase(
                            base_id, "Prueba",
                            "Prueba", True, self.blue,
                        )
                    ])

    async def test_14_registry_restart(self):
        first = create_multirag_manager()
        second = create_multirag_manager()

        self.assertIsNot(first, second)
        self.assertEqual(
            first.list_bases(),
            second.list_bases(),
        )

    async def test_15_real_ppa_registration(self):
        from api.rag_sanidad import run_sanidad_rag

        manager = create_multirag_manager()

        self.assertIs(
            manager.get_base("ppa").handler,
            run_ppa_rag,
        )

        self.assertIs(
            manager.get_base("ppa_sanidad").handler,
            run_sanidad_rag,
        )

        self.assertEqual(
            [base["id"] for base in manager.list_bases()],
            ["ppa", "ppa_sanidad"],
        )

        self.assertTrue(
            all(base["enabled"] for base in manager.list_bases())
        )

        self.assertIsNot(
            manager.get_base("ppa").handler,
            manager.get_base("ppa_sanidad").handler,
        )


if __name__ == "__main__":
    unittest.main()
