"""Pruebas de integracion HTTP MultiRAG sin proveedores externos."""

import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from api.app import app
from api.rag_manager import (
    KnowledgeBase,
    MultiRAGManager,
)
from api.rag_schemas_ppa import PPARAGResponse


def make_response(color):
    source = {
        "id": "F1",
        "document": f"{color.lower()}.pdf",
        "page": "1",
        "similarity": 0.95,
        "section": "Resultados",
        "element_type": "table",
        "retrieval_method": "vector",
    }

    return PPARAGResponse(
        answer=f"Codigo {color} [F1].",
        abstained=False,
        status="requires_review",
        sources_retrieved=[source],
        sources_cited=[source],
        semantic_verified=False,
        human_review_required=True,
        warnings=["Revision humana requerida."],
    )


class MultiRAGApiTests(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)

        self.blue = AsyncMock(
            return_value=make_response("AZUL")
        )

        self.green = AsyncMock(
            return_value=make_response("VERDE")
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

        self.patcher = patch(
            "api.multirag_routes.multirag_manager",
            self.manager,
        )

        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.client.close)

    def query(self, base_id, **kwargs):
        payload = {
            "question": "Cual es el codigo?"
        }

        payload.update(kwargs)

        return self.client.post(
            f"/api/rag/bases/{base_id}/chat",
            json=payload,
        )

    def assert_no_handlers_called(self):
        self.blue.assert_not_called()
        self.green.assert_not_called()
        self.disabled.assert_not_called()

    def test_01_list_bases(self):
        response = self.client.get(
            "/api/rag/bases"
        )

        self.assertEqual(response.status_code, 200)

        bases = response.json()["bases"]

        self.assertEqual(
            [base["id"] for base in bases],
            ["azul", "verde", "disabled"],
        )

        self.assertFalse(bases[2]["enabled"])
        self.assertNotIn("handler", bases[0])
        self.assert_no_handlers_called()

    def test_02_blue_exclusive(self):
        response = self.query("azul")

        self.assertEqual(response.status_code, 200)

        body = response.json()

        self.assertIn("AZUL", body["answer"])

        self.assertEqual(
            body["sources_cited"][0]["document"],
            "azul.pdf",
        )

        self.blue.assert_awaited_once()
        self.green.assert_not_called()

    def test_03_green_exclusive(self):
        response = self.query("verde")

        self.assertEqual(response.status_code, 200)

        body = response.json()

        self.assertIn("VERDE", body["answer"])

        self.assertEqual(
            body["sources_cited"][0]["document"],
            "verde.pdf",
        )

        self.green.assert_awaited_once()
        self.blue.assert_not_called()

    def test_04_switch_base(self):
        blue = self.query("azul")
        green = self.query("verde")

        self.assertEqual(blue.status_code, 200)
        self.assertEqual(green.status_code, 200)

        self.assertNotIn(
            "VERDE", blue.json()["answer"]
        )

        self.assertNotIn(
            "AZUL", green.json()["answer"]
        )

    def test_05_unknown_base(self):
        response = self.query("inexistente")

        self.assertEqual(response.status_code, 404)

        self.assertEqual(
            response.json()["error"]["code"],
            "knowledge_base_not_found",
        )

        self.assert_no_handlers_called()

    def test_06_disabled_base(self):
        response = self.query("disabled")

        self.assertEqual(response.status_code, 503)

        self.assertEqual(
            response.json()["error"]["code"],
            "knowledge_base_unavailable",
        )

        self.assert_no_handlers_called()

    def test_07_history_isolation(self):
        response = self.query(
            "verde",
            history=[
                {
                    "user": "Consulta AZUL",
                    "assistant": "Respuesta AZUL",
                }
            ],
        )

        self.assertEqual(response.status_code, 200)

        forwarded = self.green.await_args.args[0]

        self.assertEqual(forwarded.history, [])
        self.blue.assert_not_called()

    def test_08_abstention_no_fallback(self):
        self.blue.return_value = PPARAGResponse(
            answer=(
                "No existe evidencia suficiente "
                "en los fragmentos recuperados."
            ),
            abstained=True,
            status="abstained",
        )

        response = self.query("azul")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["abstained"])

        self.assertEqual(
            response.json()["sources_cited"],
            [],
        )

        self.green.assert_not_called()

    def test_09_internal_error_no_fallback(self):
        self.blue.side_effect = RuntimeError(
            "Detalle interno simulado"
        )

        response = self.query("azul")

        self.assertEqual(response.status_code, 500)

        self.assertEqual(
            response.json()["error"]["code"],
            "multirag_internal_error",
        )

        self.assertNotIn(
            "Detalle interno simulado",
            response.text,
        )

        self.green.assert_not_called()

    def test_10_document_filter_rejected(self):
        response = self.query(
            "azul",
            document_ids=["otro.pdf"],
        )

        self.assertEqual(response.status_code, 501)

        self.assertEqual(
            response.json()["error"]["code"],
            "document_filter_not_implemented",
        )

        self.assert_no_handlers_called()

    def test_11_invalid_request(self):
        response = self.client.post(
            "/api/rag/bases/azul/chat",
            json={},
        )

        self.assertEqual(response.status_code, 422)
        self.assert_no_handlers_called()

    def test_12_scientific_metadata_preserved(self):
        response = self.query("azul")

        self.assertEqual(response.status_code, 200)

        body = response.json()

        self.assertEqual(
            body["status"], "requires_review"
        )

        self.assertFalse(body["semantic_verified"])
        self.assertTrue(body["human_review_required"])
        self.assertIn("validation", body)
        self.assertIn("agent", body)
        self.assertIn("model", body)

        self.assertEqual(
            body["sources_cited"][0]["section"],
            "Resultados",
        )

        self.assertEqual(
            body["sources_cited"][0]["element_type"],
            "table",
        )

        self.assertEqual(
            body["sources_cited"][0]["retrieval_method"],
            "vector",
        )

        self.assertIn(
            "Revision humana requerida.",
            body["warnings"],
        )

    def test_13_real_catalog(self):
        from api.rag_manager import multirag_manager

        with patch(
            "api.multirag_routes.multirag_manager",
            multirag_manager,
        ):
            response = self.client.get(
                "/api/rag/bases"
            )

        self.assertEqual(response.status_code, 200)

        bases = response.json()["bases"]

        self.assertEqual(
            [base["id"] for base in bases],
            ["ppa", "ppa_sanidad"],
        )

        self.assertEqual(len(bases), 2)

        self.assertTrue(
            all(base["enabled"] for base in bases)
        )

        self.assertEqual(
            bases[0]["name"],
            "PPA - Epidemiologia",
        )

        self.assertEqual(
            bases[1]["name"],
            "PPA - Sanidad Animal",
        )

        self.assertTrue(
            all(base["description"] for base in bases)
        )

    def test_14_original_endpoints_preserved(self):
        paths = app.openapi()["paths"]

        self.assertIn(
            "get", paths["/api/health"]
        )

        self.assertIn(
            "post", paths["/api/chat"]
        )

        self.assertIn(
            "post", paths["/api/rag/chat"]
        )

    def test_15_cors_compatibility(self):
        response = self.client.options(
            "/api/rag/bases/azul/chat",
            headers={
                "Origin": "http://localhost:8000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers":
                    "content-type",
            },
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.headers[
                "access-control-allow-origin"
            ],
            "http://localhost:8000",
        )

        self.assert_no_handlers_called()


if __name__ == "__main__":
    unittest.main()
