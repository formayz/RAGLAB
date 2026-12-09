"""Pruebas locales del endpoint RAG sin modelos externos ni credenciales."""

from concurrent.futures import ThreadPoolExecutor
import asyncio
from threading import get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import app


def make_chunks(count=10, document="PPATEXTO.pdf"):
    return [
        {
            "text": f"evidencia de prueba {index}",
            "score": 0.9 - index / 100,
            "metadata": {
                "source": f"C:/docs/{document}",
                "page": index - 1,
                "page_label": str(index),
            },
        }
        for index in range(1, count + 1)
    ]


class RagApiTests(unittest.TestCase):
    def setUp(self):
        app.state.model = object()  # Evita inicializar OpenRouter.
        self.client = TestClient(app)

    def tearDown(self):
        app.state.model = None
        self.client.close()

    def test_returns_ten_real_sources_and_valid_citations(self):
        chunks = make_chunks()

        async def fake_generate(model, payload, context):
            self.assertEqual(payload.question, "¿Qué evidencia hay?")
            self.assertIn("[F10] Documento: PPATEXTO.pdf; página: 10", context)
            return "La evidencia indica esto [F2]. Fuentes usadas: [F2]"

        with patch("api.routes.retrieve_chunks", return_value=chunks), patch(
            "api.routes.generate_rag_answer", side_effect=fake_generate
        ):
            response = self.client.post("/api/rag/chat", json={"question": "¿Qué evidencia hay?"})

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(set(body), {"answer", "abstained", "sources_retrieved", "sources_cited"})
        self.assertFalse(body["abstained"])
        self.assertEqual(len(body["sources_retrieved"]), 10)
        self.assertEqual(body["sources_retrieved"][0]["document"], "PPATEXTO.pdf")
        self.assertEqual(body["sources_retrieved"][0]["page"], "1")
        self.assertEqual(body["sources_retrieved"][0]["similarity"], 0.89)
        self.assertEqual([source["id"] for source in body["sources_cited"]], ["F2"])

    def test_unknown_citation_is_neutralized_and_abstains(self):
        async def fake_generate(model, payload, context):
            return "Respuesta no demostrada [F99]. Fuentes usadas: [F99]"

        with patch("api.routes.retrieve_chunks", return_value=make_chunks()), patch(
            "api.routes.generate_rag_answer", side_effect=fake_generate
        ):
            response = self.client.post("/api/rag/chat", json={"question": "consulta"})

        body = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(body["abstained"])
        self.assertEqual(body["sources_cited"], [])
        self.assertNotIn("[F99]", body["answer"])
        self.assertIn("No existe evidencia suficiente", body["answer"])

    def test_abstention_does_not_claim_retrieved_sources_were_used(self):
        async def fake_generate(model, payload, context):
            return (
                "No existe evidencia suficiente en los fragmentos recuperados. "
                "Fuentes usadas: " + ", ".join(f"[F{index}]" for index in range(1, 11))
            )

        with patch("api.routes.retrieve_chunks", return_value=make_chunks()), patch(
            "api.routes.generate_rag_answer", side_effect=fake_generate
        ):
            response = self.client.post("/api/rag/chat", json={"question": "consulta ajena"})

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["abstained"])
        self.assertEqual(body["sources_cited"], [])
        self.assertEqual(len(body["sources_retrieved"]), 10)
        self.assertNotIn("Fuentes usadas", body["answer"])
        self.assertNotRegex(body["answer"], r"\[F\d+\]")

    def test_mixed_valid_and_invalid_citations_abstain_conservatively(self):
        async def fake_generate(model, payload, context):
            return "Afirmación con [F1] y referencia inventada [F99]."

        with patch("api.routes.retrieve_chunks", return_value=make_chunks()), patch(
            "api.routes.generate_rag_answer", side_effect=fake_generate
        ):
            response = self.client.post("/api/rag/chat", json={"question": "consulta"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["abstained"])
        self.assertEqual(response.json()["sources_cited"], [])

    def test_empty_retrieval_abstains_without_calling_model(self):
        with patch("api.routes.retrieve_chunks", return_value=[]), patch(
            "api.routes.generate_rag_answer"
        ) as generate:
            response = self.client.post("/api/rag/chat", json={"question": "sin evidencia"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["abstained"])
        self.assertEqual(response.json()["sources_retrieved"], [])
        generate.assert_not_called()

    def test_document_filter_is_explicitly_rejected(self):
        with patch("api.routes.retrieve_chunks") as retrieve:
            response = self.client.post(
                "/api/rag/chat",
                json={"question": "consulta", "document_ids": ["otro.pdf"]},
            )
        self.assertEqual(response.status_code, 501)
        self.assertEqual(response.json()["error"]["code"], "document_filter_not_implemented")
        retrieve.assert_not_called()

    def test_history_is_request_scoped_and_concurrent_retrieval_is_off_loop(self):
        observed_pairs = []
        contexts = {}

        def fake_retrieve(query):
            return make_chunks(document=f"{query}.pdf")

        async def tracked_threadpool(func, *args):
            loop_thread = get_ident()

            def call_from_worker():
                observed_pairs.append((loop_thread, get_ident()))
                return func(*args)

            return await asyncio.to_thread(call_from_worker)

        async def fake_generate(model, payload, context):
            contexts[payload.question] = context
            history_user = payload.history[0].user if payload.history else "none"
            self.assertIn(f"historial={history_user}", context)
            return "Respuesta [F1]"

        # Include request-local history in the test context without global chat memory.
        async def isolated_generate(model, payload, context):
            history_user = payload.history[0].user if payload.history else "none"
            context = f"{context}\nhistorial={history_user}"
            return await fake_generate(model, payload, context)

        def send(question, history):
            return self.client.post(
                "/api/rag/chat",
                json={"question": question, "history": history},
            )

        with patch("api.routes.run_in_threadpool", side_effect=tracked_threadpool), patch(
            "api.routes.retrieve_chunks", side_effect=fake_retrieve
        ), patch(
            "api.routes.generate_rag_answer", side_effect=isolated_generate
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(send, "sesion-a", [{"user": "hist-a", "assistant": "resp-a"}])
                second = pool.submit(send, "sesion-b", [{"user": "hist-b", "assistant": "resp-b"}])
                response_a, response_b = first.result(), second.result()

        self.assertEqual(response_a.status_code, 200, response_a.text)
        self.assertEqual(response_b.status_code, 200, response_b.text)
        self.assertNotEqual(contexts["sesion-a"], contexts["sesion-b"])
        self.assertIn("historial=hist-a", contexts["sesion-a"])
        self.assertNotIn("historial=hist-b", contexts["sesion-a"])
        self.assertIn("historial=hist-b", contexts["sesion-b"])
        self.assertNotIn("historial=hist-a", contexts["sesion-b"])
        self.assertTrue(observed_pairs)
        self.assertTrue(all(worker != loop for loop, worker in observed_pairs))

    def test_conventional_chat_remains_unchanged(self):
        class FakeModel:
            async def ainvoke(self, messages):
                return SimpleNamespace(content="respuesta convencional")

        app.state.model = FakeModel()
        response = self.client.post("/api/chat", json={"question": "hola"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": "respuesta convencional", "sources": []})


if __name__ == "__main__":
    unittest.main()