"""Pruebas aisladas de API; ningún caso contacta al proveedor real."""

import asyncio
import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from openai import APIConnectionError, AuthenticationError, RateLimitError

from api.app import app
from api.schemas import ChatRequest


class ApiTests(unittest.TestCase):
    def setUp(self):
        class FakeModel:
            def __init__(self):
                self.calls = []
                self.content = "respuesta"

            async def ainvoke(self, messages):
                self.calls.append(messages)
                return SimpleNamespace(content=self.content)

        self.model = FakeModel()
        app.state.model = self.model
        self.client = TestClient(app)

    def tearDown(self):
        app.state.model = None
        self.client.close()

    def test_health_does_not_read_key_or_initialize_model(self):
        with patch("api.routes.load_model_settings", side_effect=AssertionError):
            self.assertEqual(self.client.get("/api/health").json(), {"status": "ok", "service": "RAGLAB"})

    def test_chat_preserves_order_and_isolates_requests(self):
        response = self.client.post("/api/chat", json={"question": " actual ", "history": [{"user": " u ", "assistant": " a "}]})
        second = self.client.post("/api/chat", json={"question": "otra"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": "respuesta", "sources": []})
        self.assertEqual([(type(message).__name__, message.content) for message in self.model.calls[0]], [
            ("HumanMessage", "u"), ("AIMessage", "a"), ("HumanMessage", "actual")
        ])
        self.assertEqual([(type(message).__name__, message.content) for message in self.model.calls[1]], [("HumanMessage", "otra")])
        self.assertEqual(second.status_code, 200)

    def test_schema_limits_and_rejections(self):
        ChatRequest(question="x" * 8000, history=[{"user": "u", "assistant": "a"}] * 10)
        for body in (
            {"question": "x" * 8001}, {"question": "   "}, {"question": 4},
            {"question": "x", "extra": 1}, {"question": "x", "history": [{}]},
            {"question": "x", "history": [{"user": "u", "assistant": "a", "extra": 1}]},
            {"question": "x", "history": [{"user": "u"}]},
            {"question": "x", "history": [{"user": " ", "assistant": "a"}]},
            {"question": "x", "history": [{"user": 2, "assistant": "a"}]},
            {"question": "x", "history": [{"user": "u", "assistant": "a"}] * 11},
        ):
            with self.subTest(body=str(body)[:60]), patch("api.routes.generate_answer") as provider:
                response = self.client.post("/api/chat", json=body)
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(set(response.json()), {"error"})
                provider.assert_not_called()

    def test_provider_errors_are_mapped_without_exposing_secret(self):
        secret = "sk-test-secret"
        error_cases = [
            (RuntimeError(secret), 503, "configuration_error"),
            (AuthenticationError("invalid", response=__import__("httpx").Response(401, request=__import__("httpx").Request("POST", "https://provider")), body=None), 503, "provider_authentication_error"),
            (RateLimitError("quota", response=__import__("httpx").Response(429, request=__import__("httpx").Request("POST", "https://provider")), body=None), 503, "provider_quota_error"),
            (APIConnectionError(request=__import__("httpx").Request("POST", "https://provider")), 502, "provider_connection_error"),
            (asyncio.TimeoutError(), 504, "provider_timeout"),
            (__import__("httpx").ReadTimeout("timeout", request=__import__("httpx").Request("POST", "https://provider")), 504, "provider_timeout"),
            (ValueError(secret), 502, "provider_invalid_response"),
        ]
        for exception, status, code in error_cases:
            with self.subTest(code=code), patch("api.routes.generate_answer", side_effect=exception):
                app.state.model = object()
                response = self.client.post("/api/chat", json={"question": "hola"})
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json()["error"]["code"], code)
                self.assertNotIn(secret, response.text)

    def test_empty_provider_answer_and_missing_configuration(self):
        self.model.content = " \n "
        response = self.client.post("/api/chat", json={"question": "hola"})
        self.assertEqual(response.status_code, 502)
        self.model.content = {"unexpected": "shape"}
        response = self.client.post("/api/chat", json={"question": "hola"})
        self.assertEqual(response.status_code, 502)
        app.state.model = None
        with patch("api.routes.load_model_settings", side_effect=RuntimeError("no key")):
            response = self.client.post("/api/chat", json={"question": "hola"})
        self.assertEqual(response.status_code, 503)

    def test_cors_allowlist_and_import_without_console(self):
        allowed = self.client.options("/api/chat", headers={"Origin": "http://localhost:8000", "Access-Control-Request-Method": "POST"})
        denied = self.client.options("/api/chat", headers={"Origin": "https://example.com", "Access-Control-Request-Method": "POST"})
        self.assertEqual(allowed.headers.get("access-control-allow-origin"), "http://localhost:8000")
        loopback = self.client.options("/api/chat", headers={"Origin": "http://127.0.0.1:8000", "Access-Control-Request-Method": "POST"})
        self.assertEqual(loopback.headers.get("access-control-allow-origin"), "http://127.0.0.1:8000")
        self.assertNotIn("access-control-allow-origin", denied.headers)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            __import__("importlib").reload(__import__("api.app", fromlist=["app"]))
        self.assertEqual(output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()