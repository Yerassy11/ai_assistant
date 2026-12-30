import unittest
import httpx2
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from sqlalchemy.exc import OperationalError

from app.ai.llm import get_llm
from app.main import app


class AskTests(unittest.TestCase):
    def setUp(self):
        app.dependency_overrides[get_llm] = lambda: RunnableLambda(
            lambda prompt: AIMessage(content=prompt.to_messages()[-1].content)
        )
        self.addCleanup(app.dependency_overrides.clear)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    @patch("app.api.ask.answer", side_effect=httpx2.ReadError("connection closed"))
    def test_network_error(self, _):
        self.assertEqual(
            self.client.post("/ask", json={"question": "test"}).status_code, 502
        )

    def test_blank_question(self):
        self.assertEqual(
            self.client.post("/ask", json={"question": "  "}).status_code, 422
        )

    @patch("app.services.rag.chunks.has_documents", return_value=False)
    @patch("app.services.rag.embed")
    def test_empty_index(self, embed, _):
        result = self.client.post("/ask", json={"question": "Пароль?"})
        self.assertIn("--index", result.json()["answer"])
        embed.assert_not_called()

    @patch(
        "app.services.rag.chunks.has_documents",
        side_effect=OperationalError(None, None, Exception("secret")),
    )
    def test_db_error(self, _):
        result = self.client.post("/ask", json={"question": "Пароль?"})
        self.assertEqual(result.status_code, 503)
        self.assertNotIn("secret", result.text)

    @patch("app.services.rag.chunks.has_documents", return_value=True)
    @patch("app.services.rag.embed", return_value=[[1.0, 0.0]])
    @patch(
        "app.services.rag.chunks.search",
        return_value=[{"id": 5, "content": "30 минут"}],
    )
    def test_context_and_question(self, lookup, embed, _):
        result = self.client.post("/ask", json={"question": "  Пароль?  "})
        self.assertEqual(result.status_code, 200)
        answer = result.json()["answer"]
        self.assertIn("30 минут", answer)
        self.assertIn("Пароль?", answer)
        self.assertEqual(lookup.call_args.args[1], [1.0, 0.0])
