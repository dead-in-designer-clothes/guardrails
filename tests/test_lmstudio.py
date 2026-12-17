import json
import unittest
import urllib.error

from guardrail.lmstudio import LMStudioClient, LMStudioError


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class FakeOpener:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.request = None
        self.timeout = None

    def __call__(self, request, timeout):
        self.request = request
        self.timeout = timeout
        if self.error is not None:
            raise self.error
        return FakeResponse(self.response)


class LMStudioClientTest(unittest.TestCase):
    def test_chat_sends_openai_compatible_request(self):
        opener = FakeOpener({"choices": [{"message": {"content": "pong"}}]})
        client = LMStudioClient(model="test-model", timeout=12.5, opener=opener)

        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "test", "strict": True, "schema": {"type": "object"}},
        }
        text = client.chat(
            [{"role": "user", "content": "ping"}],
            response_format=response_format,
        )

        self.assertEqual(text, "pong")
        self.assertEqual(opener.request.full_url, "http://127.0.0.1:1234/v1/chat/completions")
        self.assertEqual(opener.timeout, 12.5)
        payload = json.loads(opener.request.data)
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["messages"][0]["content"], "ping")
        self.assertEqual(payload["response_format"], response_format)

    def test_http_error_becomes_explicit_client_error(self):
        error = urllib.error.HTTPError("http://127.0.0.1", 500, "boom", None, None)
        client = LMStudioClient(opener=FakeOpener(error=error))
        with self.assertRaises(LMStudioError):
            client.chat([{"role": "user", "content": "ping"}])

    def test_network_error_becomes_explicit_client_error(self):
        error = urllib.error.URLError("offline")
        client = LMStudioClient(opener=FakeOpener(error=error))
        with self.assertRaises(LMStudioError):
            client.chat([{"role": "user", "content": "ping"}])

    def test_missing_content_is_rejected(self):
        opener = FakeOpener({"choices": []})
        client = LMStudioClient(opener=opener)
        with self.assertRaises(LMStudioError):
            client.chat([{"role": "user", "content": "ping"}])

    def test_empty_content_is_rejected(self):
        opener = FakeOpener({"choices": [{"message": {"content": "  "}}]})
        client = LMStudioClient(opener=opener)
        with self.assertRaises(LMStudioError):
            client.chat([{"role": "user", "content": "ping"}])


if __name__ == "__main__":
    unittest.main()
