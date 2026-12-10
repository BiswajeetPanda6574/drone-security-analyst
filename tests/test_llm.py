"""Gemini client tests. A fake transport stands in for the network, so no API key is needed."""

import pytest

from drone_analyst.llm import GeminiClient, describe, image_part, text_part


def ok(text="hello"):
    return 200, {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def err(code, message="x", status="X"):
    return code, {"error": {"code": code, "message": message, "status": status}}


class Fake:
    """Returns scripted responses in order and records every call."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, body))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(fake, **kw):
    return GeminiClient("SECRET-KEY-123", models=("m1", "m2"), transport=fake, sleep=lambda s: None, **kw)


def test_no_key_is_reported_not_crashed():
    r = GeminiClient("").ask_text("hi")
    assert not r.ok and "No Gemini API key" in r.error


def test_success_first_try():
    f = Fake(ok("pong"))
    r = client(f).ask_text("ping")
    assert r.ok and r.text == "pong" and r.model == "m1" and not r.used_backup
    assert describe(r) == "Connected (m1)"


def test_key_goes_in_header_never_in_url():
    f = Fake(ok())
    client(f).ask_text("ping")
    url, headers, _ = f.calls[0]
    assert "SECRET-KEY-123" not in url and headers["x-goog-api-key"] == "SECRET-KEY-123"


def test_503_is_retried_then_succeeds():
    f = Fake(err(503), err(503), ok("recovered"))
    r = client(f).ask_text("ping")
    assert r.ok and r.text == "recovered" and r.model == "m1" and r.attempts == 3


def test_persistent_503_falls_back_to_backup_model_and_says_so():
    f = Fake(err(503), err(503), err(503), ok("from backup"))
    r = client(f).ask_text("ping")
    assert r.ok and r.model == "m2" and r.used_backup
    assert "server busy" in r.tried[0] and "backup model m2" in describe(r)


def test_503_is_never_blamed_on_the_api_key():
    f = Fake(*[err(503, "high demand", "UNAVAILABLE")] * 6)
    r = client(f).ask_text("ping")
    assert not r.ok
    assert "key" not in r.error.lower() and "server busy" in r.error


def test_bad_key_stops_immediately_with_clear_message():
    f = Fake(err(400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT"))
    r = client(f).ask_text("ping")
    assert not r.ok and "key was rejected" in r.error and len(f.calls) == 1


def test_403_is_treated_as_key_problem():
    r = client(Fake(err(403, "forbidden", "PERMISSION_DENIED"))).ask_text("ping")
    assert "key was rejected" in r.error


def test_unknown_model_404_skips_to_next_model():
    f = Fake(err(404, "model not found", "NOT_FOUND"), ok("fine"))
    r = client(f).ask_text("ping")
    assert r.ok and r.model == "m2" and "not available" in r.tried[0]


def test_network_exception_is_retried_and_reported_as_network():
    f = Fake(*[ConnectionError("boom")] * 6)
    r = client(f).ask_text("ping")
    assert not r.ok and "network error" in r.error and "boom" not in r.error


def test_blocked_response_is_reported():
    f = Fake((200, {"promptFeedback": {"blockReason": "SAFETY"}}), ok("second model ok"))
    r = client(f).ask_text("ping")
    assert r.ok and r.model == "m2" and "blocked" in r.tried[0]


def test_error_messages_never_contain_the_key():
    # 418 is not retried or special-cased, so its API message IS included in the error text.
    f = Fake(err(418, "bad request mentioning SECRET-KEY-123"), err(418, "again SECRET-KEY-123"))
    r = client(f).ask_text("ping")
    assert not r.ok and "HTTP 418" in r.error      # proves the message path was exercised
    assert "SECRET-KEY-123" not in r.error and "SECRET-KEY-123" not in " ".join(r.tried)


def test_request_body_has_image_system_prompt_and_json_mode():
    f = Fake(ok("{}"))
    client(f).generate([text_part("describe"), image_part(b"\xff\xd8abc", "image/jpeg")],
                       system="be brief", json_mode=True)
    _, _, body = f.calls[0]
    assert body["systemInstruction"]["parts"][0]["text"] == "be brief"
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/jpeg"
