"""LLM service tests with a mocked HTTP session (no network, no real keys)."""
import pytest
import requests

from config.settings import AppConfig
from core import llm_service as L
from utils.helpers import redact


class FakeResp:
    def __init__(self, status, payload, headers=None):
        self.status_code, self._p, self.headers, self.text = status, payload, headers or {}, str(payload)

    def json(self):
        return self._p


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda s: None)


GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": "Hello!"}]},
                             "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7}}


def svc(provider="gemini", responses=(), **kw):
    cfg = AppConfig(provider=provider, api_key="AIzaFAKEKEYFAKEKEYFAKEKEY123", **kw)
    return L.LLMService(cfg, session=FakeSession(responses))


def test_gemini_success_parses_text_tokens_and_hides_thoughts():
    s = svc(responses=[FakeResp(200, GEMINI_OK)])
    r = s.generate("Hi")
    assert r.text == "Hello!" and r.total_tokens == 7 and r.prompt_tokens == 5 and not r.is_demo
    method, url, kw = s.http.calls[0]
    assert url.endswith(":generateContent") and kw["headers"]["x-goog-api-key"].startswith("AIza")
    assert "key=" not in url                      # key goes in a header, never in the URL


def test_retry_on_rate_limit_then_success():
    s = svc(responses=[FakeResp(429, {"error": {"message": "Resource exhausted"}}), FakeResp(200, GEMINI_OK)])
    assert s.generate("Hi").text == "Hello!" and len(s.http.calls) == 2


def test_rate_limit_exhausted():
    s = svc(responses=[FakeResp(429, {"error": {"message": "quota"}})] * 3)
    with pytest.raises(L.RateLimitError):
        s.generate("Hi")


@pytest.mark.parametrize("status,msg,exc", [
    (404, "models/foo is not found", L.InvalidModelError),
    (400, "API key not valid. Please pass a valid API key.", L.AuthenticationError),
    (403, "permission denied", L.AuthenticationError),
    (400, "Invalid argument", L.LLMError),
])
def test_error_mapping(status, msg, exc):
    with pytest.raises(exc):
        svc(responses=[FakeResp(status, {"error": {"message": msg}})]).generate("Hi")


def test_timeout_and_connection_errors():
    with pytest.raises(L.LLMTimeoutError):
        svc(responses=[requests.Timeout()] * 3).generate("Hi")
    with pytest.raises(L.ProviderUnavailableError):
        svc(responses=[requests.ConnectionError()] * 3).generate("Hi")


def test_temperature_rejected_is_retried_without_it():
    s = svc(responses=[FakeResp(400, {"error": {"message": "temperature is not supported for this model"}}),
                       FakeResp(200, GEMINI_OK)])
    assert s.generate("Hi").text == "Hello!"
    assert "temperature" not in s.http.calls[1][2]["json"]["generationConfig"]


def test_blocked_and_empty_responses():
    with pytest.raises(L.EmptyResponseError):
        svc(responses=[FakeResp(200, {"promptFeedback": {"blockReason": "SAFETY"}})]).generate("Hi")
    with pytest.raises(L.EmptyResponseError):
        svc(responses=[FakeResp(200, {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]})]).generate("Hi")


def test_missing_key_and_safe_generate():
    s = L.LLMService(AppConfig(provider="gemini"))
    with pytest.raises(L.MissingAPIKeyError):
        s.generate("Hi")
    r = s.safe_generate("Hi")
    assert not r.ok and r.error_type == "MissingAPIKeyError" and "API key" in r.error


def test_openai_success_and_param_fallback():
    ok = {"choices": [{"message": {"content": "Hi there"}, "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
    s = svc("openai", [FakeResp(400, {"error": {"message": "Unsupported parameter: 'temperature'"}}), FakeResp(200, ok)],
            model="gpt-5-mini")
    r = s.generate("Hi")
    assert r.text == "Hi there" and r.total_tokens == 5
    assert s.http.calls[1][2]["headers"]["Authorization"].startswith("Bearer ")


def test_ollama_success_and_not_running():
    ok = {"message": {"content": "local answer"}, "prompt_eval_count": 4, "eval_count": 6, "done_reason": "stop"}
    r = L.LLMService(AppConfig(provider="ollama", model="llama3.2"), session=FakeSession([FakeResp(200, ok)])).generate("Hi")
    assert r.text == "local answer" and r.total_tokens == 10
    s = L.LLMService(AppConfig(provider="ollama", model="llama3.2"), session=FakeSession([requests.ConnectionError()] * 3))
    with pytest.raises(L.ProviderUnavailableError) as exc:
        s.generate("Hi")
    assert "ollama serve" in exc.value.user_message


def test_demo_is_labelled_deterministic_and_offline():
    s = L.LLMService(AppConfig(provider="demo"))
    a, b = s.generate("Explain recursion in bullet points"), s.generate("Explain recursion in bullet points")
    assert a.is_demo and a.text.startswith(L.DEMO_BANNER) and a.text == b.text
    assert "- Point" in a.text
    assert s.generate("x y z", seed=1).text != s.generate("x y z words long enough", seed=2).text


def test_list_models_gemini():
    payload = {"models": [{"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
                          {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]}]}
    assert svc(responses=[FakeResp(200, payload)]).list_models() == ["gemini-3.5-flash"]


def test_redaction():
    text = "key=AIzaSyA1234567890abcdefghijklmnop and sk-abcdefghijklmnopqrstu Authorization: Bearer xyz"
    out = redact(text)
    assert "AIzaSy" not in out and "sk-abc" not in out and "xyz" not in out


def test_daily_quota_not_retried_and_retry_delay_parsed():
    daily = FakeResp(429, {"error": {"message": "Quota exceeded for metric: generate_content_free_tier_requests, "
                                                "limit: 250, quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"}})
    s = svc(responses=[daily, FakeResp(200, GEMINI_OK)])
    with pytest.raises(L.DailyQuotaError):
        s.generate("Hi")
    assert len(s.http.calls) == 1
    r = FakeResp(429, {"error": {"message": "rate", "details": [{"@type": "RetryInfo", "retryDelay": "36s"}]}})
    assert L._retry_after(r) == 37.0


def test_request_pacing(monkeypatch):
    slept = []
    monkeypatch.setattr(L.time, "sleep", lambda s: slept.append(s))
    s = svc(responses=[FakeResp(200, GEMINI_OK), FakeResp(200, GEMINI_OK)], request_delay=5)
    s.generate("a"); s.generate("b")
    assert slept and 4 < slept[-1] <= 5
