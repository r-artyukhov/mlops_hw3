import json

import httpx
import pytest

from nimbus.provider import Embeddings, Provider, ProviderOutputLimit
from nimbus.settings import config


class Log:
    def __init__(self):
        self.rows = []

    def event(self, name, data):
        self.rows.append((name, data))


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_provider_retries(status):
    calls = []

    def handler(request):
        calls.append(request)
        payload = json.loads(request.content)
        assert request.url.path == "/api/chat"
        assert "authorization" not in request.headers
        assert payload["think"] is True
        assert payload["options"]["num_ctx"] == 8192
        assert "format" not in payload
        assert "get_account" in {tool["function"]["name"] for tool in payload["tools"]}
        assert "create_ticket" not in {tool["function"]["name"] for tool in payload["tools"]}
        if len(calls) == 1:
            return httpx.Response(status)
        return httpx.Response(200, json={"message": {"content": '{"tool":"answer","arguments":{}}'},
                                         "done": True, "prompt_eval_count": 10, "eval_count": 5})

    recorder = Log()
    result = [value async for value in Provider(httpx.MockTransport(handler)).complete([], config(), recorder)]
    assert result[0].tool == "answer"
    assert len(calls) == 2
    assert any(row[1].get("retry") for row in recorder.rows)


async def test_timeout_bounded():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("timeout")

    with pytest.raises(httpx.ReadTimeout):
        async for _ in Provider(httpx.MockTransport(handler)).complete([], config(), Log()):
            pass
    assert len(calls) == 3


async def test_invalid_tool_call_is_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"message": {"tool_calls": [
            {"function": {"name": "get_account", "arguments": "invalid"}}]}, "done": True})

    with pytest.raises(ValueError):
        async for _ in Provider(httpx.MockTransport(handler)).complete([], config(), Log()):
            pass
    assert len(calls) == 1


class BrokenStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'{"message":{"content":"hello"},"done":false}\n'
        raise httpx.ReadError("stream lost")


async def test_multiple_native_tool_calls():
    calls = [{"function": {"name": "get_account", "arguments": {}}},
             {"function": {"name": "get_service_status", "arguments": {"service_id": "upload"}}}]
    provider = Provider(httpx.MockTransport(lambda request: httpx.Response(
        200, json={"message": {"tool_calls": calls}, "done": True})))
    actions = [action async for action in provider.complete([], config(), Log())]
    assert [action.tool for action in actions] == ["get_account", "get_service_status"]
    assert actions[1].arguments == {"service_id": "upload"}


async def test_empty_native_response_is_error():
    provider = Provider(httpx.MockTransport(lambda request: httpx.Response(
        200, json={"message": {"content": ""}, "done": True})))
    with pytest.raises(ValueError, match="Empty model response"):
        async for _ in provider.complete([], config(), Log()):
            pass


async def test_partial_stream_never_restarted():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, stream=BrokenStream())

    fragments = []
    with pytest.raises(httpx.ReadError):
        async for fragment in Provider(httpx.MockTransport(handler)).complete([], config(), Log(), streaming=True):
            fragments.append(fragment)
    assert fragments == ["hello"] and len(calls) == 1


async def test_stream_usage_and_ttft():
    stream = '{"message":{"thinking":"hidden","content":""},"done":false}\n'
    stream += '{"message":{"content":"hello"},"done":false}\n'
    stream += '{"done":true,"prompt_eval_count":10,"eval_count":2}\n'
    provider = Provider(httpx.MockTransport(lambda request: httpx.Response(200, text=stream)))
    recorder = Log()
    fragments = [fragment async for fragment in provider.complete([], config(), recorder, streaming=True)]
    assert fragments == ["hello"]
    result = recorder.rows[-1][1]
    assert result["ttft"] is not None and result["usage"]["completion_tokens"] == 2
    assert result["cost"] is None


async def test_output_limit_is_not_success():
    stream = '{"message":{"content":"partial"},"done":true,"done_reason":"length"}\n'
    provider = Provider(httpx.MockTransport(lambda request: httpx.Response(200, text=stream)))
    with pytest.raises(ProviderOutputLimit):
        async for _ in provider.complete([], config(), Log(), streaming=True):
            pass


async def test_incomplete_stream_is_error():
    provider = Provider(httpx.MockTransport(lambda request: httpx.Response(
        200, text='{"message":{"content":"partial"},"done":false}\n')))
    with pytest.raises(ValueError, match="without completion"):
        async for _ in provider.complete([], config(), Log(), streaming=True):
            pass


async def test_health_checks_both_models(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "qwen3:8b")
    monkeypatch.setenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    provider = Provider(httpx.MockTransport(lambda request: httpx.Response(
        200, json={"models": [{"name": "qwen3:8b"}]})))
    health = await provider.health()
    assert health["available"] and not health["embeddings_available"]


async def test_native_embeddings(monkeypatch):
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1024")

    def handler(request):
        assert request.url.path == "/api/embed"
        assert json.loads(request.content)["input"] == ["text"]
        return httpx.Response(200, json={"embeddings": [[0.0] * 1024]})

    embeddings = Embeddings(httpx.MockTransport(handler))
    assert len((await embeddings.encode(["text"]))[0]) == 1024
    assert await embeddings.encode([]) == []


async def test_wrong_embedding_dimensions(monkeypatch):
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1024")
    embeddings = Embeddings(httpx.MockTransport(lambda request: httpx.Response(
        200, json={"embeddings": [[0.0]]})))
    with pytest.raises(ValueError, match="dimensions"):
        await embeddings.encode(["text"])


async def test_thinking_is_taken_from_configuration():
    def handler(request):
        assert json.loads(request.content)["think"] is False
        return httpx.Response(200, json={"message": {"content": '{"tool":"answer","arguments":{}}'}, "done": True})

    recorder = Log()
    async for _ in Provider(httpx.MockTransport(handler)).complete([], {**config(), "think": False}, recorder):
        pass
    assert recorder.rows[0][1]["think"] is False
