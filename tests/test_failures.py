import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from nimbus.app import create_app
from nimbus.auth import Identity
from nimbus.db import Database
from nimbus.domain import create_app as create_domain, seed_domain, write_ticket
from nimbus.models import Conversation, Request
from nimbus.schemas import CreateTicket
from nimbus.settings import config
from tests.conftest import ask, events
from tests.fakes import FakeEmbeddings, ScriptedProvider


def test_restart_persists_memory_and_history(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKEN_ALICE", "restart-alice-token")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    database = Database("sqlite:///" + str(tmp_path / "restart.db"))
    database.initialize()
    app = create_app(database, ScriptedProvider(), FakeEmbeddings())
    with TestClient(app, headers={"Authorization": "Bearer restart-alice-token"}) as client:
        assert client.put("/memory/os", json={"value": "Linux"}).status_code == 200
        conversation, _ = ask(client)
        with database.session() as session:
            session.add(Request(id="abandoned", space="live", user_id="alice", conversation_id=conversation,
                                key="interrupted", content_hash="hash", input="interrupted", config=config(), started=1,
                                state="running", output="partial", metrics={}))
            session.get(Conversation, conversation).active_request = "abandoned"
    database.engine.dispose()
    reopened = Database("sqlite:///" + str(tmp_path / "restart.db"))
    fresh = create_app(reopened, ScriptedProvider(), FakeEmbeddings())
    with TestClient(fresh, headers={"Authorization": "Bearer restart-alice-token"}) as client:
        assert client.get("/memory", params={"query": "OS"}).json()[0]["value"] == "Linux"
        assert len(client.get(f"/conversations/{conversation}").json()) == 1
        assert client.get("/requests/abandoned").json()["state"] == "error"
        assert ask(client, key="after", conversation=conversation)[1].status_code == 200
    reopened.engine.dispose()


def test_seed_keeps_new_ticket(system):
    _, _, _, _, database = system
    identity = Identity("alice", "aurora", "user")
    body = CreateTicket(service_id="upload", subject="New", description="text", proposal_id="proposal", idempotency_key="key")
    ticket = write_ticket(database, identity, body)
    seed_domain(database)
    assert write_ticket(database, identity, body)["ticket_id"] == ticket["ticket_id"]
    body.description = "Changed"
    with pytest.raises(Exception) as error:
        write_ticket(database, identity, body)
    assert error.value.status_code == 409


def test_vector_failure_ends_request(system, monkeypatch):
    app, client, _, provider, _ = system

    async def broken(*arguments):
        raise RuntimeError("Vector store unavailable")

    monkeypatch.setattr(app.state.retrieval, "search", broken)
    provider.actions = [{"tool": "search_knowledge", "arguments": {"query": "лимиты"}}]
    conversation, response = ask(client)
    assert events(response)[-1]["data"]["state"] == "error"
    assert client.get(f"/conversations/{conversation}").json() == []
    assert app.state.running == 0


def test_http_tool_failure_is_explicit(system):
    app, client, _, provider, _ = system
    app.state.agent.transport = httpx.MockTransport(lambda request: httpx.Response(503))
    provider.actions = [{"tool": "get_account", "arguments": {}}]
    _, response = ask(client)
    request_id = events(response)[0]["data"]["request_id"]
    trace = client.get(f"/requests/{request_id}/trace").json()
    assert len([row for row in trace if row["name"] == "tool.retry"]) == 3
    assert any(row["name"] == "tool.error" for row in trace)


async def test_disconnect_cancels_agent(system):
    app, _, _, provider, database = system
    waiting = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow(messages, settings, recorder, streaming=False):
        if streaming:
            yield "Первый текст"
            waiting.set()
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()
        else:
            from nimbus.schemas import Action
            yield Action(tool="answer", arguments={})

    provider.complete = slow
    conversation_id = "disconnect-conversation"
    with database.session() as session:
        session.add(Conversation(id=conversation_id, space="live", user_id="alice"))
    payload = json.dumps({"text": "hello", "idempotency_key": "disconnect"}).encode()
    received = False
    sent = []

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await waiting.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": f"/conversations/{conversation_id}/messages",
             "raw_path": f"/conversations/{conversation_id}/messages".encode(), "query_string": b"",
             "headers": [(b"authorization", b"Bearer test-token-alice"), (b"content-type", b"application/json")],
             "client": ("127.0.0.1", 1), "server": ("localhost", 8000), "root_path": ""}
    await asyncio.wait_for(app(scope, receive, send), timeout=3)
    assert cancelled.is_set()
    with database.session() as session:
        request = session.scalar(select(Request).where(Request.key == "disconnect"))
        assert request.state == "cancelled"
        assert session.get(Conversation, conversation_id).active_request is None


def test_context_limit_is_hard(system):
    app, _, _, _, _ = system
    from nimbus.agent import LimitReached
    with pytest.raises(LimitReached):
        app.state.agent.fit([{"role": "system", "content": "x" * 100}], {"context_bytes": 20})


def test_custom_scenarios_cover_requirements():
    from collections import Counter
    from nimbus.settings import ROOT, read_jsonl
    cases = read_jsonl(ROOT / "data/cases_custom.jsonl")
    counts = Counter(case["category"] for case in cases)
    assert len(cases) == 12
    assert all(counts[name] >= 2 for name in ("access", "memory", "actions", "injection"))
