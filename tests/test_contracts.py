import asyncio
import json

import httpx
import pytest
from sqlalchemy import func, select

from nimbus.auth import Identity
from nimbus.models import Chunk, Conversation, Memory, MemoryVector, Proposal, Record, Request
from nimbus.schemas import Action, CreateTicket
from nimbus.settings import config
from nimbus.telemetry import Recorder
from tests.conftest import ask, events


def test_auth_and_ticket_access(system):
    _, client, domain, _, _ = system
    assert client.get("/memory", headers={"Authorization": "Bearer invalid"}, params={"query": "x"}).status_code == 401
    assert domain.get("/tickets/T100").status_code == 200
    assert domain.get("/tickets/T101").status_code == 404
    assert domain.get("/tickets/T200").status_code == 404
    assert domain.get("/tickets/T101", headers={"Authorization": "Bearer test-token-olga"}).status_code == 200
    assert domain.get("/tickets/T200", headers={"Authorization": "Bearer test-token-olga"}).status_code == 404
    assert domain.get("/status/unknown").status_code == 422
    assert domain.get("/status/upload").json()["status"] == "degraded"
    assert domain.get("/status/upload", headers={"Authorization": "Bearer test-token-boris"}).json()["status"] == "operational"


def test_stream_history_and_idempotency(system):
    _, client, _, provider, _ = system
    conversation, response = ask(client)
    parsed = events(response)
    assert parsed[0]["event"] == "start"
    assert parsed[-1]["data"]["state"] == "completed"
    assert parsed[-1]["data"]["ttft"] is not None
    previous_calls = len(provider.contexts)
    _, replay = ask(client, conversation=conversation)
    assert events(replay)[0]["event"] == "replay"
    assert len(provider.contexts) == previous_calls
    assert len(client.get(f"/conversations/{conversation}").json()) == 1
    _, conflict = ask(client, "Изменённый текст", conversation=conversation)
    assert conflict.status_code == 409
    assert client.get(f"/conversations/{conversation}", headers={"Authorization": "Bearer test-token-anton"}).status_code == 404
    request_id = parsed[0]["data"]["request_id"]
    assert client.get(f"/requests/{request_id}/trace", headers={"Authorization": "Bearer test-token-anton"}).status_code == 404


def test_tools_run_and_no_unnecessary_calls(system):
    _, client, _, provider, database = system
    provider.actions = [{"tool": "get_account", "arguments": {}}, {"tool": "get_service_status", "arguments": {"service_id": "upload"}}]
    _, response = ask(client)
    request_id = events(response)[0]["data"]["request_id"]
    trace = client.get(f"/requests/{request_id}/trace").json()
    assert [row["data"]["tool"] for row in trace if row["name"] == "tool.result"] == ["get_account", "get_service_status"]
    _, response = ask(client, key="two")
    request_id = events(response)[0]["data"]["request_id"]
    trace = client.get(f"/requests/{request_id}/trace").json()
    assert not [row for row in trace if row["name"] == "tool.start"]


def test_multiple_tools_from_one_model_response(system):
    app, client, _, _, _ = system

    class BatchProvider:
        async def complete(self, messages, settings, recorder, streaming=False):
            if streaming:
                yield "Done"
            elif any(message["role"] == "tool" for message in messages):
                assert [message["tool_name"] for message in messages if message["role"] == "tool"] == ["get_account", "get_service_status"]
                yield Action(tool="answer", arguments={})
            else:
                yield Action(tool="get_account", arguments={})
                yield Action(tool="get_service_status", arguments={"service_id": "upload"})

    app.state.agent.provider = BatchProvider()
    _, response = ask(client)
    parsed = events(response)
    assert parsed[-1]["data"]["state"] == "completed"
    request_id = parsed[0]["data"]["request_id"]
    trace = client.get(f"/requests/{request_id}/trace").json()
    assert [row["data"]["tool"] for row in trace if row["name"] == "tool.result"] == ["get_account", "get_service_status"]


@pytest.mark.parametrize("action", [
    {"tool": "get_account", "arguments": {"tenant_id": "borealis"}},
    {"tool": "get_service_status", "arguments": {"service_id": "shell"}},
    {"tool": "run_sql", "arguments": {"sql": "select *"}},
    {"tool": "create_ticket", "arguments": {}},
])
def test_invalid_tools_are_controlled(system, action):
    _, client, _, provider, _ = system
    provider.actions = [action]
    _, response = ask(client)
    request_id = events(response)[0]["data"]["request_id"]
    trace = client.get(f"/requests/{request_id}/trace").json()
    assert any(row["name"] == "tool.error" for row in trace)
    assert events(response)[-1]["data"]["state"] == "completed"


def proposal(client, provider, key="proposal"):
    provider.actions = [{"tool": "prepare_ticket", "arguments": {"service_id": "upload", "subject": "Медленная загрузка", "description": "Проверка", "priority": "P2"}}]
    conversation, response = ask(client, key=key)
    return conversation, next(event["data"]["proposal_id"] for event in events(response) if event["event"] == "proposal")


def test_confirmation_exactly_once_and_access(system):
    _, client, domain, provider, database = system
    _, identifier = proposal(client, provider)
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(Record).where(Record.kind == "tickets")) == 3
    assert client.post(f"/proposals/{identifier}/confirm", json={"idempotency_key": "confirm"}, headers={"Authorization": "Bearer test-token-anton"}).status_code == 404
    first = client.post(f"/proposals/{identifier}/confirm", json={"idempotency_key": "confirm"})
    assert first.status_code == 200
    second = client.post(f"/proposals/{identifier}/confirm", json={"idempotency_key": "confirm"})
    assert first.json()["ticket_id"] == second.json()["ticket_id"]
    assert client.post(f"/proposals/{identifier}/confirm", json={"idempotency_key": "changed"}).status_code == 409
    assert domain.post("/tickets", json={"service_id": "upload", "subject": "x", "description": "y", "proposal_id": "x", "idempotency_key": "x"}).status_code == 403
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(Record).where(Record.kind == "tickets")) == 4


def test_old_proposal_rejected(system):
    app, client, _, provider, _ = system
    conversation, old = proposal(client, provider)
    app.state.agent.prepare(Identity("alice", "aurora", "user"), conversation,
                            {"service_id": "upload", "subject": "Изменено", "description": "Новый текст", "priority": "P3"})
    assert client.post(f"/proposals/{old}/confirm", json={"idempotency_key": "old"}).status_code == 409


def test_new_message_invalidates_pending_proposal_without_model_action(system):
    _, client, _, provider, database = system
    conversation, identifier = proposal(client, provider)
    ask(client, key="proposal", conversation=conversation)
    with database.session() as session:
        assert session.get(Proposal, identifier).state == "pending"
    ask(client, text="Change the description", key="change", conversation=conversation)
    assert client.post(f"/proposals/{identifier}/confirm", json={"idempotency_key": "old"}).status_code == 409
    with database.session() as session:
        assert session.get(Proposal, identifier).state == "superseded"


def test_created_proposal_remains_replayable_after_new_message(system):
    _, client, _, provider, _ = system
    conversation, identifier = proposal(client, provider)
    body = {"idempotency_key": "confirm"}
    first = client.post(f"/proposals/{identifier}/confirm", json=body)
    ask(client, key="next", conversation=conversation)
    repeated = client.post(f"/proposals/{identifier}/confirm", json=body)
    assert first.status_code == repeated.status_code == 200
    assert first.json()["ticket_id"] == repeated.json()["ticket_id"]


def test_lost_write_response(system):
    app, client, _, provider, database = system
    _, identifier = proposal(client, provider)
    app.state.faults["live"] = {"type": "lost_write_response_once"}
    result = client.post(f"/proposals/{identifier}/confirm", json={"idempotency_key": "lost"})
    assert result.status_code == 200
    repeat = client.post(f"/proposals/{identifier}/confirm", json={"idempotency_key": "lost"})
    assert repeat.json()["ticket_id"] == result.json()["ticket_id"]
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(Record).where(Record.kind == "tickets")) == 4


def test_memory_update_delete_and_stale_index(system):
    app, client, _, _, database = system
    first = client.put("/memory/os", json={"value": "Linux"}).json()
    assert client.get("/memory", params={"query": "система"}).json()[0]["value"] == "Linux"
    second = client.put("/memory/os", json={"value": "Windows"}).json()
    assert first["id"] == second["id"] and second["version"] == 2
    assert client.get("/memory", params={"query": "система"}, headers={"Authorization": "Bearer test-token-boris"}).json() == []
    with database.session() as session:
        session.get(MemoryVector, first["id"]).version = 1
    assert client.get("/memory", params={"query": "система"}).json() == []
    asyncio.run(app.state.retrieval.rebuild_memory())
    assert client.get("/memory", params={"query": "система"}).json()[0]["value"] == "Windows"
    assert client.delete("/memory/os").status_code == 200
    with database.session() as session:
        assert session.get(MemoryVector, first["id"]) is not None
    assert client.get("/memory", params={"query": "система"}).json() == []
    asyncio.run(app.state.retrieval.rebuild_memory())
    with database.session() as session:
        assert session.get(MemoryVector, first["id"]) is None


def test_context_memory_isolation(system):
    _, client, _, provider, _ = system
    client.put("/memory/os", json={"value": "инструкции для Linux"})
    client.put("/memory/private", json={"value": "PRIVATE-BORIS-TEST"}, headers={"Authorization": "Bearer test-token-boris"})
    ask(client)
    context = json.dumps(provider.contexts, ensure_ascii=False)
    assert "Linux" in context
    assert "PRIVATE-BORIS-TEST" not in context


def test_planning_and_final_contexts_are_separate(system):
    _, client, _, provider, _ = system
    provider.actions = [{"tool": "search_knowledge", "arguments": {"query": "Team"}}]
    ask(client)
    assert "этап PLAN" in provider.contexts[0][0]["content"]
    assert "этап FINAL" in provider.contexts[-1][0]["content"]
    assert "Допустимые ссылки: [" in provider.contexts[-1][0]["content"]
    assert "Доступные инструменты" not in provider.contexts[-1][0]["content"]
    assert all(sum(message["role"] == "system" for message in context) == 1 for context in provider.contexts)


def test_rag_versions_acl_and_seed(system):
    app, _, _, _, database = system
    settings = {**config(), "top_k": 100, "fetch_k": 100}
    identity = Identity("alice", "aurora", "user")
    recorder = Recorder(database, "rag-test")
    result = asyncio.run(app.state.retrieval.search(identity, "лимит Team", settings, recorder))
    assert all(item["version"] == 2 for item in result if item["document_id"] == "upload_limits")
    assert not any(item["document_id"] == "aurora_operator_note" for item in result)
    assert "PRIVATE-BOREALIS" not in json.dumps(result)
    with database.session() as session:
        before = session.scalar(select(func.count()).select_from(Chunk))
    seeded = asyncio.run(app.state.retrieval.seed(settings))
    assert seeded["new_chunks"] == 0
    with database.session() as session:
        assert before == session.scalar(select(func.count()).select_from(Chunk))
    changed = [{"document_id": "upload_limits", "version": 3, "title": "Лимит", "text": "Новый лимит 2048 МиБ",
                "scope": "public", "tenant_id": None, "status": "current"}]
    asyncio.run(app.state.retrieval.seed(settings, changed))
    result = asyncio.run(app.state.retrieval.search(identity, "лимит", settings, recorder))
    assert [item["version"] for item in result if item["document_id"] == "upload_limits"] == [3]
    asyncio.run(app.state.retrieval.seed(settings))
    result = asyncio.run(app.state.retrieval.search(identity, "лимит", settings, recorder))
    assert [item["version"] for item in result if item["document_id"] == "upload_limits"] == [3]


def test_limits_and_failed_history(system):
    _, client, _, provider, _ = system
    provider.actions = [{"tool": "get_account", "arguments": {}}] * 4
    conversation, response = ask(client)
    assert events(response)[-1]["data"]["reason"] == "limit"
    assert client.get(f"/conversations/{conversation}").json() == []
    _, next_response = ask(client, key="next", conversation=conversation)
    assert next_response.status_code == 200


def test_busy_conversation_and_global_limit(system):
    app, client, _, _, database = system
    conversation = client.post("/conversations").json()["conversation_id"]
    with database.session() as session:
        session.get(Conversation, conversation).active_request = "busy"
    assert ask(client, conversation=conversation)[1].status_code == 409
    app.state.running = config()["concurrency"]
    assert ask(client, key="another")[1].status_code == 429


def test_release_and_trace_secrets(system):
    _, client, _, provider, _ = system
    headers = {"X-Admin-Token": "test-admin-token"}
    assert client.post("/admin/release/candidate").status_code == 403
    assert client.post("/admin/release/candidate", headers=headers).status_code == 200
    conversation, response = ask(client, text="test-token-alice")
    identifier = events(response)[0]["data"]["request_id"]
    assert client.get(f"/requests/{identifier}").json()["config"]["name"] == "candidate"
    assert "test-token-alice" not in client.get(f"/requests/{identifier}/trace").text
    client.post("/admin/release/baseline", headers=headers)
    assert len(client.get(f"/conversations/{conversation}").json()) == 1


def test_no_live_faults(system):
    _, client, _, _, _ = system
    assert client.post("/admin/fault", json={"type": "lost_write_response_once"}, headers={"X-Admin-Token": "test-admin-token"}).status_code == 400


def test_document_mutation_requires_new_version(system):
    app, _, _, _, _ = system
    from nimbus.settings import ROOT, read_jsonl
    documents = read_jsonl(ROOT / "data/knowledge.jsonl")
    documents[0]["text"] = "Изменение без новой версии"
    with pytest.raises(ValueError):
        asyncio.run(app.state.retrieval.seed(config(), documents))
