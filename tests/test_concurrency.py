import asyncio

import httpx
from sqlalchemy import select

from nimbus.auth import Identity
from nimbus.models import Memory
from nimbus.schemas import Action
from nimbus.settings import config
from tests.conftest import ask, events


async def test_parallel_dialogues_and_same_dialogue_conflict(system):
    app, client, _, provider, _ = system
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow(messages, settings, recorder, streaming=False):
        if streaming:
            entered.set()
            await release.wait()
            yield "Готово"
        else:
            yield Action(tool="answer", arguments={})

    provider.complete = slow
    first = client.post("/conversations").json()["conversation_id"]
    second = client.post("/conversations").json()["conversation_id"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                                 headers={"Authorization": "Bearer test-token-alice"}) as async_client:
        pending = asyncio.create_task(async_client.post(f"/conversations/{first}/messages", json={"text": "one", "idempotency_key": "parallel-1"}))
        await asyncio.wait_for(entered.wait(), 2)
        conflict = await async_client.post(f"/conversations/{first}/messages", json={"text": "two", "idempotency_key": "parallel-2"})
        assert conflict.status_code == 409
        another = asyncio.create_task(async_client.post(f"/conversations/{second}/messages", json={"text": "three", "idempotency_key": "parallel-3"}))
        await asyncio.sleep(0.05)
        assert app.state.running == 2
        release.set()
        results = await asyncio.gather(pending, another)
        assert all(events(result)[-1]["data"]["state"] == "completed" for result in results)
        assert app.state.running == 0


def test_request_deadline(system, monkeypatch):
    _, client, _, provider, _ = system
    settings = {**config(), "request_timeout": 0.02}
    monkeypatch.setattr("nimbus.app.config", lambda name=None: settings)

    async def slow(messages, settings, recorder, streaming=False):
        await asyncio.sleep(1)
        yield Action(tool="answer", arguments={})

    provider.complete = slow
    conversation, response = ask(client)
    assert events(response)[-1]["data"]["state"] == "error"
    assert events(response)[-1]["data"]["reason"] == "TimeoutError"
    assert client.get(f"/conversations/{conversation}").json() == []


async def test_deletion_during_embedding_never_enters_context(system):
    app, client, _, _, database = system
    client.put("/memory/note", json={"value": "PRIVATE-CONCURRENT-DELETE"})
    original = app.state.retrieval.embeddings.encode

    async def delete_while_waiting(texts):
        with database.session() as session:
            memory = session.scalar(select(Memory).where(Memory.key == "note"))
            memory.deleted = True
            memory.version += 1
        return await original(texts)

    app.state.retrieval.embeddings.encode = delete_while_waiting
    assert await app.state.retrieval.memories(Identity("alice", "aurora", "user"), "note") == []
