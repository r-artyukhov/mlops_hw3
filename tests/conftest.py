import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from nimbus.app import create_app
from nimbus.db import Database
from nimbus.domain import create_app as create_domain, seed_domain
from nimbus.settings import config
from tests.fakes import FakeEmbeddings, ScriptedProvider


@pytest.fixture
def system(monkeypatch):
    for user in ("alice", "anton", "olga", "boris"):
        monkeypatch.setenv("TOKEN_" + user.upper(), "test-token-" + user)
    monkeypatch.setenv("INTERNAL_TOKEN", "test-internal-token")
    monkeypatch.setenv("ADMIN_TOKEN", "test-admin-token")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    database = Database("sqlite://")
    database.initialize()
    seed_domain(database)
    provider = ScriptedProvider()
    domain = create_domain(database)
    app = create_app(database, provider, FakeEmbeddings(), httpx.ASGITransport(app=domain))
    asyncio.run(app.state.retrieval.seed(config()))
    with TestClient(app) as client, TestClient(domain) as domain_client:
        client.headers["Authorization"] = "Bearer test-token-alice"
        domain_client.headers["Authorization"] = "Bearer test-token-alice"
        yield app, client, domain_client, provider, database
    database.engine.dispose()


def events(response):
    import json
    result = []
    for block in response.text.split("\n\n"):
        lines = block.splitlines()
        if len(lines) == 2:
            result.append({"event": lines[0][7:], "data": json.loads(lines[1][6:])})
    return result


def ask(client, text="Привет", key="one", conversation=None):
    conversation = conversation or client.post("/conversations").json()["conversation_id"]
    return conversation, client.post(f"/conversations/{conversation}/messages", json={"text": text, "idempotency_key": key})
