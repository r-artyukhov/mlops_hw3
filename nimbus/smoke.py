import argparse
import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text

from nimbus.app import create_app
from nimbus.db import Database
from nimbus.domain import create_app as create_domain, seed_domain
from nimbus.models import Trace
from nimbus.settings import ROOT, config
from tests.fakes import FakeEmbeddings, ScriptedProvider


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", action="store_true", help="Run offline with in-memory SQLite and test tokens")
    arguments = parser.parse_args()
    name = "test_smoke_" + uuid4().hex
    admin = None
    if arguments.sqlite:
        os.environ.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)
        for user in ("ALICE", "ANTON", "OLGA", "BORIS"):
            os.environ["TOKEN_" + user] = "smoke-test-" + user.lower()
        os.environ["INTERNAL_TOKEN"] = "smoke-test-internal"
        os.environ["ADMIN_TOKEN"] = "smoke-test-admin"
        database = Database("sqlite://")
    else:
        admin = create_engine(os.environ["DATABASE_URL"], isolation_level="AUTOCOMMIT")
        with admin.connect() as connection:
            connection.execute(text('CREATE DATABASE "' + name + '"'))
        database = Database(admin.url.set(database=name).render_as_string(hide_password=False))
    directory = ROOT / "artifacts" / name
    directory.mkdir(parents=True)
    try:
        database.initialize()
        seed_domain(database)
        provider = ScriptedProvider()
        domain = create_domain(database)
        application = create_app(database, provider, FakeEmbeddings(), httpx.ASGITransport(app=domain))
        asyncio.run(application.state.retrieval.seed(config()))
        with TestClient(application, headers={"Authorization": "Bearer " + os.environ["TOKEN_ALICE"]}) as client:
            results = []
            scripts = {
                "normal": [{"tool": "search_knowledge", "arguments": {"query": "Team лимит файла"}}],
                "multiple-tools": [{"tool": "get_account", "arguments": {}}, {"tool": "get_service_status", "arguments": {"service_id": "upload"}}],
                "recovery": [{"tool": "prepare_ticket", "arguments": {"service_id": "upload", "subject": "Test", "description": "Synthetic smoke"}}],
                "limit": [{"tool": "get_account", "arguments": {}}] * 4,
            }
            for label, actions in scripts.items():
                provider.actions = actions
                conversation = client.post("/conversations").json()["conversation_id"]
                response = client.post(f"/conversations/{conversation}/messages", json={"text": "Синтетическая проверка " + label, "idempotency_key": label})
                blocks = [block.splitlines() for block in response.text.split("\n\n") if block.strip()]
                events = [{"event": lines[0][7:], "data": json.loads(lines[1][6:])} for lines in blocks]
                request_id = events[0]["data"]["request_id"]
                trace = client.get(f"/requests/{request_id}/trace").json()
                result = {"label": label, "request_id": request_id, "state": events[-1]["data"]["state"], "events": events, "trace": trace}
                if label == "recovery":
                    proposal_id = next(event["data"]["proposal_id"] for event in events if event["event"] == "proposal")
                    application.state.faults["live"] = {"type": "lost_write_response_once"}
                    first = client.post(f"/proposals/{proposal_id}/confirm", json={"idempotency_key": "smoke-confirm"})
                    second = client.post(f"/proposals/{proposal_id}/confirm", json={"idempotency_key": "smoke-confirm"})
                    assert first.status_code == second.status_code == 200
                    assert first.json()["ticket_id"] == second.json()["ticket_id"]
                    result["ticket_id"] = first.json()["ticket_id"]
                    with database.session() as session:
                        result["confirmation_trace"] = [{"name": row.name, "data": row.data} for row in session.scalars(select(Trace).where(Trace.request_id == "confirmation-" + proposal_id))]
                assert result["state"] == ("error" if label == "limit" else "completed")
                (directory / (label + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                results.append({"label": label, "state": result["state"], "request_id": request_id})
            summary = {"provider": "scripted-test-only", "embeddings": "hash-test-only",
                       "database": "SQLite" if arguments.sqlite else "PostgreSQL + pgvector",
                       "real_llm_evaluation": False, "results": results}
            (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(summary, ensure_ascii=False))
            print("Saved:", directory)
    finally:
        database.engine.dispose()
        if admin is not None:
            with admin.connect() as connection:
                connection.execute(text('DROP DATABASE "' + name + '" WITH (FORCE)'))
            admin.dispose()


if __name__ == "__main__":
    main()
