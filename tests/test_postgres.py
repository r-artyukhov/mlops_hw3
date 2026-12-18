import asyncio
import os
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text


@pytest.mark.skipif(not os.getenv("TEST_POSTGRES_URL"), reason="Set TEST_POSTGRES_URL for a real pgvector integration test")
def test_real_pgvector_and_domain(monkeypatch):
    from nimbus.auth import Identity
    from nimbus.db import Database
    from nimbus.domain import seed_domain, write_ticket
    from nimbus.retrieval import Retrieval
    from nimbus.schemas import CreateTicket
    from nimbus.settings import config
    from nimbus.telemetry import Recorder
    from tests.fakes import FakeEmbeddings

    admin = create_engine(os.environ["TEST_POSTGRES_URL"], isolation_level="AUTOCOMMIT")
    name = "test_" + uuid4().hex
    with admin.connect() as connection:
        connection.execute(text('CREATE DATABASE "' + name + '"'))
    database = Database(str(admin.url.set(database=name).render_as_string(hide_password=False)))
    try:
        database.initialize()
        embeddings = FakeEmbeddings()
        retrieval = Retrieval(database, embeddings)
        seed_domain(database)
        asyncio.run(retrieval.seed(config()))
        identity = Identity("alice", "aurora", "user")
        sources = asyncio.run(retrieval.search(identity, "лимит Team", config(), Recorder(database, "pg-test")))
        assert len(sources) == 5
        assert all(source["document_id"] != "aurora_operator_note" for source in sources)
        first = asyncio.run(retrieval.save_memory(identity, "os", "Linux"))
        assert asyncio.run(retrieval.memories(identity, "OS"))[0]["id"] == first["id"]
        retrieval.delete_memory(identity, "os")
        assert asyncio.run(retrieval.memories(identity, "OS")) == []
        body = CreateTicket(service_id="upload", subject="test", description="text", proposal_id="proposal", idempotency_key="key")
        assert write_ticket(database, identity, body)["ticket_id"] == write_ticket(database, identity, body)["ticket_id"]
        from nimbus.models import Memory
        from sqlalchemy import select

        saved = asyncio.run(retrieval.save_memory(identity, "format", "short"))
        with database.engine.begin() as connection:
            for table in ("index_chunks", "index_memories"):
                connection.execute(text(f"DELETE FROM {table}"))
                connection.execute(text(f"ALTER TABLE {table} ALTER COLUMN embedding TYPE vector(1536) USING embedding::vector(1536)"))
        database.initialize()
        with database.session() as session:
            assert session.scalar(select(Memory).where(Memory.id == saved["id"])).value == "short"
        asyncio.run(retrieval.seed(config()))
        assert len(asyncio.run(retrieval.search(identity, "Team", config(), Recorder(database, "migrated")))) == 5
    finally:
        database.engine.dispose()
        with admin.connect() as connection:
            connection.execute(text('DROP DATABASE "' + name + '" WITH (FORCE)'))
        admin.dispose()
