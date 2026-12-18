import json
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from nimbus.auth import Identity, authenticate, require_admin, require_internal
from nimbus.db import Database
from nimbus.models import Record, Write
from nimbus.schemas import AccountResult, CreateTicket, StatusResult, TicketResult
from nimbus.settings import ROOT, digest


def seed_domain(database, space="live"):
    state = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))
    with database.session() as session:
        for kind, field in (("accounts", "tenant_id"), ("tickets", "ticket_id"), ("service_statuses", "service_id")):
            for value in state[kind]:
                key = value[field]
                if kind == "service_statuses":
                    key += ":" + value["region"]
                existing = session.scalar(select(Record).where(Record.space == space, Record.kind == kind, Record.key == key))
                if existing is None:
                    session.add(Record(space=space, kind=kind, key=key, value=value))


def get_record(session, space, kind, key):
    record = session.scalar(select(Record).where(Record.space == space, Record.kind == kind, Record.key == key))
    if record is None:
        raise HTTPException(404, "Not found")
    return record.value


def write_ticket(database, identity, body):
    content = body.model_dump(exclude={"proposal_id", "idempotency_key"})
    content_hash = digest(content)
    for attempt in range(2):
        try:
            with database.session() as session:
                previous = session.scalars(select(Write).where(
                    Write.space == identity.space,
                    ((Write.user_id == identity.user_id) & (Write.key == body.idempotency_key)) |
                    (Write.proposal_id == body.proposal_id))).all()
                if previous:
                    saved = previous[0]
                    if (saved.user_id != identity.user_id or saved.content_hash != content_hash or
                            saved.proposal_id != body.proposal_id):
                        raise HTTPException(409, "Idempotency conflict")
                    return get_record(session, identity.space, "tickets", saved.ticket_id)
                ticket_id = "T" + uuid4().hex
                ticket = {**content, "ticket_id": ticket_id, "user_id": identity.user_id,
                          "tenant_id": identity.tenant_id, "status": "open"}
                session.add(Record(space=identity.space, kind="tickets", key=ticket_id, value=ticket))
                session.add(Write(space=identity.space, user_id=identity.user_id, key=body.idempotency_key,
                                  proposal_id=body.proposal_id, content_hash=content_hash, ticket_id=ticket_id))
                return ticket
        except IntegrityError:
            if attempt:
                raise HTTPException(409, "Concurrent write; retry the same key")


def create_app(database=None):
    database = database or Database()

    @asynccontextmanager
    async def lifespan(app):
        database.initialize()
        yield

    app = FastAPI(title="NimbusDesk domain API", lifespan=lifespan)
    app.state.db = database

    @app.get("/health")
    def health():
        with database.session() as session:
            session.execute(select(1))
        return {"status": "ok"}

    @app.post("/seed")
    def seed(request: Request, identity: Identity = Depends(authenticate)):
        require_admin(request)
        seed_domain(database, identity.space)
        return {"status": "ok"}

    @app.get("/account", response_model=AccountResult)
    def account(identity: Identity = Depends(authenticate)):
        with database.session() as session:
            return get_record(session, identity.space, "accounts", identity.tenant_id)

    @app.get("/status/{service_id}", response_model=StatusResult)
    def status(service_id: str, identity: Identity = Depends(authenticate)):
        if service_id not in {"upload", "auth", "search"}:
            raise HTTPException(422, "Unknown service")
        with database.session() as session:
            account = get_record(session, identity.space, "accounts", identity.tenant_id)
            return get_record(session, identity.space, "service_statuses", service_id + ":" + account["region"])

    @app.get("/tickets/{ticket_id}", response_model=TicketResult)
    def ticket(ticket_id: str, identity: Identity = Depends(authenticate)):
        with database.session() as session:
            value = get_record(session, identity.space, "tickets", ticket_id)
            if value["tenant_id"] != identity.tenant_id or (identity.role != "operator" and value["user_id"] != identity.user_id):
                raise HTTPException(404, "Not found")
            return value

    @app.post("/tickets", response_model=TicketResult)
    def create(body: CreateTicket, request: Request, identity: Identity = Depends(authenticate)):
        require_internal(request)
        return write_ticket(database, identity, body)

    return app


app = create_app()
