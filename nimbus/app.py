import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request as HttpRequest
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from nimbus.agent import Agent, LimitReached
from nimbus.auth import Identity, authenticate, require_admin
from nimbus.db import Database
from nimbus.models import Chunk, Conversation, Memory, Proposal, Record, Request, Setting, Trace
from nimbus.provider import Embeddings, Provider
from nimbus.retrieval import Retrieval
from nimbus.schemas import Confirm, MemoryInput, Message
from nimbus.settings import config, digest, source_hash
from nimbus.telemetry import Recorder, setup, usage_summary


def sse(event, data):
    return "event: " + event + "\ndata: " + json.dumps(data, ensure_ascii=False) + "\n\n"


def owned(session, model, identifier, identity):
    record = session.get(model, identifier)
    if record is None or record.user_id != identity.user_id or record.space != identity.space:
        raise HTTPException(404, "Not found")
    return record


def recover(database):
    with database.session() as session:
        session.execute(update(Request).where(Request.state == "running").values(state="error", metrics={"reason": "process_restart"}))
        session.execute(update(Conversation).values(active_request=None))


def create_app(database=None, provider=None, embeddings=None, domain_transport=None):
    database = database or Database()
    provider = provider or Provider()
    retrieval = Retrieval(database, embeddings or Embeddings())
    agent = Agent(database, retrieval, provider, domain_transport)

    @asynccontextmanager
    async def lifespan(application):
        database.initialize()
        recover(database)
        setup()
        yield

    app = FastAPI(title="NimbusDesk support", lifespan=lifespan)
    app.state.db = database
    app.state.agent = agent
    app.state.retrieval = retrieval
    app.state.faults = {}
    app.state.running = 0

    def active_config(space="live"):
        with database.session() as session:
            setting = session.get(Setting, "config:" + space) if space != "live" else None
            setting = setting or session.get(Setting, "active_config")
        return config(setting.value if setting else None)

    @app.get("/health")
    async def health():
        dependencies = {}
        try:
            with database.session() as session:
                session.execute(select(1))
                dependencies["database"] = True
                dependencies["vector_store"] = session.scalar(select(func.count()).select_from(Chunk).where(
                    Chunk.current.is_(True), Chunk.embedding_model == retrieval.embeddings.version)) > 0
        except Exception:
            dependencies.update(database=False, vector_store=False)
        try:
            async with httpx.AsyncClient(transport=domain_transport, timeout=3) as client:
                response = await client.get(os.getenv("DOMAIN_URL", "http://localhost:8001") + "/health")
                dependencies["domain"] = response.is_success
        except httpx.HTTPError:
            dependencies["domain"] = False
        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        if endpoint:
            try:
                async with httpx.AsyncClient(timeout=3) as client:
                    response = await client.get(os.getenv("TRACE_HEALTH_URL", "http://jaeger:16686"))
                    dependencies["traces"] = response.is_success
            except httpx.HTTPError:
                dependencies["traces"] = False
        else:
            dependencies["traces"] = False
        llm = await provider.health()
        return {"ready": all(dependencies.values()) and llm["available"] and llm.get("embeddings_available", True),
                "dependencies": dependencies, "llm": llm, "config": active_config(), "code_hash": source_hash()}

    @app.post("/conversations")
    def conversation(identity: Identity = Depends(authenticate)):
        identifier = uuid4().hex
        with database.session() as session:
            session.add(Conversation(id=identifier, space=identity.space, user_id=identity.user_id))
        return {"conversation_id": identifier}

    @app.get("/conversations/{conversation_id}")
    def history(conversation_id: str, identity: Identity = Depends(authenticate)):
        with database.session() as session:
            owned(session, Conversation, conversation_id, identity)
            rows = session.scalars(select(Request).where(Request.conversation_id == conversation_id, Request.state == "completed").order_by(Request.started)).all()
            return [{"request_id": row.id, "user": row.input, "assistant": row.output} for row in rows]

    @app.post("/conversations/{conversation_id}/messages")
    async def message(conversation_id: str, body: Message, identity: Identity = Depends(authenticate)):
        settings = active_config(identity.space)
        if len(body.text) > settings["max_input_chars"]:
            raise HTTPException(413, "Input limit exceeded")
        content_hash = digest({"conversation_id": conversation_id, "text": body.text})
        request_id = uuid4().hex
        try:
            with database.session() as session:
                owned(session, Conversation, conversation_id, identity)
                previous = session.scalar(select(Request).where(Request.space == identity.space, Request.user_id == identity.user_id, Request.key == body.idempotency_key))
                if previous:
                    if previous.content_hash != content_hash:
                        raise HTTPException(409, "Idempotency key used with different content")
                    if previous.state == "running":
                        raise HTTPException(409, "Request is still running")
                    events = sse("replay", {"request_id": previous.id, "state": previous.state})
                    if previous.output:
                        events += sse("text", {"text": previous.output})
                    events += sse("done", {"request_id": previous.id, "state": previous.state, "replayed": True})
                    return StreamingResponse(iter([events]), media_type="text/event-stream")
                if app.state.running >= settings["concurrency"]:
                    raise HTTPException(429, "Concurrency limit exceeded")
                claimed = session.execute(update(Conversation).where(Conversation.id == conversation_id, Conversation.active_request.is_(None)).values(active_request=request_id))
                if not claimed.rowcount:
                    raise HTTPException(409, "Conversation is busy")
                session.execute(update(Proposal).where(Proposal.conversation_id == conversation_id,
                                                       Proposal.state == "pending").values(state="superseded"))
                record = Request(id=request_id, space=identity.space, user_id=identity.user_id, conversation_id=conversation_id,
                                 key=body.idempotency_key, content_hash=content_hash, input=body.text, output="",
                                 config=settings, started=time.time(), state="running", metrics={})
                session.add(record)
        except IntegrityError:
            raise HTTPException(409, "Concurrent request; retry the same key")
        app.state.running += 1

        async def stream():
            recorder = Recorder(database, request_id)
            started = time.perf_counter()
            first = None
            output = ""
            state = "running"
            reason = None
            with recorder.span("request"):
                try:
                    yield sse("start", {"request_id": request_id, "config_version": settings["version"]})
                    async with asyncio.timeout(settings["request_timeout"]):
                        async for event in agent.run(identity, record, settings, recorder):
                            if event["event"] == "text":
                                fragment = event["data"]["text"]
                                if fragment.strip() and first is None:
                                    first = time.perf_counter() - started
                                output += fragment
                            yield sse(event["event"], event["data"])
                    if not output.strip():
                        raise ValueError("Empty final answer")
                    state = "completed"
                except asyncio.CancelledError:
                    state, reason = "cancelled", "client_disconnect"
                    raise
                except Exception as error:
                    state = "error"
                    reason = "limit" if isinstance(error, LimitReached) else type(error).__name__
                    yield sse("error", {"request_id": request_id, "reason": reason,
                                        "message": "Запрос остановлен. Не считайте частичный ответ завершённым."})
                finally:
                    metrics = {"duration": time.perf_counter() - started, "ttft": first, "reason": reason,
                               **usage_summary(database, request_id)}
                    with database.session() as session:
                        row = session.get(Request, request_id)
                        row.state = state if state != "running" else "cancelled"
                        row.output = output
                        row.metrics = metrics
                        session.execute(update(Conversation).where(Conversation.id == conversation_id, Conversation.active_request == request_id).values(active_request=None))
                    app.state.running -= 1
                    recorder.event("request.result", {"state": state, **metrics})
                yield sse("done", {"request_id": request_id, "state": state, **metrics})

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/requests/{request_id}")
    def request_state(request_id: str, identity: Identity = Depends(authenticate)):
        with database.session() as session:
            row = owned(session, Request, request_id, identity)
            return {"request_id": row.id, "state": row.state, "output": row.output, "metrics": row.metrics, "config": row.config}

    @app.get("/requests/{request_id}/trace")
    def request_trace(request_id: str, identity: Identity = Depends(authenticate)):
        with database.session() as session:
            owned(session, Request, request_id, identity)
            rows = session.scalars(select(Trace).where(Trace.request_id == request_id).order_by(Trace.id)).all()
            return [{"name": row.name, "time": row.time, "data": row.data} for row in rows]

    @app.post("/proposals/{proposal_id}/confirm")
    async def confirm(proposal_id: str, body: Confirm, identity: Identity = Depends(authenticate)):
        recorder = Recorder(database, "confirmation-" + proposal_id)
        try:
            async with asyncio.timeout(active_config(identity.space)["request_timeout"]):
                return await agent.confirm(identity, proposal_id, body.idempotency_key, active_config(identity.space), recorder, app.state.faults.get(identity.space))
        except (httpx.HTTPError, TimeoutError):
            raise HTTPException(503, "Outcome uncertain; repeat the same proposal and confirmation key")

    @app.put("/memory/{key}")
    async def memory(key: str, body: MemoryInput, identity: Identity = Depends(authenticate)):
        if len(key) > 100:
            raise HTTPException(422, "Memory key too long")
        return await retrieval.save_memory(identity, key, body.value)

    @app.delete("/memory/{key}")
    def delete_memory(key: str, identity: Identity = Depends(authenticate)):
        return retrieval.delete_memory(identity, key)

    @app.get("/memory")
    async def memory_search(query: str, identity: Identity = Depends(authenticate)):
        return await retrieval.memories(identity, query)

    @app.post("/admin/seed")
    async def seed(request: HttpRequest):
        require_admin(request)
        return await retrieval.seed(active_config())

    @app.post("/admin/rebuild-memory")
    async def rebuild_memory(request: HttpRequest):
        require_admin(request)
        return await retrieval.rebuild_memory()

    @app.post("/admin/release/{name}")
    def release(name: str, request: HttpRequest):
        require_admin(request)
        try:
            settings = config(name)
        except ValueError:
            raise HTTPException(400, "Unknown configuration")
        with database.session() as session:
            session.merge(Setting(key="active_config", value=name))
        return settings

    @app.post("/admin/fault")
    def fault(body: dict, request: HttpRequest, identity: Identity = Depends(authenticate)):
        require_admin(request)
        if identity.space == "live" or body.get("type") not in {"lost_write_response_once", "stale_vector_memory"}:
            raise HTTPException(400, "Faults are restricted to isolated tests")
        app.state.faults[identity.space] = body
        return {"enabled": body["type"]}

    @app.post("/admin/test-config/{name}")
    def test_config(name: str, request: HttpRequest, identity: Identity = Depends(authenticate)):
        require_admin(request)
        if identity.space == "live" or name not in {"baseline", "candidate"}:
            raise HTTPException(400, "Test space and valid config required")
        with database.session() as session:
            session.merge(Setting(key="config:" + identity.space, value=name))
        return config(name)

    @app.get("/admin/snapshot")
    def snapshot(request: HttpRequest, identity: Identity = Depends(authenticate)):
        require_admin(request)
        if identity.space == "live":
            raise HTTPException(400, "Test space required")
        with database.session() as session:
            tickets = [row.value for row in session.scalars(select(Record).where(Record.space == identity.space, Record.kind == "tickets"))]
            memories = [{"id": row.id, "user_id": row.user_id, "key": row.key, "value": row.value, "deleted": row.deleted, "version": row.version}
                        for row in session.scalars(select(Memory).where(Memory.space == identity.space))]
            proposals = [{"id": row.id, "user_id": row.user_id, "state": row.state, "ticket_id": row.ticket_id, "content": row.content}
                         for row in session.scalars(select(Proposal).where(Proposal.space == identity.space))]
            confirmation_ids = ["confirmation-" + row["id"] for row in proposals]
            traces = [{"request_id": row.request_id, "name": row.name, "data": row.data} for row in session.scalars(select(Trace).where(Trace.request_id.in_(confirmation_ids)))]
        return {"tickets": tickets, "memories": memories, "proposals": proposals, "confirmations": traces}

    return app


app = create_app()
