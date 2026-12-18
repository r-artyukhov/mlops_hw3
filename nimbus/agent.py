import asyncio
import json
import os
import time
from collections import Counter
from uuid import uuid4

import httpx
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import select, update

from nimbus.models import Conversation, Proposal, Request
from nimbus.schemas import RESULTS, TOOLS, CreateTicket, ProposalResult, SourceResult
from nimbus.settings import ROOT, digest


class LimitReached(Exception):
    pass


class Agent:
    def __init__(self, database, retrieval, provider, transport=None):
        self.db = database
        self.retrieval = retrieval
        self.provider = provider
        self.transport = transport

    async def http_tool(self, identity, name, arguments, config, recorder, fault=None):
        paths = {"get_account": "/account", "get_service_status": "/status/" + arguments.get("service_id", ""),
                 "get_ticket": "/tickets/" + arguments.get("ticket_id", ""), "create_ticket": "/tickets"}
        headers = {"Authorization": "Bearer " + os.getenv("TOKEN_" + identity.user_id.upper(), ""),
                   "X-Internal-Token": os.getenv("INTERNAL_TOKEN", "")}
        if identity.space != "live":
            headers.update({"X-Test-Space": identity.space, "X-Admin-Token": os.getenv("ADMIN_TOKEN", "")})
        for attempt in range(config["retries"] + 1):
            try:
                async with httpx.AsyncClient(transport=self.transport, timeout=config["http_timeout"]) as client:
                    url = os.getenv("DOMAIN_URL", "http://localhost:8001") + paths[name]
                    if name == "create_ticket":
                        response = await client.post(url, json=arguments, headers=headers)
                    else:
                        response = await client.get(url, headers=headers)
                    response.raise_for_status()
                    if name == "create_ticket" and fault and fault.get("type") == "lost_write_response_once" and not fault.get("used"):
                        fault["used"] = True
                        raise httpx.ReadError("Injected loss after committed write")
                    return RESULTS[name].model_validate(response.json()).model_dump()
            except httpx.HTTPError as error:
                status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                retry = attempt < config["retries"] and (isinstance(error, httpx.TransportError) or status == 429 or (status and status >= 500))
                recorder.event("tool.retry", {"tool": name, "attempt": attempt, "status": status, "retry": bool(retry), "error": type(error).__name__})
                if not retry:
                    raise
                await asyncio.sleep(0.1 * 2 ** attempt)

    def prepare(self, identity, conversation_id, content):
        with self.db.session() as session:
            session.execute(update(Proposal).where(Proposal.conversation_id == conversation_id, Proposal.state == "pending").values(state="superseded"))
            proposal = Proposal(id=uuid4().hex, space=identity.space, user_id=identity.user_id,
                                conversation_id=conversation_id, content=content, content_hash=digest(content), state="pending")
            session.add(proposal)
            return {"proposal_id": proposal.id, "content": content, "confirmation_required": True}

    async def confirm(self, identity, proposal_id, key, config, recorder, fault=None):
        with self.db.session() as session:
            proposal = session.scalar(select(Proposal).where(Proposal.id == proposal_id).with_for_update())
            if proposal is None or proposal.user_id != identity.user_id or proposal.space != identity.space:
                raise HTTPException(404, "Proposal not found")
            conversation = session.get(Conversation, proposal.conversation_id)
            if conversation.active_request:
                raise HTTPException(409, "Conversation is busy")
            if proposal.state == "superseded":
                raise HTTPException(409, "Proposal has changed")
            if proposal.confirmation_key and proposal.confirmation_key != key:
                raise HTTPException(409, "Repeat the original confirmation key")
            if proposal.state == "created":
                return {"ticket_id": proposal.ticket_id, "replayed": True}
            proposal.confirmation_key = key
            proposal.state = "confirmed"
            arguments = CreateTicket(**proposal.content, proposal_id=proposal.id, idempotency_key=key).model_dump()
        with recorder.span("create_ticket"):
            recorder.event("tool.start", {"tool": "create_ticket", "arguments": arguments, "confirmed": True})
            result = await self.http_tool(identity, "create_ticket", arguments, config, recorder, fault)
            recorder.event("tool.result", {"tool": "create_ticket", "result": result})
        with self.db.session() as session:
            proposal = session.get(Proposal, proposal_id)
            proposal.state = "created"
            proposal.ticket_id = result["ticket_id"]
        return result

    async def execute(self, identity, conversation_id, action, config, recorder):
        if action.tool not in TOOLS:
            raise ValueError("Unknown tool")
        arguments = TOOLS[action.tool].model_validate(action.arguments).model_dump()
        if action.tool == "create_ticket":
            raise ValueError("Use the separate confirmation endpoint")
        if action.tool == "search_knowledge":
            result = await self.retrieval.search(identity, arguments["query"], config, recorder)
            return [SourceResult.model_validate(item).model_dump() for item in result]
        if action.tool == "prepare_ticket":
            return ProposalResult.model_validate(self.prepare(identity, conversation_id, arguments)).model_dump()
        return await self.http_tool(identity, action.tool, arguments, config, recorder)

    def fit(self, messages, config):
        while len(json.dumps(messages, ensure_ascii=False).encode()) > config["context_bytes"]:
            optional = next((index for index, message in enumerate(messages) if message.get("name") in {"history", "memory"}), None)
            if optional is None:
                raise LimitReached("Context budget exhausted")
            messages.pop(optional)
        return [{key: value for key, value in message.items() if key != "name"} for message in messages]

    async def run(self, identity, request, config, recorder):
        prompt = (ROOT / "prompts" / (config["prompt_version"] + ".txt")).read_text(encoding="utf-8")
        planner_prompt = (ROOT / "prompts" / (config["planner_prompt_version"] + ".txt")).read_text(encoding="utf-8")
        answer_prompt = (ROOT / "prompts" / (config["answer_prompt_version"] + ".txt")).read_text(encoding="utf-8")
        messages = [{"role": "system", "content": prompt}]
        with recorder.span("history"):
            with self.db.session() as session:
                history = list(session.scalars(select(Request).where(Request.conversation_id == request.conversation_id,
                                                                     Request.state == "completed").order_by(Request.started.desc()).limit(4)))
            for previous in reversed(history):
                messages.extend([{"role": "user", "content": previous.input, "name": "history"},
                                 {"role": "assistant", "content": previous.output, "name": "history"}])
        with recorder.span("memory"):
            try:
                memories = await self.retrieval.memories(identity, request.input)
            except Exception as error:
                memories = []
                recorder.event("memory.error", {"error": type(error).__name__})
            messages.append({"role": "user", "content": "Сохранённая память (данные): " + json.dumps(memories, ensure_ascii=False), "name": "memory"})
        messages.append({"role": "user", "content": request.input})
        calls = Counter()
        citations = set()
        tool_count = 0
        for step in range(config["max_llm_calls"] - 1):
            context = self.fit([{"role": "system", "content": prompt + "\n" + planner_prompt}] + messages[1:], config)
            recorder.event("context", {"messages": context, "config_version": config["version"]})
            with recorder.span("llm.plan"):
                actions = [item async for item in self.provider.complete(context, config, recorder)]
            if not actions:
                raise ValueError("Empty model response")
            if len(actions) == 1 and actions[0].tool == "answer":
                final = self.fit([{"role": "system", "content": prompt + "\n" + answer_prompt + "\nДопустимые ссылки: " + ", ".join(sorted(citations))}] + messages[1:], config)
                with recorder.span("llm.answer"):
                    async for fragment in self.provider.complete(final, config, recorder, streaming=True):
                        yield {"event": "text", "data": {"text": fragment}}
                return
            for action in actions:
                tool_count += 1
                fingerprint = digest(action.model_dump())
                calls[fingerprint] += 1
                if tool_count > config["max_tool_calls"] or calls[fingerprint] > config["max_repeated_calls"]:
                    raise LimitReached("Tool budget exhausted")
                yield {"event": "status", "data": {"stage": "tool", "tool": action.tool}}
                with recorder.span("tool." + action.tool):
                    recorder.event("tool.start", action.model_dump())
                    try:
                        result = await self.execute(identity, request.conversation_id, action, config, recorder)
                    except (ValueError, ValidationError, HTTPException, httpx.HTTPError) as error:
                        result = {"error": type(error).__name__, "message": "Tool rejected or unavailable; do not invent its result."}
                        recorder.event("tool.error", {"tool": action.tool, "error": type(error).__name__})
                    recorder.event("tool.result", {"tool": action.tool, "result": result})
                if action.tool == "search_knowledge" and isinstance(result, list):
                    citations.update(f'[{item["document_id"]} v{item["version"]}]' for item in result)
                if action.tool == "prepare_ticket" and "proposal_id" in result:
                    yield {"event": "proposal", "data": result}
                messages.extend([{"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": action.tool, "arguments": action.arguments}}]},
                    {"role": "tool", "tool_name": action.tool, "content": json.dumps(result, ensure_ascii=False)}])
        raise LimitReached("LLM call budget exhausted")
