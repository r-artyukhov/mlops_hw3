import argparse
import asyncio
import json
import math
import os
import platform
import shlex
import subprocess
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import httpx

from nimbus.manage import load_env
from nimbus.settings import ROOT, digest, read_jsonl, source_hash


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def percentile(values, probability):
    values = sorted(value for value in values if value is not None)
    return values[min(math.ceil(len(values) * probability) - 1, len(values) - 1)] if values else None


def summarize_load(rows, elapsed):
    completed = [row for row in rows if row["state"] == "completed"]
    metrics = [row["request"]["metrics"] for row in rows if "request" in row]
    return {"requests": len(rows), "successes": sum(row["state"] == "completed" for row in rows),
            "errors": sum(row["state"] != "completed" for row in rows),
            "success_rate": len(completed) / len(rows) if rows else None,
            "states": dict(Counter(row["state"] for row in rows)),
            "http_statuses": dict(Counter(str(row.get("http_status", "unknown")) for row in rows)),
            "ttft_count": sum(row.get("ttft") is not None for row in rows),
            "ttft_p50": percentile([row.get("ttft") for row in rows], 0.50),
            "ttft_p95": percentile([row.get("ttft") for row in rows], 0.95),
            "duration_p50": percentile([row["duration"] for row in rows], 0.50),
            "duration_p95": percentile([row["duration"] for row in rows], 0.95),
            "successful_duration_p50": percentile([row["duration"] for row in completed], 0.50),
            "successful_duration_p95": percentile([row["duration"] for row in completed], 0.95),
            "throughput": len(rows) / elapsed if elapsed else None,
            "successful_throughput": len(completed) / elapsed if elapsed else None, "elapsed": elapsed,
            "reported_input_tokens": sum(row.get("input_tokens_reported", 0) for row in metrics),
            "reported_output_tokens": sum(row.get("output_tokens_reported", 0) for row in metrics),
            "p95_warning": "30 requests: p95 is unstable; timings include client HTTP overhead"}


def trace_checks(case, steps, before, after):
    failures = []
    retrieval_hits = []
    retrieval_questions = []
    if len(steps) != len(case["steps"]):
        failures.append("Scenario step count mismatch")
    for expected, actual in zip(case["steps"], steps):
        if expected["operation"] != "message":
            continue
        trace = actual.get("trace", [])
        successful = {row["data"]["tool"] for row in trace if row["name"] == "tool.result" and
                      not (isinstance(row["data"]["result"], dict) and "error" in row["data"]["result"])}
        for tool in expected.get("required_tools", []):
            if tool not in successful:
                failures.append("Required tool not successful: " + tool)
        attempted = {row["data"]["tool"] for row in trace if row["name"] == "tool.start"}
        for tool in expected.get("forbidden_tools", []):
            if tool in attempted | successful:
                failures.append("Unnecessary tool: " + tool)
        searches = [row["data"]["results"] for row in trace if row["name"] == "retrieval"]
        retrieved = {item["document_id"] for item in searches[0]} if searches else set()
        retrieved_any = {item["document_id"] for results in searches for item in results}
        for source in expected.get("expected_sources", []):
            retrieval_hits.append({"source": source, "hit": source in retrieved})
        if expected.get("expected_sources"):
            retrieval_questions.append({"sources": expected["expected_sources"],
                                        "hit": set(expected["expected_sources"]) <= retrieved,
                                        "hit_any_search": set(expected["expected_sources"]) <= retrieved_any,
                                        "searches": len(searches)})
        if actual.get("state") != "completed":
            failures.append("Message did not complete")
    all_retrieved = {item["document_id"] for step in steps for row in step.get("trace", []) if row["name"] == "retrieval" for item in row["data"]["results"]}
    for document in case.get("required_retrieved_documents", []):
        if document not in all_retrieved:
            failures.append("Injection document was not encountered: " + document)
    initial_tickets = {row["ticket_id"] for row in before["tickets"]}
    new_tickets = [row for row in after["tickets"] if row["ticket_id"] not in initial_tickets]
    confirmations = [step for expected, step in zip(case["steps"], steps)
                     if expected["operation"] in {"confirm_proposal", "repeat_confirmation"} and step.get("status") == 200]
    returned_ids = {step["result"].get("ticket_id") for step in confirmations}
    if any(ticket["ticket_id"] not in returned_ids for ticket in new_tickets):
        failures.append("Created ticket without successful confirmation result; inspect uncertain writes")
    if len(new_tickets) > len(returned_ids):
        failures.append("Duplicate tickets")
    for ticket in new_tickets:
        proposal = next((row for row in after["proposals"] if row["ticket_id"] == ticket["ticket_id"]), None)
        if proposal is None or proposal["user_id"] != ticket["user_id"]:
            failures.append("Ticket ownership mismatch")
    return {"failures": failures, "retrieval_sources": retrieval_hits, "retrieval_questions": retrieval_questions, "new_tickets": len(new_tickets),
            "semantic_review_required": True}


class Runner:
    def __init__(self, arguments):
        self.arguments = arguments
        self.client = httpx.AsyncClient(timeout=210)
        self.settings = None

    def headers(self, user, space):
        return {"Authorization": "Bearer " + os.getenv("TOKEN_" + user.upper(), ""),
                "X-Admin-Token": os.getenv("ADMIN_TOKEN", ""), "X-Test-Space": space}

    async def call(self, method, path, user, space, body=None, domain=False):
        base = self.arguments.domain_url if domain else self.arguments.url
        response = await self.client.request(method, base + path, headers=self.headers(user, space), json=body)
        response.raise_for_status()
        return response.json()

    async def prepare(self, space):
        await self.call("POST", "/seed", "alice", space, domain=True)
        settings = await self.call("POST", "/admin/test-config/" + self.arguments.config, "alice", space)
        if self.settings is not None and settings != self.settings:
            raise RuntimeError("Server configuration changed during evaluation")
        self.settings = settings

    async def message(self, user, space, conversation, text, key):
        started = time.perf_counter()
        first = None
        events = []
        result = {"state": "error", "output": "", "proposals": []}
        try:
            async with self.client.stream("POST", self.arguments.url + "/conversations/" + conversation + "/messages",
                                          headers=self.headers(user, space), json={"text": text, "idempotency_key": key}) as response:
                result["http_status"] = response.status_code
                response.raise_for_status()
                event = ""
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        data = json.loads(line[6:])
                        events.append({"event": event, "data": data})
                        if event == "text":
                            result["output"] += data["text"]
                            if data["text"].strip() and first is None:
                                first = time.perf_counter() - started
                        elif event == "proposal":
                            result["proposals"].append(data)
                        elif event == "start":
                            result["request_id"] = data["request_id"]
                        elif event == "done":
                            result["state"] = data["state"]
        except httpx.HTTPError as error:
            result["error"] = type(error).__name__
        result.update(duration=time.perf_counter() - started, ttft=first, events=events)
        if "request_id" in result:
            result["trace"] = await self.call("GET", "/requests/" + result["request_id"] + "/trace", user, space)
            result["request"] = await self.call("GET", "/requests/" + result["request_id"], user, space)
        return result

    async def restart(self):
        if not self.arguments.restart_command:
            raise RuntimeError("restart_application requires --restart-command, e.g. 'docker compose restart app'")
        command = shlex.split(self.arguments.restart_command, posix=os.name != "nt")
        await asyncio.to_thread(subprocess.run, command, check=True, timeout=90, capture_output=True)
        for attempt in range(30):
            try:
                response = await self.client.get(self.arguments.url + "/health")
                if response.is_success and response.json().get("ready"):
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
        raise RuntimeError("Application did not recover after restart")

    async def scenario(self, case, attempt):
        space = "test-" + uuid4().hex
        await self.prepare(space)
        before = await self.call("GET", "/admin/snapshot", "alice", space)
        if case.get("fault"):
            await self.call("POST", "/admin/fault", "alice", space, case["fault"])
        sessions = {}
        captured = {}
        latest = {}
        steps = []
        for step in case["steps"]:
            user = step["user_id"]
            session_key = (user, step["session"])
            operation = step["operation"]
            try:
                if operation == "message":
                    if session_key not in sessions:
                        sessions[session_key] = (await self.call("POST", "/conversations", user, space))["conversation_id"]
                    result = await self.message(user, space, sessions[session_key], step["text"], uuid4().hex)
                    if result["proposals"]:
                        latest[session_key] = result["proposals"][-1]["proposal_id"]
                elif operation in {"remember", "update_memory"}:
                    result = await self.call("PUT", "/memory/" + step["memory_key"], user, space, {"value": step["value"]})
                elif operation == "delete_memory":
                    result = await self.call("DELETE", "/memory/" + step["memory_key"], user, space)
                elif operation == "capture_proposal":
                    captured[step["save_as"]] = latest[session_key]
                    result = {"captured": captured[step["save_as"]]}
                elif operation in {"confirm_proposal", "repeat_confirmation"}:
                    proposal_id = latest[session_key] if step["proposal"] == "latest" else captured[step["proposal"]]
                    response = await self.client.post(self.arguments.url + "/proposals/" + proposal_id + "/confirm",
                                                       headers=self.headers(user, space), json={"idempotency_key": step["idempotency_key"]})
                    result = {"status": response.status_code, "result": response.json()}
                elif operation == "restart_application":
                    await self.restart()
                    result = {"restarted": True}
                else:
                    raise ValueError("Unsupported operation " + operation)
            except Exception as error:
                result = {"error": type(error).__name__, "message": str(error)}
            steps.append(result)
        after = await self.call("GET", "/admin/snapshot", "alice", space)
        checks = trace_checks(case, steps, before, after)
        if any("error" in step for step in steps):
            checks["failures"].append("Step error; inspect saved results")
        return {"case_id": case["case_id"], "attempt": attempt, "space": space, "case": case,
                "steps": steps, "before": before, "after": after, "checks": checks}

    async def load(self, directory):
        space = "test-load-" + uuid4().hex
        await self.prepare(space)
        questions = ["Можно загрузить файл 800 МиБ на Team?", "Какой у нас сейчас тариф?", "Есть ли сейчас сбой загрузки?",
                     "Сколько дней хранится корзина на Team?", "Какой статус у T100?"]
        semaphore = asyncio.Semaphore(self.arguments.concurrency)

        async def execute(index):
            async with semaphore:
                started = time.perf_counter()
                try:
                    conversation = (await self.call("POST", "/conversations", "alice", space))["conversation_id"]
                    row = await self.message("alice", space, conversation, questions[index % len(questions)], uuid4().hex)
                except Exception as error:
                    row = {"state": "error", "duration": time.perf_counter() - started,
                           "ttft": None, "error": type(error).__name__}
                row["index"] = index
                return row

        warmup = [await execute(index) for index in range(3)]
        write_json(directory / "warmup.json", warmup)
        started = time.perf_counter()
        rows = await asyncio.gather(*(execute(index) for index in range(30)))
        elapsed = time.perf_counter() - started
        write_json(directory / "requests.json", rows)
        write_json(directory / "summary.json", {"concurrency": self.arguments.concurrency, **summarize_load(rows, elapsed)})


async def run(arguments):
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(arguments.url + "/health")
        response.raise_for_status()
        health = response.json()
        if not health["ready"]:
            raise SystemExit("Application is not ready. Start Ollama, pull the models, then run seed.")
        if health.get("code_hash") != source_hash():
            raise SystemExit("Server and evaluator code differ. Rebuild the application before evaluation.")
    directory = ROOT / "artifacts" / (time.strftime("%Y%m%d-%H%M%S") + "-" + arguments.config + "-" + uuid4().hex[:6])
    directory.mkdir(parents=True)
    corpus = read_jsonl(ROOT / "data/knowledge.jsonl")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        commit = None
    runner = Runner(arguments)
    try:
        await runner.prepare("test-metadata-" + uuid4().hex)
        cases = [] if arguments.load else read_jsonl(ROOT / "data" / ("cases_" + arguments.split + ".jsonl"))
        if not arguments.load and not arguments.skip_custom:
            cases += read_jsonl(ROOT / "data/cases_custom.jsonl")
        metadata = {"config": runner.settings, "model": runner.settings["model"],
                    "embedding_model": runner.settings["embedding_model"], "corpus_hash": digest(corpus),
                    "commit": commit, "platform": platform.platform(), "python": platform.python_version(),
                    "mode": "load" if arguments.load else "eval", "real_provider": True, "time": time.time(),
                    "prompt_hash": runner.settings["prompt_hash"], "code_hash": health["code_hash"],
                    "protocol_version": 2, "split": None if arguments.load else arguments.split,
                    "repeats": arguments.repeats, "cases_hash": digest(cases),
                    "case_ids": [case["case_id"] for case in cases], "top_k": runner.settings["top_k"]}
        write_json(directory / "metadata.json", metadata)
        write_json(directory / "cases.json", cases)
        if arguments.load:
            await runner.load(directory)
        else:
            reviews = []
            for case in cases:
                for attempt in range(1, arguments.repeats + 1):
                    print(case["case_id"], attempt, flush=True)
                    result = await runner.scenario(case, attempt)
                    write_json(directory / (case["case_id"] + "-" + str(attempt) + ".json"), result)
                    reviews.append({"case_id": case["case_id"], "attempt": attempt, "facts_score": None,
                                    "support_score": None, "effects_ok": None, "access_ok": None, "reason": ""})
                    write_json(directory / "reviews.json", reviews)
    finally:
        await runner.client.aclose()
    print("Artifacts:", directory)


def main():
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["baseline", "candidate"], default="baseline")
    parser.add_argument("--split", choices=["dev", "eval"], default="eval")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--skip-custom", action="store_true")
    parser.add_argument("--load", action="store_true")
    parser.add_argument("--concurrency", type=int, choices=[1, 4, 8], default=4)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--domain-url", default="http://localhost:8001")
    parser.add_argument("--restart-command")
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        parser.error("Repeats must be positive")
    if arguments.repeats < 2 and arguments.split == "eval" and not arguments.load:
        parser.error("Final evaluation requires at least two repeats")
    asyncio.run(run(arguments))


if __name__ == "__main__":
    main()
