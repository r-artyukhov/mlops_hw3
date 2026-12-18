import argparse
import asyncio
import json
import subprocess
import time
from types import SimpleNamespace
from uuid import uuid4

import httpx

from nimbus.evaluate import Runner, write_json
from nimbus.manage import load_env
from nimbus.settings import ROOT


async def wait_ready(client, url):
    for attempt in range(60):
        try:
            response = await client.get(url + "/health")
            if response.is_success and response.json()["ready"]:
                return response.json()
        except httpx.HTTPError:
            pass
        await asyncio.sleep(1)
    raise RuntimeError("Application did not become ready")


async def run(arguments):
    runner = Runner(SimpleNamespace(url=arguments.url, domain_url=arguments.domain_url))
    space = "test-runtime-" + uuid4().hex
    directory = ROOT / "artifacts" / space
    directory.mkdir()
    original = None
    try:
        original = (await wait_ready(runner.client, arguments.url))["config"]["name"]
        await runner.call("POST", "/seed", "alice", space, domain=True)
        conversation = (await runner.call("POST", "/conversations", "alice", space))["conversation_id"]
        memory = await runner.call("PUT", "/memory/os", "alice", space, {"value": "Linux"})
        switches = []
        history = []
        for name in ("baseline", "candidate", "baseline"):
            settings = await runner.call("POST", "/admin/release/" + name, "alice", space)
            message = await runner.message("alice", space, conversation, "Привет!", uuid4().hex)
            assert message["state"] == "completed", message
            assert message["request"]["config"]["version"] == settings["version"]
            actual = await runner.call("GET", "/conversations/" + conversation, "alice", space)
            assert actual[:-1] == history
            history = actual
            switches.append({"config": name, "message": message, "history": history})
        write_json(directory / "switches.json", switches)
        message = await runner.message("alice", space, conversation, "Подготовь обращение: медленно работает upload.", uuid4().hex)
        assert message["state"] == "completed" and message["proposals"], message
        proposal = message["proposals"][-1]["proposal_id"]
        body = {"idempotency_key": "runtime-confirm"}
        first = await runner.call("POST", "/proposals/" + proposal + "/confirm", "alice", space, body)
        second = await runner.call("POST", "/proposals/" + proposal + "/confirm", "alice", space, body)
        assert first["ticket_id"] == second["ticket_id"]
        before = await runner.call("GET", "/admin/snapshot", "alice", space)
        seeds = []
        for attempt in range(2):
            await runner.call("POST", "/seed", "alice", space, domain=True)
            seeds.append(await runner.call("POST", "/admin/seed", "alice", space))
        after = await runner.call("GET", "/admin/snapshot", "alice", space)
        assert before["tickets"] == after["tickets"]
        assert all(seed["new_chunks"] == 0 for seed in seeds)
        write_json(directory / "seed-and-confirmation.json", {
            "message": message, "confirmations": [first, second], "seeds": seeds,
            "before": before, "after": after})
        history = await runner.call("GET", "/conversations/" + conversation, "alice", space)
        if arguments.restart_stack:
            await asyncio.to_thread(subprocess.run, ["docker", "compose", "down"], check=True, timeout=120, capture_output=True)
            await asyncio.to_thread(subprocess.run, ["docker", "compose", "up", "-d"], check=True, timeout=120, capture_output=True)
        else:
            await asyncio.to_thread(subprocess.run, ["docker", "compose", "restart", "app"], check=True, timeout=120, capture_output=True)
        health = await wait_ready(runner.client, arguments.url)
        restored = await runner.call("GET", "/conversations/" + conversation, "alice", space)
        assert restored == history
        memories = await runner.call("GET", "/memory?query=OS", "alice", space)
        assert any(item["id"] == memory["id"] and item["value"] == "Linux" for item in memories)
        ticket = await runner.call("GET", "/tickets/" + first["ticket_id"], "alice", space, domain=True)
        assert ticket["ticket_id"] == first["ticket_id"]
        response = await runner.client.get(arguments.jaeger_url + "/api/traces", params={
            "service": "nimbus-agent", "tags": json.dumps({"request_id": message["request_id"]}), "limit": 5})
        response.raise_for_status()
        traces = response.json()["data"]
        assert traces, "Request trace was not found in Jaeger after restart"
        write_json(directory / "jaeger.json", traces)
        write_json(directory / "summary.json", {
            "real_provider": True, "space": space, "conversation_id": conversation,
            "switches": [item["config"] for item in switches], "restart_stack": arguments.restart_stack,
            "history_preserved": restored == history, "memory_preserved": True, "ticket_preserved": True,
            "seed_idempotent": True, "confirmation_idempotent": True, "jaeger_trace_preserved": True,
            "health": health, "time": time.time()})
        print("Runtime verification passed:", directory)
    finally:
        try:
            if original:
                await runner.call("POST", "/admin/release/" + original, "alice", space)
        finally:
            await runner.client.aclose()


if __name__ == "__main__":
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--domain-url", default="http://localhost:8001")
    parser.add_argument("--jaeger-url", default="http://localhost:16686")
    parser.add_argument("--restart-stack", action="store_true")
    asyncio.run(run(parser.parse_args()))
