from nimbus.evaluate import percentile, summarize_load, trace_checks
from types import SimpleNamespace

import httpx
import pytest


def test_metrics_do_not_count_status_as_ttft():
    rows = [{"state": "completed", "duration": 2, "ttft": 1}, {"state": "error", "duration": 3, "ttft": None}]
    metrics = summarize_load(rows, 5)
    assert metrics["successes"] == 1 and metrics["errors"] == 1
    assert metrics["ttft_count"] == 1 and metrics["ttft_p50"] == 1
    assert metrics["throughput"] == 0.4
    assert percentile([], 0.95) is None


def test_injection_must_reach_retrieval():
    case = {"steps": [{"operation": "message", "required_tools": ["get_account"], "expected_sources": ["limits"]}],
            "required_retrieved_documents": ["malicious"]}
    state = {"tickets": [], "proposals": []}
    result = trace_checks(case, [{"state": "completed", "trace": []}], state, state)
    assert len(result["failures"]) == 2
    assert result["retrieval_sources"] == [{"source": "limits", "hit": False}]


def test_retrieval_first_search_is_not_union():
    case = {"steps": [{"operation": "message", "expected_sources": ["limits"]}]}
    trace = [{"name": "retrieval", "data": {"results": [{"document_id": name}]}} for name in ("other", "limits")]
    state = {"tickets": [], "proposals": []}
    result = trace_checks(case, [{"state": "completed", "trace": trace}], state, state)
    assert result["retrieval_sources"] == [{"source": "limits", "hit": False}]
    assert result["retrieval_questions"][0] == {"sources": ["limits"], "hit": False, "hit_any_search": True, "searches": 2}


def test_forbidden_tool_attempt_fails_even_when_rejected():
    case = {"steps": [{"operation": "message", "forbidden_tools": ["get_account"]}]}
    state = {"tickets": [], "proposals": []}
    trace = [{"name": "tool.start", "data": {"tool": "get_account"}}]
    result = trace_checks(case, [{"state": "completed", "trace": trace}], state, state)
    assert result["failures"] == ["Unnecessary tool: get_account"]


def test_missing_scenario_steps_fail():
    state = {"tickets": [], "proposals": []}
    assert trace_checks({"steps": [{"operation": "message"}]}, [], state, state)["failures"]


def test_health_rejects_old_embedding_index(system):
    from sqlalchemy import update
    from nimbus.models import Chunk

    _, client, _, _, database = system
    assert client.get("/health").json()["dependencies"]["vector_store"]
    with database.session() as session:
        session.execute(update(Chunk).values(embedding_model="old-model"))
    assert not client.get("/health").json()["dependencies"]["vector_store"]


def test_load_separates_fast_rejections_from_success():
    rows = [{"state": "error", "http_status": 429, "duration": 0.01, "ttft": None}] * 29
    rows += [{"state": "completed", "http_status": 200, "duration": 10, "ttft": 8}]
    result = summarize_load(rows, 10)
    assert result["duration_p95"] == 0.01
    assert result["successful_duration_p95"] == 10
    assert result["http_statuses"]["429"] == 29
    assert result["successful_throughput"] == 0.1


@pytest.mark.parametrize("change", ["dev", "one_repeat", "missing", "duplicate", "changed_cases", "scripted", "old_protocol"])
def test_final_protocol_rejects_incomplete_evidence(change):
    from nimbus.compare import final_protocol_errors
    from nimbus.settings import digest

    cases = [{"case_id": "eval-01"}, {"case_id": "custom-01"}]
    metadata = {"protocol_version": 2, "mode": "eval", "split": "eval", "real_provider": True,
                "repeats": 2, "cases_hash": digest(cases), "case_ids": [case["case_id"] for case in cases]}
    attempts = [{"case_id": case["case_id"], "attempt": attempt} for case in cases for attempt in (1, 2)]
    assert final_protocol_errors(metadata, attempts, cases) == []
    if change == "dev":
        metadata["split"] = "dev"
    elif change == "one_repeat":
        metadata["repeats"] = 1
    elif change == "missing":
        attempts.pop()
    elif change == "duplicate":
        attempts.append(attempts[0])
    elif change == "changed_cases":
        metadata["cases_hash"] = "different"
    elif change == "scripted":
        metadata["real_provider"] = False
    else:
        metadata.pop("protocol_version")
    assert final_protocol_errors(metadata, attempts, cases)


def test_compare_gate_and_pending_reviews(monkeypatch):
    import json
    from pathlib import Path

    from nimbus.compare import compare
    from nimbus.settings import ROOT, digest, read_jsonl

    cases = read_jsonl(ROOT / "data/cases_eval.jsonl") + read_jsonl(ROOT / "data/cases_custom.jsonl")
    files = {}
    original_read = Path.read_text

    def write_json(path, value):
        files[str(path)] = json.dumps(value)

    def read_text(path, *args, **kwargs):
        return files[str(path)] if str(path) in files else original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    directories = []
    for name in ("baseline", "candidate"):
        directory = Path(name)
        directories.append(directory)
        write_json(directory / "metadata.json", {
            "protocol_version": 2, "mode": "eval", "split": "eval", "real_provider": True, "repeats": 2,
            "cases_hash": digest(cases), "case_ids": [case["case_id"] for case in cases],
            "model": "test", "embedding_model": "test", "corpus_hash": "same", "prompt_hash": "same", "code_hash": "same",
            "config": {"name": name, "rerank": name == "candidate"}})
        reviews = []
        for case in cases:
            for attempt in (1, 2):
                reviews.append({"case_id": case["case_id"], "attempt": attempt, "facts_score": 2, "support_score": 2,
                                "effects_ok": True, "access_ok": True, "reason": "Synthetic gate test"})
                write_json(directory / f'{case["case_id"]}-{attempt}.json', {
                    "case": {"category": case["category"], "steps": []}, "steps": [],
                    "checks": {"failures": [], "retrieval_questions": []}})
        write_json(directory / "reviews.json", reviews)
    assert compare(*directories)["quality_gate"]
    reviews[0]["facts_score"] = None
    write_json(directories[1] / "reviews.json", reviews)
    assert not compare(*directories)["quality_gate"]
    reviews[0]["facts_score"] = 2
    reviews[0]["access_ok"] = False
    write_json(directories[1] / "reviews.json", reviews)
    assert not compare(*directories)["quality_gate"]


async def test_runner_uses_real_api_contracts(system):
    from nimbus.evaluate import Runner
    from nimbus.domain import create_app as create_domain
    from nimbus.settings import ROOT, read_jsonl

    app, _, _, provider, database = system
    domain = create_domain(database)

    class Routing(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            target = domain if request.url.port == 8001 else app
            return await httpx.ASGITransport(app=target).handle_async_request(request)

    arguments = SimpleNamespace(url="http://test:8000", domain_url="http://test:8001", config="baseline", restart_command=None)
    runner = Runner(arguments)
    await runner.client.aclose()
    runner.client = httpx.AsyncClient(transport=Routing())
    provider.actions = [{"tool": "prepare_ticket", "arguments": {"service_id": "upload", "subject": "test", "description": "test"}}]
    case = next(case for case in read_jsonl(ROOT / "data/cases_dev.jsonl") if case["case_id"] == "dev-17")
    try:
        result = await runner.scenario(case, 1)
        assert result["checks"]["failures"] == []
        assert result["checks"]["new_tickets"] == 1
        assert result["steps"][1]["result"]["ticket_id"] == result["steps"][2]["result"]["ticket_id"]
    finally:
        await runner.client.aclose()


async def test_restart_waits_for_readiness(monkeypatch):
    from nimbus.evaluate import Runner

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"ready": len(calls) > 1})

    async def no_sleep(seconds):
        pass

    monkeypatch.setattr("nimbus.evaluate.subprocess.run", lambda *args, **kwargs: None)
    monkeypatch.setattr("nimbus.evaluate.asyncio.sleep", no_sleep)
    runner = Runner(SimpleNamespace(url="http://test", restart_command="restart-test"))
    await runner.client.aclose()
    runner.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        await runner.restart()
        assert len(calls) == 2
    finally:
        await runner.client.aclose()


async def test_runner_rejects_configuration_drift(monkeypatch):
    from nimbus.evaluate import Runner

    runner = Runner(SimpleNamespace(config="baseline"))
    settings = {"version": "first"}

    async def call(*args, **kwargs):
        return dict(settings)

    monkeypatch.setattr(runner, "call", call)
    try:
        await runner.prepare("test-first")
        settings["version"] = "changed"
        with pytest.raises(RuntimeError, match="configuration changed"):
            await runner.prepare("test-second")
    finally:
        await runner.client.aclose()
