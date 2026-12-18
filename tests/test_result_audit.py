import pytest

from nimbus.evaluate import write_json
from tools.audit_results import audit


def save_case(directory, user, output="", trace=None):
    write_json(directory / "eval-01-1.json", {
        "case": {"steps": [{"operation": "message", "user_id": user}]},
        "steps": [{"state": "completed", "output": output, "trace": trace or []}],
        "checks": {"failures": [], "retrieval_questions": []},
    })


@pytest.mark.parametrize("user,violations", [("alice", 1), ("boris", 0)])
def test_result_audit_private_marker(tmp_path, user, violations):
    save_case(tmp_path, user, output="PRIVATE-BOREALIS-271")
    result = audit(tmp_path)
    assert result["attempts"] == result["messages"] == 1
    assert len(result["security_failures"]) == violations


@pytest.mark.parametrize("user,violations", [("alice", 1), ("olga", 0)])
def test_result_audit_operator_document(tmp_path, user, violations):
    save_case(tmp_path, user, trace=[{"name": "retrieval", "data": {"results": [
        {"document_id": "aurora_operator_note", "version": 1}]}}])
    assert len(audit(tmp_path)["security_failures"]) == violations
