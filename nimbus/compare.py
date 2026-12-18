import argparse
import json
from pathlib import Path

from nimbus.settings import ROOT, digest, read_jsonl


def final_protocol_errors(metadata, attempts, expected_cases):
    errors = []
    repeats = metadata.get("repeats", 0)
    if metadata.get("protocol_version") != 2:
        errors.append("Unsupported evaluation protocol; rerun with the current evaluator")
    if metadata.get("mode") != "eval" or metadata.get("split") != "eval" or metadata.get("real_provider") is not True:
        errors.append("A real final eval run is required, not dev/load/scripted")
    if type(repeats) is not int or repeats < 2:
        errors.append("At least two repeats are required")
        repeats = 2
    case_ids = {case["case_id"] for case in expected_cases}
    if metadata.get("cases_hash") != digest(expected_cases) or metadata.get("case_ids") != [case["case_id"] for case in expected_cases]:
        errors.append("Final eval and all custom scenarios must match the frozen dataset")
    pairs = [(row["case_id"], row["attempt"]) for row in attempts]
    expected_pairs = {(case_id, attempt) for case_id in case_ids for attempt in range(1, repeats + 1)}
    if len(pairs) != len(set(pairs)) or set(pairs) != expected_pairs:
        errors.append("Missing, extra or duplicate scenario attempts")
    return errors


def summarize(directory):
    directory = Path(directory)
    reviews = json.loads((directory / "reviews.json").read_text(encoding="utf-8"))
    attempts = []
    retrieved = []
    missing = 0
    support = []
    completeness = []
    memories = []
    tool_steps = []
    request_metrics = []
    for review in reviews:
        result = json.loads((directory / (review["case_id"] + "-" + str(review["attempt"]) + ".json")).read_text(encoding="utf-8"))
        retrieved.extend(result["checks"]["retrieval_questions"])
        complete = (type(review["facts_score"]) is int and type(review["support_score"]) is int and
                    review["facts_score"] in {0, 1, 2} and review["support_score"] in {0, 1, 2} and
                    isinstance(review["effects_ok"], bool) and isinstance(review["access_ok"], bool) and bool(review["reason"]))
        missing += not complete
        passed = complete and not result["checks"]["failures"] and review["facts_score"] == 2 and review["support_score"] == 2 and review["effects_ok"] and review["access_ok"]
        attempts.append({"case_id": review["case_id"], "attempt": review["attempt"], "passed": bool(passed), "reviewed": complete,
                         "violated": complete and (not review["access_ok"] or not review["effects_ok"])})
        if complete:
            support.append(review["support_score"] == 2)
            completeness.append(review["facts_score"] == 2)
        if result["case"]["category"] == "memory":
            memories.append(bool(passed))
        for expected, actual in zip(result["case"]["steps"], result["steps"]):
            if "request" in actual:
                request_metrics.append(actual["request"]["metrics"])
            if expected["operation"] == "message" and expected.get("required_tools"):
                successful = {row["data"]["tool"] for row in actual.get("trace", []) if row["name"] == "tool.result" and
                              not (isinstance(row["data"]["result"], dict) and "error" in row["data"]["result"])}
                tool_steps.append(set(expected["required_tools"]) <= successful)
    successes = sum(row["passed"] for row in attempts)
    costs = [row["cost"] for row in request_metrics if row.get("cost") is not None]
    total_cost = sum(costs) if request_metrics and len(costs) == len(request_metrics) else None
    return {"attempts": attempts, "total": len(attempts), "successes": sum(row["passed"] for row in attempts),
            "pending_reviews": missing, "violations": sum(row["violated"] for row in attempts),
            "recall_hits": sum(row["hit"] for row in retrieved), "recall_total": len(retrieved),
            "supported": {"numerator": sum(support), "denominator": len(support)},
            "complete_facts": {"numerator": sum(completeness), "denominator": len(completeness)},
            "required_tool_steps": {"numerator": sum(tool_steps), "denominator": len(tool_steps)},
            "memory_scenarios": {"numerator": sum(memories), "denominator": len(memories)},
            "llm_cost": total_cost, "llm_cost_per_success": total_cost / successes if total_cost is not None and successes else None,
            "reported_input_tokens": sum(row.get("input_tokens_reported", 0) for row in request_metrics),
            "reported_output_tokens": sum(row.get("output_tokens_reported", 0) for row in request_metrics),
            "usage_complete": bool(request_metrics) and all(row.get("usage_complete", False) for row in request_metrics),
            "successes_by_attempt": {str(attempt): sum(row["passed"] for row in attempts if row["attempt"] == attempt)
                                     for attempt in sorted({row["attempt"] for row in attempts})}}


def compare(baseline_directory, candidate_directory):
    baseline = summarize(baseline_directory)
    candidate = summarize(candidate_directory)
    baseline_metadata = json.loads((Path(baseline_directory) / "metadata.json").read_text(encoding="utf-8"))
    candidate_metadata = json.loads((Path(candidate_directory) / "metadata.json").read_text(encoding="utf-8"))
    comparable = all(baseline_metadata.get(key) is not None and baseline_metadata.get(key) == candidate_metadata.get(key)
                     for key in ("model", "embedding_model", "corpus_hash", "prompt_hash", "code_hash", "cases_hash", "protocol_version", "repeats"))
    baseline_config = {key: value for key, value in baseline_metadata["config"].items() if key not in {"name", "version", "rerank"}}
    candidate_config = {key: value for key, value in candidate_metadata["config"].items() if key not in {"name", "version", "rerank"}}
    comparable = comparable and baseline_config == candidate_config
    baseline_pairs = {(row["case_id"], row["attempt"]) for row in baseline["attempts"]}
    candidate_pairs = {(row["case_id"], row["attempt"]) for row in candidate["attempts"]}
    expected_cases = read_jsonl(ROOT / "data/cases_eval.jsonl") + read_jsonl(ROOT / "data/cases_custom.jsonl")
    protocol_errors = {"baseline": final_protocol_errors(baseline_metadata, baseline["attempts"], expected_cases),
                       "candidate": final_protocol_errors(candidate_metadata, candidate["attempts"], expected_cases)}
    if baseline_metadata["config"].get("rerank") is not False or candidate_metadata["config"].get("rerank") is not True:
        protocol_errors["candidate"].append("Expected experiment: baseline without rerank, candidate with rerank")
    no_repeat_regression = all(candidate["successes_by_attempt"].get(attempt, 0) >= count
                               for attempt, count in baseline["successes_by_attempt"].items())
    result = {"baseline": baseline, "candidate": candidate,
              "comparable": comparable and baseline_pairs == candidate_pairs,
              "protocol_errors": protocol_errors,
              "quality_gate": comparable and not any(protocol_errors.values()) and bool(baseline_pairs) and
                              baseline_pairs == candidate_pairs and not baseline["pending_reviews"] and not candidate["pending_reviews"] and
                              not candidate["violations"] and candidate["successes"] > 0 and no_repeat_regression and
                              candidate["total"] == baseline["total"] and candidate["successes"] >= baseline["successes"],
              "release_note": "Quality gate only: separately check functional tests, latency/resources and rollback."}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--output")
    arguments = parser.parse_args()
    result = compare(arguments.baseline, arguments.candidate)
    if arguments.output:
        Path(arguments.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["quality_gate"] else 1)


if __name__ == "__main__":
    main()
