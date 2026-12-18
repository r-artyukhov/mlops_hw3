import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def config(name=None):
    name = name or os.getenv("ACTIVE_CONFIG", "baseline")
    if name not in {"baseline", "candidate"}:
        raise ValueError("Unknown configuration")
    value = json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))
    if "extends" in value:
        value = {**config(value.pop("extends")), **value}
    value.pop("version", None)
    value["model"] = os.getenv("LLM_MODEL", "qwen3:8b")
    value["ollama_url"] = os.getenv("OLLAMA_URL", "http://localhost:11434")
    value["embedding_model"] = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    value["embedding_dimensions"] = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))
    value["prompt_hash"] = digest({key: (ROOT / "prompts" / (value[key] + ".txt")).read_text(encoding="utf-8")
                                   for key in ("prompt_version", "planner_prompt_version", "answer_prompt_version")})
    from nimbus.schemas import TOOLS, model_tools
    value["tool_schema_hash"] = digest({"schemas": {name: schema.model_json_schema() for name, schema in TOOLS.items()},
                                      "model_tools": model_tools()})
    value["version"] = digest(value)
    return value


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def source_hash():
    return digest({path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
                   for path in sorted((ROOT / "nimbus").glob("*.py"))})
