import asyncio
import json
import os
import time

import httpx

from nimbus.schemas import Action, model_tools


class ProviderOutputLimit(ValueError):
    pass


class Provider:
    def __init__(self, client=None):
        self.client = client
        self.base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("LLM_MODEL", "qwen3:8b")

    async def health(self):
        try:
            async with httpx.AsyncClient(timeout=5, transport=self.client, trust_env=False) as client:
                response = await client.get(self.base_url + "/api/tags")
                response.raise_for_status()
                models = {model["name"] for model in response.json()["models"]}
                embedding_model = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
                return {"available": self.model in models, "model": self.model,
                        "embeddings_available": embedding_model in models, "embedding_model": embedding_model,
                        "check": "Local Ollama model inventory"}
        except (httpx.HTTPError, ValueError, KeyError) as error:
            return {"available": False, "reason": type(error).__name__, "model": self.model}

    async def complete(self, messages, config, recorder, streaming=False):
        payload = {"model": self.model, "messages": messages, "stream": streaming, "think": config["think"],
                   "keep_alive": "30m", "options": {"temperature": config["temperature"],
                   "num_predict": config["max_output_tokens"], "num_ctx": config["context_tokens"]}}
        if not streaming:
            payload["tools"] = model_tools()
        emitted = False
        for attempt in range(config["retries"] + 1):
            started = time.perf_counter()
            first = None
            usage = None
            done = None
            recorder.event("llm.start", {"model": self.model, "backend": "ollama", "prompt_version": config["prompt_version"],
                                         "temperature": config["temperature"], "max_tokens": config["max_output_tokens"],
                                         "context_tokens": config["context_tokens"], "think": config["think"],
                                         "attempt": attempt, "stream": streaming, "messages": messages})
            try:
                async with httpx.AsyncClient(timeout=config["http_timeout"], transport=self.client, trust_env=False) as client:
                    if streaming:
                        async with client.stream("POST", self.base_url + "/api/chat", json=payload) as response:
                            response.raise_for_status()
                            async for line in response.aiter_lines():
                                if not line.strip():
                                    continue
                                data = json.loads(line)
                                if "error" in data:
                                    raise RuntimeError("Ollama stream error")
                                fragment = data.get("message", {}).get("content", "")
                                if fragment:
                                    first = first if first is not None else time.perf_counter() - started
                                    emitted = True
                                    yield fragment
                                if data.get("done"):
                                    done = data
                    else:
                        response = await client.post(self.base_url + "/api/chat", json=payload)
                        response.raise_for_status()
                        done = response.json()
                    if not done or not done.get("done"):
                        raise ValueError("Ollama response ended without completion")
                    if "prompt_eval_count" in done and "eval_count" in done:
                        usage = {"prompt_tokens": done["prompt_eval_count"], "completion_tokens": done["eval_count"]}
                    if done.get("done_reason") == "length":
                        raise ProviderOutputLimit("Local output limit reached")
                    if not streaming:
                        message = done["message"]
                        calls = message.get("tool_calls", [])
                        if calls:
                            actions = [Action(tool=call["function"]["name"], arguments=call["function"]["arguments"]) for call in calls]
                        elif message.get("content", "").strip():
                            actions = [Action(tool="answer", arguments={})]
                        else:
                            raise ValueError("Empty model response")
                        for action in actions:
                            yield action
                recorder.event("llm.end", {"duration": time.perf_counter() - started, "ttft": first,
                                          "usage": usage, "attempt": attempt, "status": "completed", "cost": None,
                                          "cost_unavailable_reason": "Local inference: hardware and electricity costs are not estimated",
                                          "load_seconds": done.get("load_duration", 0) / 1e9,
                                          "generation_seconds": done.get("eval_duration", 0) / 1e9})
                return
            except (httpx.HTTPError, ValueError, KeyError, RuntimeError) as error:
                status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                retryable = isinstance(error, httpx.TransportError) or status == 429 or (status is not None and status >= 500)
                retry = retryable and not emitted and attempt < config["retries"]
                recorder.event("llm.end", {"duration": time.perf_counter() - started, "ttft": first,
                                          "status": "error", "error": type(error).__name__, "http_status": status,
                                          "attempt": attempt, "retry": retry, "usage": usage, "cost": None})
                if not retry:
                    raise
                await asyncio.sleep(min(0.5 * 2 ** attempt, 2))


class Embeddings:
    def __init__(self, transport=None):
        self.transport = transport
        self.base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
        self.dimensions = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))
        self.version = self.model + ":" + str(self.dimensions)

    async def encode(self, texts):
        if not texts:
            return []
        async with httpx.AsyncClient(timeout=120, transport=self.transport, trust_env=False) as client:
            response = await client.post(self.base_url + "/api/embed", json={"model": self.model, "input": texts,
                                         "dimensions": self.dimensions, "truncate": False, "keep_alive": "30m"})
            response.raise_for_status()
            vectors = response.json()["embeddings"]
            if len(vectors) != len(texts) or any(len(vector) != self.dimensions for vector in vectors):
                raise ValueError("Embedding dimensions mismatch")
            return vectors
