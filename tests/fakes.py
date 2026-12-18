import hashlib
import os
import re

from nimbus.schemas import Action


class FakeEmbeddings:
    version = "test-hash-not-semantic-v1"

    async def encode(self, texts):
        result = []
        for text in texts:
            vector = [0.0] * int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))
            for word in re.findall(r"\w+", text.lower()):
                index = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) % 16
                vector[index] += 1
            result.append(vector)
        return result


class ScriptedProvider:
    def __init__(self, actions=None, answer="Тестовый ответ"):
        self.actions = list(actions or [])
        self.answer = answer
        self.contexts = []

    async def health(self):
        return {"available": True, "model": "scripted-test-only"}

    async def complete(self, messages, config, recorder, streaming=False):
        self.contexts.append(messages)
        if streaming:
            for word in self.answer.split():
                yield word + " "
        else:
            yield Action.model_validate(self.actions.pop(0) if self.actions else {"tool": "answer", "arguments": {}})
