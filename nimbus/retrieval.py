import math
import re
from uuid import uuid4

from fastapi import HTTPException
from pgvector.sqlalchemy import Vector
from sqlalchemy import cast, delete, select, update

from nimbus.models import Chunk, Memory, MemoryVector
from nimbus.settings import ROOT, digest, read_jsonl


def cosine(left, right):
    denominator = math.sqrt(sum(value * value for value in left) * sum(value * value for value in right))
    return sum(first * second for first, second in zip(left, right)) / denominator if denominator else 0


class Retrieval:
    def __init__(self, database, embeddings):
        self.db = database
        self.embeddings = embeddings

    async def seed(self, config, documents=None):
        documents = documents if documents is not None else read_jsonl(ROOT / "data/knowledge.jsonl")
        index_version = digest({"corpus": documents, "embedding": self.embeddings.version, "chunk_chars": config["chunk_chars"]})
        prepared = []
        for document in documents:
            for start in range(0, len(document["text"]), config["chunk_chars"]):
                prepared.append({**document, "text": document["text"][start:start + config["chunk_chars"]],
                                 "start": start, "chunk_id": start // config["chunk_chars"]})
        with self.db.session() as session:
            existing = {(chunk.document_id, chunk.version, chunk.chunk_id): chunk for chunk in session.scalars(select(Chunk))}
        missing = [item for item in prepared if (item["document_id"], item["version"], item["chunk_id"]) not in existing or
                   existing[(item["document_id"], item["version"], item["chunk_id"])].embedding_model != self.embeddings.version]
        for item in prepared:
            old = existing.get((item["document_id"], item["version"], item["chunk_id"]))
            if old and (old.text != item["text"] or old.title != item["title"] or old.scope != item["scope"] or old.tenant_id != item["tenant_id"]):
                raise ValueError("Document changed without a version increment")
        vectors = await self.embeddings.encode([item["title"] + "\n" + item["text"] for item in missing]) if missing else []
        with self.db.session() as session:
            current_versions = {}
            for chunk in existing.values():
                if chunk.current:
                    current_versions[chunk.document_id] = max(current_versions.get(chunk.document_id, 0), chunk.version)
            for document in documents:
                if document["status"] == "current" and document["version"] >= current_versions.get(document["document_id"], 0):
                    session.execute(update(Chunk).where(Chunk.document_id == document["document_id"]).values(current=False))
            for item, vector in zip(missing, vectors):
                old = existing.get((item["document_id"], item["version"], item["chunk_id"]))
                session.merge(Chunk(id=old.id if old else None, document_id=item["document_id"], version=item["version"], chunk_id=item["chunk_id"],
                                  title=item["title"], text=item["text"], start=item["start"], scope=item["scope"],
                                  tenant_id=item["tenant_id"], current=False, index_version=index_version,
                                  embedding_model=self.embeddings.version, embedding=vector))
            session.flush()
            for item in prepared:
                session.execute(update(Chunk).where(Chunk.document_id == item["document_id"], Chunk.version == item["version"],
                                                     Chunk.chunk_id == item["chunk_id"]).values(
                                                         current=item["status"] == "current" and item["version"] >= current_versions.get(item["document_id"], 0),
                                                         index_version=index_version))
        return {"chunks": len(prepared), "new_chunks": len(missing), "index_version": index_version}

    async def search(self, identity, query, config, recorder):
        vector = (await self.embeddings.encode([query]))[0]
        access = (Chunk.scope == "public") | ((Chunk.tenant_id == identity.tenant_id) &
                 ((Chunk.scope == "tenant") | ((Chunk.scope == "operator") & (identity.role == "operator"))))
        with self.db.session() as session:
            statement = select(Chunk).where(Chunk.current.is_(True), Chunk.embedding_model == self.embeddings.version, access)
            if self.db.engine.dialect.name == "postgresql":
                statement = statement.order_by(cast(Chunk.embedding, Vector(len(vector))).cosine_distance(vector)).limit(config["fetch_k"])
            chunks = list(session.scalars(statement))
        ranked = sorted([(chunk, cosine(chunk.embedding, vector)) for chunk in chunks], key=lambda item: item[1], reverse=True)[:config["fetch_k"]]
        if config["rerank"]:
            words = set(re.findall(r"\w+", query.lower()))
            ranked.sort(key=lambda item: item[1] + 0.2 * len(words & set(re.findall(r"\w+", (item[0].title + " " + item[0].text).lower()))) / max(len(words), 1), reverse=True)
        result = [{"document_id": chunk.document_id, "version": chunk.version, "chunk_id": chunk.chunk_id,
                   "text": chunk.text, "title": chunk.title, "score": score, "start": chunk.start,
                   "index_version": chunk.index_version} for chunk, score in ranked[:config["top_k"]]]
        recorder.event("retrieval", {"filters": {"current": True, "tenant_id": identity.tenant_id, "role": identity.role},
                                     "rerank": config["rerank"], "results": result})
        return result

    async def save_memory(self, identity, key, value):
        with self.db.session() as session:
            memory = session.scalar(select(Memory).where(Memory.space == identity.space, Memory.user_id == identity.user_id, Memory.key == key).with_for_update())
            if memory is None:
                memory = Memory(id=uuid4().hex, space=identity.space, user_id=identity.user_id, key=key, value=value, version=1, deleted=False)
                session.add(memory)
            else:
                memory.value = value
                memory.version += 1
                memory.deleted = False
            memory_id, version = memory.id, memory.version
        vector = (await self.embeddings.encode([value]))[0]
        with self.db.session() as session:
            session.merge(MemoryVector(id=memory_id, version=version, embedding_model=self.embeddings.version, embedding=vector))
        return {"id": memory_id, "key": key, "version": version}

    def delete_memory(self, identity, key):
        with self.db.session() as session:
            memory = session.scalar(select(Memory).where(Memory.space == identity.space, Memory.user_id == identity.user_id, Memory.key == key).with_for_update())
            if memory is None:
                raise HTTPException(404, "Memory not found")
            memory.deleted = True
            memory.version += 1
            return {"id": memory.id, "deleted": True, "version": memory.version}

    async def memories(self, identity, query):
        with self.db.session() as session:
            rows = session.execute(select(Memory, MemoryVector).join(MemoryVector, Memory.id == MemoryVector.id).where(
                Memory.space == identity.space, Memory.user_id == identity.user_id,
                Memory.deleted.is_(False), Memory.version == MemoryVector.version,
                MemoryVector.embedding_model == self.embeddings.version)).all()
        if not rows:
            return []
        vector = (await self.embeddings.encode([query]))[0]
        rows = sorted(rows, key=lambda row: cosine(row[1].embedding, vector), reverse=True)
        result = []
        with self.db.session() as session:
            for saved, _ in rows:
                memory = session.get(Memory, saved.id)
                if memory and not memory.deleted and memory.version == saved.version and memory.user_id == identity.user_id and memory.space == identity.space:
                    result.append({"id": memory.id, "key": memory.key, "value": memory.value, "version": memory.version})
                if len(result) == 3:
                    break
        return result

    async def rebuild_memory(self):
        with self.db.session() as session:
            records = list(session.scalars(select(Memory).where(Memory.deleted.is_(False))))
        vectors = await self.embeddings.encode([record.value for record in records]) if records else []
        with self.db.session() as session:
            session.execute(delete(MemoryVector))
            for memory, vector in zip(records, vectors):
                current = session.get(Memory, memory.id)
                if current and not current.deleted and current.version == memory.version:
                    session.add(MemoryVector(id=memory.id, version=memory.version, embedding_model=self.embeddings.version, embedding=vector))
        return {"indexed": len(vectors)}
