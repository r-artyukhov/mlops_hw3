from sqlalchemy import JSON, Boolean, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from pgvector.sqlalchemy import Vector
import os


class Base(DeclarativeBase):
    pass


class Record(Base):
    __tablename__ = "domain_records"
    __table_args__ = (UniqueConstraint("space", "kind", "key"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    space: Mapped[str] = mapped_column(String, default="live")
    kind: Mapped[str] = mapped_column(String)
    key: Mapped[str] = mapped_column(String)
    value: Mapped[dict] = mapped_column(JSON)


class Write(Base):
    __tablename__ = "domain_writes"
    __table_args__ = (UniqueConstraint("space", "user_id", "key"), UniqueConstraint("space", "proposal_id"))
    id: Mapped[int] = mapped_column(primary_key=True)
    space: Mapped[str] = mapped_column(String)
    user_id: Mapped[str] = mapped_column(String)
    key: Mapped[str] = mapped_column(String)
    proposal_id: Mapped[str] = mapped_column(String)
    content_hash: Mapped[str] = mapped_column(String)
    ticket_id: Mapped[str] = mapped_column(String)


class Conversation(Base):
    __tablename__ = "app_conversations"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    space: Mapped[str] = mapped_column(String)
    user_id: Mapped[str] = mapped_column(String)
    active_request: Mapped[str | None] = mapped_column(String)


class Request(Base):
    __tablename__ = "app_requests"
    __table_args__ = (UniqueConstraint("space", "user_id", "key"),)
    id: Mapped[str] = mapped_column(String, primary_key=True)
    space: Mapped[str] = mapped_column(String)
    user_id: Mapped[str] = mapped_column(String)
    conversation_id: Mapped[str] = mapped_column(String)
    key: Mapped[str] = mapped_column(String)
    content_hash: Mapped[str] = mapped_column(String)
    state: Mapped[str] = mapped_column(String, default="running")
    input: Mapped[str] = mapped_column(Text)
    output: Mapped[str] = mapped_column(Text, default="")
    config: Mapped[dict] = mapped_column(JSON)
    started: Mapped[float] = mapped_column(Float)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)


class Proposal(Base):
    __tablename__ = "app_proposals"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    space: Mapped[str] = mapped_column(String)
    user_id: Mapped[str] = mapped_column(String)
    conversation_id: Mapped[str] = mapped_column(String)
    content: Mapped[dict] = mapped_column(JSON)
    content_hash: Mapped[str] = mapped_column(String)
    state: Mapped[str] = mapped_column(String, default="pending")
    confirmation_key: Mapped[str | None] = mapped_column(String)
    ticket_id: Mapped[str | None] = mapped_column(String)


class Memory(Base):
    __tablename__ = "app_memories"
    __table_args__ = (UniqueConstraint("space", "user_id", "key"),)
    id: Mapped[str] = mapped_column(String, primary_key=True)
    space: Mapped[str] = mapped_column(String)
    user_id: Mapped[str] = mapped_column(String)
    key: Mapped[str] = mapped_column(String)
    value: Mapped[str] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer, default=1)
    deleted: Mapped[bool] = mapped_column(Boolean, default=False)


class Chunk(Base):
    __tablename__ = "index_chunks"
    __table_args__ = (UniqueConstraint("document_id", "version", "chunk_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[str] = mapped_column(String)
    version: Mapped[int] = mapped_column(Integer)
    chunk_id: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String)
    text: Mapped[str] = mapped_column(Text)
    start: Mapped[int] = mapped_column(Integer)
    scope: Mapped[str] = mapped_column(String)
    tenant_id: Mapped[str | None] = mapped_column(String)
    current: Mapped[bool] = mapped_column(Boolean)
    index_version: Mapped[str] = mapped_column(String)
    embedding_model: Mapped[str] = mapped_column(String, default="")
    embedding: Mapped[list] = mapped_column(JSON().with_variant(Vector(int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))), "postgresql"))


class MemoryVector(Base):
    __tablename__ = "index_memories"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    version: Mapped[int] = mapped_column(Integer)
    embedding_model: Mapped[str] = mapped_column(String, default="")
    embedding: Mapped[list] = mapped_column(JSON().with_variant(Vector(int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))), "postgresql"))


class Trace(Base):
    __tablename__ = "app_traces"
    id: Mapped[int] = mapped_column(primary_key=True)
    request_id: Mapped[str] = mapped_column(String, index=True)
    name: Mapped[str] = mapped_column(String)
    time: Mapped[float] = mapped_column(Float)
    data: Mapped[dict] = mapped_column(JSON)


class Setting(Base):
    __tablename__ = "app_settings"
    key: Mapped[str] = mapped_column(String, primary_key=True)
    value: Mapped[str] = mapped_column(String)
