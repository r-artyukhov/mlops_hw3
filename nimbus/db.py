import os
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from nimbus.models import Base


class Database:
    def __init__(self, url=None):
        url = url or os.getenv("DATABASE_URL", "sqlite:///nimbus.db")
        options = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            options = {"connect_args": {"check_same_thread": False}}
            if url in {"sqlite://", "sqlite:///:memory:"}:
                options["poolclass"] = StaticPool
        self.engine = create_engine(url, **options)
        self.factory = sessionmaker(self.engine, expire_on_commit=False)

    def initialize(self):
        if self.engine.dialect.name == "postgresql":
            with self.engine.begin() as connection:
                connection.execute(text("SELECT pg_advisory_xact_lock(731997)"))
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                Base.metadata.create_all(connection)
                dimensions = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))
                if not 1 <= dimensions <= 16000:
                    raise ValueError("Invalid embedding dimensions")
                for table in ("index_chunks", "index_memories"):
                    stored_type = connection.scalar(text("SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = to_regclass(:table) AND attname = 'embedding'"), {"table": table})
                    if stored_type != f"vector({dimensions})":
                        connection.execute(text(f"DELETE FROM {table}"))
                        connection.execute(text(f"ALTER TABLE {table} ALTER COLUMN embedding TYPE vector({dimensions}) USING embedding::vector({dimensions})"))
        else:
            Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self):
        with self.factory() as session:
            with session.begin():
                yield session
