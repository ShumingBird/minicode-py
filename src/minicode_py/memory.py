from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field


class MemoryKind(StrEnum):
    EXPERIENCE = "experience"
    PREFERENCE = "preference"
    PROJECT = "project"
    FAILURE = "failure"


class MemoryStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class MemoryRecord(BaseModel):
    id: str
    kind: MemoryKind
    status: MemoryStatus
    title: str
    content: str
    source_session: str
    tags: list[str] = Field(default_factory=list)
    created_at: datetime


class MemoryStore:
    def __init__(self, database: Path) -> None:
        self.database = database
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def propose(
        self,
        *,
        kind: MemoryKind,
        title: str,
        content: str,
        source_session: str,
        tags: list[str] | None = None,
    ) -> str:
        memory_id = str(uuid4())
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO memories
                    (id, kind, status, title, content, source_session, tags, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    kind.value,
                    MemoryStatus.PENDING.value,
                    title,
                    content,
                    source_session,
                    json.dumps(tags or []),
                    created_at,
                ),
            )
        return memory_id

    def get(self, memory_id: str) -> MemoryRecord:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown memory: {memory_id}")
        return self._record(row)

    def approve(self, memory_id: str) -> None:
        record = self.get(memory_id)
        with self._connect() as connection:
            connection.execute(
                "UPDATE memories SET status = ? WHERE id = ?",
                (MemoryStatus.APPROVED.value, memory_id),
            )
            connection.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
            connection.execute(
                "INSERT INTO memory_fts (memory_id, title, content, tags) VALUES (?, ?, ?, ?)",
                (memory_id, record.title, record.content, " ".join(record.tags)),
            )

    def reject(self, memory_id: str) -> None:
        self.get(memory_id)
        with self._connect() as connection:
            connection.execute(
                "UPDATE memories SET status = ? WHERE id = ?",
                (MemoryStatus.REJECTED.value, memory_id),
            )
            connection.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))

    def search(self, query: str, *, limit: int = 5) -> list[MemoryRecord]:
        tokens = re.findall(r"[\w-]+", query, flags=re.UNICODE)
        if not tokens:
            return []
        match_query = " OR ".join(f'"{token}"' for token in tokens)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT memories.*
                FROM memory_fts
                JOIN memories ON memories.id = memory_fts.memory_id
                WHERE memory_fts MATCH ? AND memories.status = ?
                ORDER BY bm25(memory_fts)
                LIMIT ?
                """,
                (match_query, MemoryStatus.APPROVED.value, limit),
            ).fetchall()
        return [self._record(row) for row in rows]

    def list_pending(self) -> list[MemoryRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM memories WHERE status = ? ORDER BY created_at",
                (MemoryStatus.PENDING.value,),
            ).fetchall()
        return [self._record(row) for row in rows]

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_session TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
                USING fts5(memory_id UNINDEXED, title, content, tags)
                """
            )

    @staticmethod
    def _record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            kind=MemoryKind(row["kind"]),
            status=MemoryStatus(row["status"]),
            title=row["title"],
            content=row["content"],
            source_session=row["source_session"],
            tags=json.loads(row["tags"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )
