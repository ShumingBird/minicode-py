from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from minicode_py.models import SessionEvent, SessionEventType


class SessionMetadata(BaseModel):
    id: str
    name: str
    workspace: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    parent_session_id: str | None = None


class SessionSearchHit(BaseModel):
    session_id: str
    event_id: str
    event_type: SessionEventType
    content: str
    timestamp: datetime


class SessionStore:
    def __init__(self, root: Path, *, workspace: Path) -> None:
        self.root = root
        self.workspace = workspace.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_database = self.root / "sessions-fts.db"
        rebuild = not self.index_database.exists()
        self._initialize_index()
        if rebuild:
            self._rebuild_index()

    def create(self, name: str = "session", *, parent_session_id: str | None = None) -> str:
        session_id = str(uuid4())
        metadata = SessionMetadata(
            id=session_id,
            name=name,
            workspace=str(self.workspace),
            parent_session_id=parent_session_id,
        )
        self._metadata_path(session_id).write_text(
            metadata.model_dump_json(indent=2), encoding="utf-8"
        )
        self._events_path(session_id).touch()
        return session_id

    def append(self, session_id: str, event: SessionEvent) -> None:
        self._require_session(session_id)
        with self._events_path(session_id).open("a", encoding="utf-8") as stream:
            stream.write(event.model_dump_json())
            stream.write("\n")
        self._index_event(session_id, event)

    def load(self, session_id: str) -> list[SessionEvent]:
        self._require_session(session_id)
        events: list[SessionEvent] = []
        for line in self._events_path(session_id).read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(SessionEvent.model_validate_json(line))
        return events

    def resume(self, session_id: str) -> list[SessionEvent]:
        events = self.load(session_id)
        boundary = 0
        for index, event in enumerate(events):
            if event.type is SessionEventType.COMPACTION:
                boundary = index
        return events[boundary:]

    def fork(self, session_id: str, *, name: str = "fork") -> str:
        fork_id = self.create(name=name, parent_session_id=session_id)
        for event in self.load(session_id):
            self.append(fork_id, event)
        return fork_id

    def list_sessions(self) -> list[SessionMetadata]:
        metadata: list[SessionMetadata] = []
        for path in sorted(self.root.glob("*.meta.json")):
            metadata.append(SessionMetadata.model_validate_json(path.read_text(encoding="utf-8")))
        return sorted(metadata, key=lambda item: item.created_at, reverse=True)

    def delete(self, session_id: str) -> None:
        self._require_session(session_id)
        self._events_path(session_id).unlink()
        self._metadata_path(session_id).unlink()
        with self._connect_index() as connection:
            connection.execute("DELETE FROM session_fts WHERE session_id = ?", (session_id,))

    def search(self, query: str, *, limit: int = 20) -> list[SessionSearchHit]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        tokens = re.findall(r"[\w-]+", query, flags=re.UNICODE)
        if not tokens:
            return []
        match_query = " OR ".join(f'"{token}"' for token in tokens)
        with self._connect_index() as connection:
            rows = connection.execute(
                """
                SELECT session_id, event_id, event_type, content, timestamp
                FROM session_fts
                WHERE session_fts MATCH ?
                ORDER BY bm25(session_fts)
                LIMIT ?
                """,
                (match_query, limit),
            ).fetchall()
        return [
            SessionSearchHit(
                session_id=row["session_id"],
                event_id=row["event_id"],
                event_type=SessionEventType(row["event_type"]),
                content=row["content"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
            )
            for row in rows
        ]

    def _connect_index(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.index_database)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_index(self) -> None:
        with self._connect_index() as connection:
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS session_fts
                USING fts5(
                    session_id UNINDEXED,
                    event_id UNINDEXED,
                    event_type UNINDEXED,
                    content,
                    timestamp UNINDEXED
                )
                """
            )

    def _index_event(self, session_id: str, event: SessionEvent) -> None:
        with self._connect_index() as connection:
            connection.execute(
                """
                INSERT INTO session_fts
                    (session_id, event_id, event_type, content, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    event.id,
                    event.type.value,
                    event.content,
                    event.timestamp.isoformat(),
                ),
            )

    def _rebuild_index(self) -> None:
        for path in sorted(self.root.glob("*.jsonl")):
            session_id = path.name.removesuffix(".jsonl")
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._index_event(session_id, SessionEvent.model_validate_json(line))

    def _require_session(self, session_id: str) -> None:
        if not self._metadata_path(session_id).is_file():
            raise KeyError(f"Unknown session: {session_id}")

    def _events_path(self, session_id: str) -> Path:
        return self.root / f"{self._validate_session_id(session_id)}.jsonl"

    def _metadata_path(self, session_id: str) -> Path:
        return self.root / f"{self._validate_session_id(session_id)}.meta.json"

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        try:
            canonical = str(UUID(session_id))
        except ValueError as exc:
            raise KeyError(f"Unknown session: {session_id}") from exc
        if session_id != canonical:
            raise KeyError(f"Unknown session: {session_id}")
        return canonical


def export_session(store: SessionStore, session_id: str) -> str:
    """Return a stable JSON document for diagnostics and portability."""
    payload = {
        "metadata": json.loads(store._metadata_path(session_id).read_text(encoding="utf-8")),
        "events": [event.model_dump(mode="json") for event in store.load(session_id)],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
