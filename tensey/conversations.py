"""Local chat transcripts and optimistic concurrency for completed turns."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CURRENT = "current"
MAX_TITLE_LENGTH = 80

_TITLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversation_titles (
    conversation_id TEXT PRIMARY KEY NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    title TEXT NOT NULL
)
"""

_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    updated_at INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE TABLE IF NOT EXISTS turns (
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    number INTEGER NOT NULL,
    prompt TEXT NOT NULL,
    answer TEXT NOT NULL,
    meta TEXT NOT NULL,
    PRIMARY KEY (conversation_id, number)
);
CREATE TABLE IF NOT EXISTS current_conversation (
    slot INTEGER PRIMARY KEY CHECK (slot = 1),
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE
);
PRAGMA user_version = 1;
COMMIT;
"""


class ConversationError(RuntimeError):
    """The local conversation store could not complete an operation."""


class ConversationConflict(ConversationError):
    """The transcript changed while a reply was being generated."""


@dataclass(frozen=True)
class ConversationSnapshot:
    conversation_id: str
    revision: int
    turns: list[tuple[str, str]]
    use_current: bool
    needs_title: bool


class ConversationStore:
    def __init__(self) -> None:
        state_home = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
        self.path = state_home / "tensey" / "conversations.sqlite3"

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except FileExistsError:
                pass
            conn = sqlite3.connect(self.path)
            try:
                conn.execute("PRAGMA foreign_keys = ON")
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    conn.executescript(_SCHEMA)
                elif version != 1:
                    raise ConversationError(f"Unsupported conversation database version {version}.")
                # Older clients can keep using the transcript schema without title support.
                if conn.execute("SELECT 1 FROM sqlite_schema WHERE name = 'conversation_titles'").fetchone() is None:
                    conn.execute(_TITLE_SCHEMA)
                with conn:
                    conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                    yield conn
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            raise ConversationError(f"Cannot access conversation database: {exc}") from exc

    @staticmethod
    def _current(conn: sqlite3.Connection) -> str | None:
        row = conn.execute("SELECT conversation_id FROM current_conversation WHERE slot = 1").fetchone()
        return row[0] if row else None

    @staticmethod
    def _lookup(conn: sqlite3.Connection, conversation_id: str) -> tuple[str, int]:
        try:
            canonical_id = str(uuid.UUID(conversation_id))
        except ValueError as exc:
            raise ValueError(f"Invalid conversation ID: {conversation_id!r}") from exc
        row = conn.execute("SELECT revision FROM conversations WHERE id = ?", (canonical_id,)).fetchone()
        if row is None:
            raise ValueError(f"Conversation {canonical_id} was not found.")
        return canonical_id, row[0]

    @staticmethod
    def _set_current(conn: sqlite3.Connection, conversation_id: str) -> None:
        conn.execute(
            "INSERT INTO current_conversation VALUES (1, ?) "
            "ON CONFLICT(slot) DO UPDATE SET conversation_id = excluded.conversation_id",
            (conversation_id,),
        )

    def _new(self, conn: sqlite3.Connection) -> str:
        conversation_id = str(uuid.uuid4())
        conn.execute("INSERT INTO conversations (id) VALUES (?)", (conversation_id,))
        self._set_current(conn, conversation_id)
        return conversation_id

    def new(self) -> str:
        with self._connect(write=True) as conn:
            return self._new(conn)

    def use(self, conversation_id: str, limit: int | None = None) -> dict[str, Any]:
        with self._connect(write=True) as conn:
            conversation_id, revision = self._lookup(conn, conversation_id)
            self._set_current(conn, conversation_id)
            if limit is None:
                return {"conversation_id": conversation_id}
            return self._transcript(conn, conversation_id, revision, limit)

    def delete(self, conversation_id: str) -> str:
        with self._connect(write=True) as conn:
            conversation_id, _ = self._lookup(conn, conversation_id)
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return conversation_id

    def rename(self, conversation_id: str, title: str) -> dict[str, str]:
        title = " ".join(title.split())
        if not title or len(title) > MAX_TITLE_LENGTH or "\0" in title:
            raise ValueError(f"Conversation title must contain 1–{MAX_TITLE_LENGTH} characters.")
        with self._connect(write=True) as conn:
            conversation_id, _ = self._lookup(conn, conversation_id)
            conn.execute(
                "INSERT INTO conversation_titles VALUES (?, ?) "
                "ON CONFLICT(conversation_id) DO UPDATE SET title = excluded.title",
                (conversation_id, title),
            )
        return {"conversation_id": conversation_id, "title": title}

    def set_first_title(self, snapshot: ConversationSnapshot, title: str) -> str:
        with self._connect(write=True) as conn:
            conversation_id = snapshot.conversation_id
            if snapshot.use_current and self._current(conn) != conversation_id:
                raise ConversationConflict("The current conversation changed. Open it and retry your message.")
            conn.execute(
                "INSERT OR IGNORE INTO conversation_titles "
                "SELECT id, ? FROM conversations WHERE id = ? AND revision = 0",
                (title, conversation_id),
            )
            row = conn.execute("SELECT title FROM conversation_titles WHERE conversation_id = ?", (conversation_id,)).fetchone()
            if row is None:
                raise ConversationConflict("The conversation changed or was deleted. Reload its history and retry.")
            return row[0]

    def list(self) -> dict[str, Any]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id AS conversation_id, revision AS turn_count, created_at, updated_at, "
                "(SELECT substr(prompt, 1, 120) FROM turns "
                "WHERE conversation_id = conversations.id AND number = 1) AS first_prompt, "
                "(SELECT title FROM conversation_titles WHERE conversation_id = conversations.id) AS title "
                "FROM conversations ORDER BY updated_at DESC, rowid DESC"
            )
            return {"current_id": self._current(conn), "conversations": [dict(row) for row in rows]}

    def show(self, selector: str, limit: int | None) -> dict[str, Any]:
        with self._connect() as conn:
            conversation_id = self._current(conn) if selector == CURRENT else selector
            if conversation_id is None:
                return {"conversation_id": None, "revision": 0, "turns": []}
            conversation_id, revision = self._lookup(conn, conversation_id)
            return self._transcript(conn, conversation_id, revision, limit)

    @staticmethod
    def _transcript(conn: sqlite3.Connection, conversation_id: str, revision: int, limit: int | None) -> dict[str, Any]:
        rows = conn.execute(
            "SELECT number, prompt, answer, meta FROM turns WHERE conversation_id = ? "
            "ORDER BY number DESC LIMIT ?",
            (conversation_id, min(limit, revision) if limit is not None else -1),
        ).fetchall()
        turns = [
            {"number": number, "prompt": prompt, "answer": answer, "meta": json.loads(meta)}
            for number, prompt, answer, meta in reversed(rows)
        ]
        return {"conversation_id": conversation_id, "revision": revision, "turns": turns}

    def snapshot(self, selector: str, max_history_bytes: int) -> ConversationSnapshot:
        use_current = selector == CURRENT
        with self._connect(write=use_current) as conn:
            conversation_id = (self._current(conn) or self._new(conn)) if use_current else selector
            conversation_id, revision = self._lookup(conn, conversation_id)
            rows = conn.execute(
                "SELECT prompt, answer FROM turns WHERE conversation_id = ? ORDER BY number DESC",
                (conversation_id,),
            )
            recent = []
            for prompt, answer in rows:
                max_history_bytes -= len(prompt.encode("utf-8")) + len(answer.encode("utf-8"))
                if max_history_bytes < 0:
                    break
                recent.append((prompt, answer))
            title_exists = conn.execute(
                "SELECT 1 FROM conversation_titles WHERE conversation_id = ?", (conversation_id,),
            ).fetchone() is not None
            return ConversationSnapshot(conversation_id, revision, list(reversed(recent)), use_current,
                                        revision == 0 and not title_exists)

    def append(self, snapshot: ConversationSnapshot, prompt: str, answer: str, meta: dict[str, Any]) -> int:
        with self._connect(write=True) as conn:
            conversation_id = snapshot.conversation_id
            if snapshot.use_current and self._current(conn) != conversation_id:
                raise ConversationConflict("The current conversation changed. Open it and retry your message.")
            updated = conn.execute(
                "UPDATE conversations SET revision = revision + 1, updated_at = unixepoch() "
                "WHERE id = ? AND revision = ?",
                (conversation_id, snapshot.revision),
            )
            if updated.rowcount != 1:
                raise ConversationConflict("The conversation changed or was deleted. Reload its history and retry.")
            revision = snapshot.revision + 1
            conn.execute(
                "INSERT INTO turns VALUES (?, ?, ?, ?, ?)",
                (conversation_id, revision, prompt, answer, json.dumps(meta, ensure_ascii=False)),
            )
            return revision
