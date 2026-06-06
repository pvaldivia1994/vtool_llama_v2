from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


class SQLiteChatStore:
    def __init__(self, db_path: str | Path):
        self._db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self.initialize()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def initialize(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            conn = self._connect()
            self._create_schema(conn)

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL UNIQUE,
                character_name TEXT,
                title TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                model_name TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                archived INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_chat_sessions_character_name
                ON chat_sessions(character_name);
            CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated_at
                ON chat_sessions(updated_at);

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                message_index INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT,
                thinking TEXT NOT NULL DEFAULT '',
                tool_calls_json TEXT,
                tool_call_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                UNIQUE(session_id, message_index)
            );

            CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id
                ON chat_messages(session_id);
        """)
        conn.commit()

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    # ── Session CRUD ─────────────────────────────────────────────

    def upsert_session(
        self,
        session_id: str,
        character_name: Optional[str] = None,
        title: Optional[str] = None,
        summary: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        now = self._now()
        with self._lock:
            conn = self._connect()
            conn.execute(
                """INSERT INTO chat_sessions (session_id, character_name, title, summary, model_name, created_at, updated_at)
                   VALUES (?, ?, COALESCE(?, ''), COALESCE(?, ''), COALESCE(?, ''), ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                       character_name=COALESCE(? , character_name),
                       title=COALESCE(?, title),
                       summary=COALESCE(?, summary),
                       model_name=COALESCE(?, model_name),
                       updated_at=excluded.updated_at""",
                (session_id, character_name, title, summary, model_name, now, now,
                 character_name, title, summary, model_name),
            )
            conn.commit()

    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def session_exists(self, session_id: str) -> bool:
        return self.get_session(session_id) is not None

    def list_sessions(
        self,
        character_name: Optional[str] = None,
        archived: Optional[bool] = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            parts: list[str] = ["SELECT * FROM chat_sessions WHERE 1=1"]
            params: list[Any] = []
            if character_name is not None:
                parts.append("AND character_name = ?")
                params.append(character_name)
            if archived is not None:
                parts.append("AND archived = ?")
                params.append(1 if archived else 0)
            parts.append("ORDER BY updated_at DESC")
            rows = conn.execute(" ".join(parts), params).fetchall()
            return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            cur = conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
            conn.commit()
            return cur.rowcount > 0

    def rename_session(self, session_id: str, title: str) -> bool:
        now = self._now()
        with self._lock:
            conn = self._connect()
            cur = conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (title, now, session_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def update_summary(self, session_id: str, summary: str) -> bool:
        now = self._now()
        with self._lock:
            conn = self._connect()
            cur = conn.execute(
                "UPDATE chat_sessions SET summary = ?, updated_at = ? WHERE session_id = ?",
                (summary, now, session_id),
            )
            conn.commit()
            return cur.rowcount > 0

    # ── Messages CRUD ────────────────────────────────────────────

    def replace_session_messages(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        if not self.session_exists(session_id):
            raise ValueError(f"La sesion '{session_id}' no existe. Creeala con upsert_session() primero.")
        with self._lock:
            conn = self._connect()
            with conn:
                conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
                now = self._now()
                for idx, msg in enumerate(messages):
                    try:
                        tc_json = json.dumps(msg["tool_calls"], ensure_ascii=False) if msg.get("tool_calls") else None
                    except (TypeError, ValueError) as e:
                        raise ValueError(f"tool_calls invalido en mensaje #{idx}: {e}") from e
                    conn.execute(
                        """INSERT INTO chat_messages (session_id, message_index, role, content, thinking, tool_calls_json, tool_call_id, created_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            session_id,
                            idx,
                            msg.get("role", ""),
                            msg.get("content"),
                            msg.get("thinking", ""),
                            tc_json,
                            msg.get("tool_call_id"),
                            now,
                        ),
                    )

    def load_session_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY message_index ASC",
                (session_id,),
            ).fetchall()
            result = []
            for row in rows:
                msg: dict[str, Any] = {
                    "role": row["role"],
                    "content": row["content"],
                }
                if row["thinking"]:
                    msg["thinking"] = row["thinking"]
                if row["tool_calls_json"]:
                    try:
                        msg["tool_calls"] = json.loads(row["tool_calls_json"])
                    except json.JSONDecodeError:
                        pass
                if row["tool_call_id"]:
                    msg["tool_call_id"] = row["tool_call_id"]
                result.append(msg)
            return result

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
