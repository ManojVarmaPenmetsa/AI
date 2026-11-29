"""Conversation ownership records, separate from LangGraph checkpoints and audit data."""

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path


def open_conversation_store(path: str) -> sqlite3.Connection:
    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path), check_same_thread=False)
    connection.execute("PRAGMA busy_timeout = 5000")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS conversations (
            thread_id TEXT PRIMARY KEY,
            owner_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            user_id TEXT REFERENCES app_users(id)
        )"""
    )
    columns = {row[1] for row in connection.execute("PRAGMA table_info(conversations)")}
    if "user_id" not in columns:
        # Existing anonymous conversations stay unowned. Never infer ownership
        # from their old browser-cookie hash during migration.
        connection.execute(
            "ALTER TABLE conversations ADD COLUMN user_id TEXT REFERENCES app_users(id)"
        )
    connection.execute("CREATE INDEX IF NOT EXISTS conversations_user_idx ON conversations(user_id)")
    # Retain the old index and owner_hash column for existing database compatibility;
    # neither participates in authorization after user ownership is enabled.
    connection.execute("CREATE INDEX IF NOT EXISTS conversations_owner_idx ON conversations(owner_hash)")
    connection.commit()
    return connection


def create_conversation(connection: sqlite3.Connection, user_id: str) -> str:
    thread_id = str(uuid.uuid4())
    connection.execute(
        "INSERT INTO conversations(thread_id, owner_hash, created_at, user_id) VALUES (?, ?, ?, ?)",
        (thread_id, "", datetime.now(timezone.utc).isoformat(), user_id),
    )
    connection.commit()
    return thread_id


def conversation_user_id(connection: sqlite3.Connection, thread_id: str) -> str | None:
    row = connection.execute(
        "SELECT user_id FROM conversations WHERE thread_id = ?",
        (thread_id,),
    ).fetchone()
    return row[0] if row else None


def read_messages(graph, thread_id: str) -> list[dict[str, str]]:
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    result: list[dict[str, str]] = []
    for message in snapshot.values.get("messages", []):
        content = message.content
        if not isinstance(content, str) or not content.strip():
            continue
        message_type = getattr(message, "type", "")
        if message_type in ("human", "ai"):
            result.append({"role": "user" if message_type == "human" else "assistant", "content": content})
    return result
