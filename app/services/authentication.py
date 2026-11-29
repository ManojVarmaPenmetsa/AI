"""SQLite-backed application users and opaque server-side sessions."""

from contextlib import contextmanager
import hashlib
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


SESSION_COOKIE_NAME = "copilot_session"
SESSION_LIFETIME_SECONDS = 60 * 60 * 24 * 14


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthenticationStore:
    """Stores Google identities and app sessions in the conversation SQLite DB."""

    def __init__(self, database_path: str):
        self.database_path = database_path

    def _connect(self) -> sqlite3.Connection:
        path = Path(self.database_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(path), timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self, admin_email: str = "") -> None:
        normalized_admin_email = admin_email.strip().lower()
        with self._connection() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS app_users (
                    id TEXT PRIMARY KEY,
                    google_sub TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL,
                    name TEXT NOT NULL,
                    picture TEXT,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS app_sessions (
                    session_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS app_sessions_expiry_idx ON app_sessions(expires_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS app_sessions_user_idx ON app_sessions(user_id)"
            )
            # Keep the single configured bootstrap account authoritative. This
            # also demotes stale/unknown roles when the configured address changes.
            connection.execute(
                """UPDATE app_users
                   SET role = CASE
                       WHEN lower(trim(email)) = ? AND ? != '' THEN 'admin'
                       ELSE 'user'
                   END""",
                (normalized_admin_email, normalized_admin_email),
            )

    def create_or_update_user(
        self, claims: dict[str, Any], *, admin_email: str = ""
    ) -> dict[str, Any]:
        google_sub = str(claims.get("sub") or "").strip()
        email = str(claims.get("email") or "").strip().lower()
        normalized_admin_email = admin_email.strip().lower()
        role = "admin" if normalized_admin_email and email == normalized_admin_email else "user"
        name = str(claims.get("name") or email).strip()
        picture = claims.get("picture")
        if not google_sub or not email:
            raise ValueError("Google did not return a subject and email")

        with self._connection() as connection:
            connection.execute(
                """INSERT OR IGNORE INTO app_users
                    (id, google_sub, email, name, picture, role, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (str(uuid.uuid4()), google_sub, email, name, picture, role, _iso(_now())),
            )
            connection.execute(
                """UPDATE app_users SET email = ?, name = ?, picture = ?, role = ?
                    WHERE google_sub = ?""",
                (email, name, picture, role, google_sub),
            )
            row = connection.execute(
                """SELECT id, google_sub, email, name, picture, role, created_at
                    FROM app_users WHERE google_sub = ?""",
                (google_sub,),
            ).fetchone()
            if row is None:
                raise RuntimeError("Could not create the application user")
            return dict(row)

    def create_session(self, user_id: str) -> tuple[str, int]:
        raw_session_id = secrets.token_urlsafe(32)
        now = _now()
        expires_at = now + timedelta(seconds=SESSION_LIFETIME_SECONDS)
        with self._connection() as connection:
            connection.execute("DELETE FROM app_sessions WHERE expires_at <= ?", (_iso(now),))
            connection.execute(
                """INSERT INTO app_sessions (session_hash, user_id, created_at, expires_at)
                    VALUES (?, ?, ?, ?)""",
                (_token_hash(raw_session_id), user_id, _iso(now), _iso(expires_at)),
            )
        return raw_session_id, SESSION_LIFETIME_SECONDS

    def get_user_for_session(self, raw_session_id: str | None) -> dict[str, Any] | None:
        if not raw_session_id:
            return None
        now = _iso(_now())
        with self._connection() as connection:
            row = connection.execute(
                """SELECT u.id, u.google_sub, u.email, u.name, u.picture, u.role, u.created_at
                    FROM app_sessions s JOIN app_users u ON u.id = s.user_id
                    WHERE s.session_hash = ? AND s.expires_at > ?""",
                (_token_hash(raw_session_id), now),
            ).fetchone()
            return dict(row) if row else None

    def delete_session(self, raw_session_id: str | None) -> None:
        if not raw_session_id:
            return
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM app_sessions WHERE session_hash = ?",
                (_token_hash(raw_session_id),),
            )
