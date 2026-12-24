from __future__ import annotations

import hashlib
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator

from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, status

ROLE_SUPER_ADMIN = "SUPER_ADMIN"
ROLE_ADMIN = "ADMIN"
ROLE_ONTOLOGY_MANAGER = "ONTOLOGY_MANAGER"
ROLE_READER = "READER"
ALL_ROLES = frozenset(
    {ROLE_SUPER_ADMIN, ROLE_ADMIN, ROLE_ONTOLOGY_MANAGER, ROLE_READER}
)

SESSION_COOKIE = "infosante_session"
CSRF_COOKIE = "infosante_csrf"
SESSION_IDLE_SECONDS = 30 * 60
SESSION_MAX_SECONDS = 8 * 60 * 60
LOGIN_ATTEMPT_LIMIT = 5
LOGIN_ATTEMPT_WINDOW_SECONDS = 15 * 60
PASSWORD_HASHER = PasswordHasher(
    type=Type.ID,
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
)


@dataclass(frozen=True)
class AuthenticatedSession:
    user_id: int
    email: str
    name: str
    role: str
    token_hash: str
    csrf_token: str


def allowed_origins() -> tuple[str, ...]:
    configured = os.getenv("INFOSANTE_ALLOWED_ORIGINS")
    if configured is None:
        return ("http://localhost:3000", "http://127.0.0.1:3000")
    return tuple(origin.strip() for origin in configured.split(",") if origin.strip())


def database_path() -> Path:
    configured = os.getenv("INFOSANTE_AUTH_DB")
    if configured:
        return Path(configured).expanduser()

    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "InfoSante" / "admin_auth.sqlite3"
    return Path.home() / ".local" / "share" / "InfoSante" / "admin_auth.sqlite3"


@contextmanager
def connect_database() -> Iterator[sqlite3.Connection]:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        with connection:
            yield connection
    finally:
        connection.close()


def init_auth_db() -> None:
    with connect_database() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN (
                    'SUPER_ADMIN', 'ADMIN', 'ONTOLOGY_MANAGER', 'READER'
                )),
                active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
                created_at TEXT NOT NULL,
                last_login_at TEXT
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                csrf_token TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_activity_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS sessions_user_id_idx ON sessions(user_id);
            CREATE TABLE IF NOT EXISTS login_attempts (
                email TEXT NOT NULL,
                source TEXT NOT NULL,
                failures INTEGER NOT NULL,
                window_started_at REAL NOT NULL,
                PRIMARY KEY (email, source)
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                action TEXT NOT NULL,
                target TEXT NOT NULL,
                source TEXT,
                created_at TEXT NOT NULL
            );
            """
        )


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    return PASSWORD_HASHER.hash(password)


def normalize_email(email: str) -> str:
    normalized = email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", normalized):
        raise ValueError("A valid email address is required.")
    return normalized


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return PASSWORD_HASHER.verify(password_hash, password)
    except VerifyMismatchError:
        return False
    except InvalidHashError as exc:
        raise RuntimeError("Stored password hash is invalid.") from exc


def create_user(
    *,
    email: str,
    name: str,
    password: str,
    role: str,
    active: bool = True,
) -> int:
    normalized_email = normalize_email(email)
    normalized_name = name.strip()
    if len(normalized_email) > 254:
        raise ValueError("A valid email address is required.")
    if not normalized_name:
        raise ValueError("A user name is required.")
    if len(password) < 12 or len(password) > 128:
        raise ValueError("Password must contain between 12 and 128 characters.")
    if role not in ALL_ROLES:
        raise ValueError("Unknown role.")

    with connect_database() as connection:
        cursor = connection.execute(
            """
            INSERT INTO users (email, name, password_hash, role, active, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                normalized_email,
                normalized_name,
                hash_password(password),
                role,
                int(active),
                utc_now().isoformat(),
            ),
        )
        return int(cursor.lastrowid)


def create_first_super_admin(*, email: str, name: str, password: str) -> int:
    normalized_email = normalize_email(email)
    normalized_name = name.strip()
    if len(normalized_email) > 254:
        raise ValueError("A valid email address is required.")
    if not normalized_name:
        raise ValueError("A user name is required.")
    if len(password) < 12 or len(password) > 128:
        raise ValueError("Password must contain between 12 and 128 characters.")

    password_hash = hash_password(password)
    with connect_database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if existing:
            raise ValueError("An account already exists; bootstrap is disabled.")
        cursor = connection.execute(
            """
            INSERT INTO users (email, name, password_hash, role, active, created_at)
            VALUES (?, ?, ?, ?, 1, ?)
            """,
            (
                normalized_email,
                normalized_name,
                password_hash,
                ROLE_SUPER_ADMIN,
                utc_now().isoformat(),
            ),
        )
        return int(cursor.lastrowid)


def audit_action(
    action: str,
    target: str,
    *,
    actor_id: int | None = None,
    source: str | None = None,
) -> None:
    with connect_database() as connection:
        connection.execute(
            """
            INSERT INTO audit_log (actor_id, action, target, source, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (actor_id, action, target, source, utc_now().isoformat()),
        )


def reserve_login_attempt(email: str, source: str) -> bool:
    now = time.time()
    with connect_database() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            """
            SELECT failures, window_started_at
            FROM login_attempts WHERE email = ? AND source = ?
            """,
            (email, source),
        ).fetchone()
        if (
            row is not None
            and now - row["window_started_at"] <= LOGIN_ATTEMPT_WINDOW_SECONDS
            and row["failures"] >= LOGIN_ATTEMPT_LIMIT
        ):
            return False
        if row is None:
            connection.execute(
                """
                INSERT INTO login_attempts (email, source, failures, window_started_at)
                VALUES (?, ?, 1, ?)
                """,
                (email, source, now),
            )
        elif now - row["window_started_at"] > LOGIN_ATTEMPT_WINDOW_SECONDS:
            connection.execute(
                """
                UPDATE login_attempts SET failures = 1, window_started_at = ?
                WHERE email = ? AND source = ?
                """,
                (now, email, source),
            )
        else:
            connection.execute(
                """
                UPDATE login_attempts SET failures = failures + 1
                WHERE email = ? AND source = ?
                """,
                (email, source),
            )
        return True


def clear_login_failures(email: str, source: str) -> None:
    with connect_database() as connection:
        connection.execute(
            "DELETE FROM login_attempts WHERE email = ? AND source = ?",
            (email, source),
        )


def issue_session(
    user_id: int, previous_token: str | None = None
) -> tuple[str, str]:
    now = utc_now()
    token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(32)
    with connect_database() as connection:
        if previous_token:
            connection.execute(
                "DELETE FROM sessions WHERE token_hash = ?",
                (hash_session_token(previous_token),),
            )
        connection.execute(
            """
            INSERT INTO sessions (
                token_hash, user_id, csrf_token, created_at,
                last_activity_at, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                hash_session_token(token),
                user_id,
                csrf_token,
                now.isoformat(),
                now.isoformat(),
                (now + timedelta(seconds=SESSION_MAX_SECONDS)).isoformat(),
            ),
        )
        connection.execute(
            "UPDATE users SET last_login_at = ? WHERE id = ?",
            (now.isoformat(), user_id),
        )
    return token, csrf_token


def revoke_session(token: str) -> None:
    with connect_database() as connection:
        connection.execute(
            "DELETE FROM sessions WHERE token_hash = ?",
            (hash_session_token(token),),
        )


def touch_session(token_hash: str) -> None:
    with connect_database() as connection:
        cursor = connection.execute(
            "UPDATE sessions SET last_activity_at = ? WHERE token_hash = ?",
            (utc_now().isoformat(), token_hash),
        )
        if cursor.rowcount != 1:
            raise HTTPException(status_code=401, detail="Session expired.")


def _client_source(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def validate_request_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin and origin not in allowed_origins():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Origin not allowed.",
        )


def get_current_session(request: Request) -> AuthenticatedSession:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required.")

    now = utc_now()
    token_hash = hash_session_token(token)
    expired = False
    with connect_database() as connection:
        row = connection.execute(
            """
            SELECT s.token_hash, s.user_id, s.csrf_token, s.created_at,
                   s.last_activity_at, s.expires_at, u.email, u.name, u.role,
                   u.active
            FROM sessions AS s
            JOIN users AS u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=401, detail="Session expired.")

        created_at = datetime.fromisoformat(row["created_at"])
        last_activity_at = datetime.fromisoformat(row["last_activity_at"])
        expires_at = datetime.fromisoformat(row["expires_at"])
        if (
            not row["active"]
            or now >= expires_at
            or now - last_activity_at >= timedelta(seconds=SESSION_IDLE_SECONDS)
        ):
            connection.execute(
                "DELETE FROM sessions WHERE token_hash = ?", (token_hash,)
            )
            expired = True
        elif now - created_at >= timedelta(seconds=SESSION_MAX_SECONDS):
            connection.execute(
                "DELETE FROM sessions WHERE token_hash = ?", (token_hash,)
            )
            expired = True
    if expired:
        raise HTTPException(status_code=401, detail="Session expired.")
    return AuthenticatedSession(
        user_id=row["user_id"],
        email=row["email"],
        name=row["name"],
        role=row["role"],
        token_hash=token_hash,
        csrf_token=row["csrf_token"],
    )


def require_roles(*roles: str) -> Callable:
    allowed = frozenset(roles)

    def dependency(
        request: Request,
        session: AuthenticatedSession = Depends(get_current_session),
    ) -> AuthenticatedSession:
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            validate_request_origin(request)
            csrf_header = request.headers.get("x-csrf-token", "")
            if not secrets.compare_digest(csrf_header, session.csrf_token):
                raise HTTPException(status_code=403, detail="CSRF validation failed.")

        if session.role not in allowed:
            audit_action(
                "authorization.denied",
                f"{request.method} {request.url.path}",
                actor_id=session.user_id,
                source=_client_source(request),
            )
            raise HTTPException(status_code=403, detail="Insufficient permissions.")

        touch_session(session.token_hash)
        audit_action(
            f"{request.method} {request.url.path}",
            request.url.path,
            actor_id=session.user_id,
            source=_client_source(request),
        )
        return session

    return dependency
