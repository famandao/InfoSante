from __future__ import annotations

import os
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

from auth import (
    CSRF_COOKIE,
    SESSION_MAX_SECONDS,
    SESSION_COOKIE,
    AuthenticatedSession,
    audit_action,
    clear_login_failures,
    connect_database,
    get_current_session,
    hash_session_token,
    issue_session,
    reserve_login_attempt,
    revoke_session,
    touch_session,
    validate_request_origin,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["Authentification"])


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=1024)


def _secure_cookie(request: Request) -> bool:
    environment = os.getenv("ENVIRONMENT", "development").lower()
    return environment in {"production", "prod"} or request.url.scheme == "https"


def _set_session_cookie(response: Response, request: Request, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        max_age=SESSION_MAX_SECONDS,
        httponly=True,
        secure=_secure_cookie(request),
        samesite="strict",
        path="/",
    )


def _user_payload(session: AuthenticatedSession) -> dict[str, object]:
    return {
        "id": session.user_id,
        "email": session.email,
        "name": session.name,
        "role": session.role,
    }


@router.get("/csrf")
def issue_pre_auth_csrf(request: Request, response: Response) -> dict[str, str]:
    token = secrets.token_urlsafe(32)
    response.set_cookie(
        key=CSRF_COOKIE,
        value=token,
        max_age=300,
        httponly=True,
        secure=_secure_cookie(request),
        samesite="strict",
        path="/",
    )
    response.headers["Cache-Control"] = "no-store"
    return {"csrf_token": token}


@router.post("/login")
def login(data: LoginRequest, request: Request, response: Response) -> dict[str, object]:
    validate_request_origin(request)
    csrf_cookie = request.cookies.get(CSRF_COOKIE, "")
    csrf_header = request.headers.get("x-csrf-token", "")
    if not csrf_cookie or not secrets.compare_digest(csrf_cookie, csrf_header):
        raise HTTPException(status_code=403, detail="CSRF validation failed.")

    email = data.email.strip().lower()
    source = request.client.host if request.client else "unknown"
    if not reserve_login_attempt(email, source):
        raise HTTPException(
            status_code=429,
            detail="Too many failed sign-in attempts. Try again later.",
            headers={"Retry-After": "900"},
        )

    with connect_database() as connection:
        user = connection.execute(
            "SELECT id, email, name, password_hash, role, active FROM users WHERE email = ?",
            (email,),
        ).fetchone()

    valid_password = bool(
        user
        and user["active"]
        and verify_password(user["password_hash"], data.password)
    )
    if not valid_password:
        audit_action("auth.login_failed", "login", source=source)
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    clear_login_failures(email, source)
    previous_token = request.cookies.get(SESSION_COOKIE)
    session_token, csrf_token = issue_session(user["id"], previous_token)
    session = AuthenticatedSession(
        user_id=user["id"],
        email=user["email"],
        name=user["name"],
        role=user["role"],
        token_hash=hash_session_token(session_token),
        csrf_token=csrf_token,
    )
    audit_action("auth.login_success", "login", actor_id=user["id"], source=source)
    _set_session_cookie(response, request, session_token)
    response.delete_cookie(
        CSRF_COOKIE,
        httponly=True,
        secure=_secure_cookie(request),
        samesite="strict",
        path="/",
    )
    response.headers["Cache-Control"] = "no-store"
    return {"success": True, "user": _user_payload(session), "csrf_token": csrf_token}


@router.get("/session")
def current_user(
    response: Response,
    session: AuthenticatedSession = Depends(get_current_session),
) -> dict[str, object]:
    touch_session(session.token_hash)
    response.headers["Cache-Control"] = "no-store"
    return {
        "authenticated": True,
        "user": _user_payload(session),
        "csrf_token": session.csrf_token,
    }


@router.post("/logout")
def logout(
    request: Request,
    response: Response,
    session: AuthenticatedSession = Depends(get_current_session),
    csrf_token: str = Header(alias="X-CSRF-Token"),
) -> dict[str, bool]:
    validate_request_origin(request)
    if not secrets.compare_digest(csrf_token, session.csrf_token):
        raise HTTPException(status_code=403, detail="CSRF validation failed.")
    raw_token = request.cookies.get(SESSION_COOKIE)
    if raw_token:
        revoke_session(raw_token)
    audit_action(
        "auth.logout",
        "logout",
        actor_id=session.user_id,
        source=request.client.host if request.client else "unknown",
    )
    response.delete_cookie(
        SESSION_COOKIE,
        httponly=True,
        secure=_secure_cookie(request),
        samesite="strict",
        path="/",
    )
    response.headers["Cache-Control"] = "no-store"
    return {"success": True}
