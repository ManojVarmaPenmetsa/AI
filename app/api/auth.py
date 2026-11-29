"""Google OIDC login and server-side application sessions."""

import logging
from urllib.parse import urlsplit

from authlib.integrations.base_client.errors import OAuthError
from authlib.integrations.starlette_client import OAuth
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse

from app.core.config import get_settings
from app.services.authentication import SESSION_COOKIE_NAME


logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter()

oauth = OAuth()
oauth.register(
    name="google",
    client_id=settings.google_client_id or None,
    client_secret=settings.google_client_secret or None,
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={
        "scope": "openid email profile",
        "code_challenge_method": "S256",
    },
)


def require_authenticated_user(request: Request) -> dict:
    """Return the user for the current server-side session, or reject the request."""
    session_id = request.cookies.get(SESSION_COOKIE_NAME)
    user = request.app.state.authentication_store.get_user_for_session(session_id)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    return user


def require_admin_user(
    current_user: dict = Depends(require_authenticated_user),
) -> dict:
    """Require the authenticated application user to have the stored admin role."""
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required")
    return current_user


def _require_oauth_configuration() -> None:
    if not (
        settings.google_client_id
        and settings.google_client_secret
        and settings.google_redirect_uri
        and len(settings.session_secret) >= 32
    ):
        raise HTTPException(
            status_code=503,
            detail="Google authentication is not configured. Check the OAuth settings and SESSION_SECRET.",
        )

    redirect = urlsplit(settings.google_redirect_uri)
    local_hosts = {"localhost", "127.0.0.1", "::1"}
    if not redirect.hostname or not redirect.path or redirect.fragment:
        raise HTTPException(status_code=503, detail="Google redirect URI is invalid")
    if redirect.scheme != "https" and not (
        redirect.scheme == "http" and redirect.hostname in local_hosts
    ):
        raise HTTPException(
            status_code=503,
            detail="Google redirect URI must use HTTPS, except for localhost development.",
        )


def _cookie_is_secure(request: Request) -> bool:
    return (
        request.url.scheme == "https"
        or settings.app_env.strip().lower() not in {"development", "local"}
    )


@router.get("/auth/google/login", name="google_login")
async def google_login(request: Request):
    _require_oauth_configuration()
    try:
        return await oauth.google.authorize_redirect(
            request,
            settings.google_redirect_uri,
        )
    except Exception as exc:
        logger.warning("Could not start Google login (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Google login is temporarily unavailable") from exc


@router.get("/auth/google/callback", name="google_callback")
async def google_callback(request: Request):
    _require_oauth_configuration()
    try:
        token = await oauth.google.authorize_access_token(request)
        claims = token.get("userinfo")
        if not claims:
            raise ValueError("OIDC user claims were missing")
        if claims.get("email_verified") is not True:
            raise ValueError("Google email is not verified")
        google_sub = str(claims.get("sub") or "").strip()
        email = str(claims.get("email") or "").strip()
        if not google_sub or not email:
            raise ValueError("Required Google identity claims were missing")
        user = request.app.state.authentication_store.create_or_update_user(
            dict(claims), admin_email=settings.admin_email
        )
        session_id, max_age = request.app.state.authentication_store.create_session(user["id"])
    except (OAuthError, ValueError) as exc:
        logger.info("Google login was rejected (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=400,
            detail="Google sign-in could not be verified. Please try again.",
        ) from exc
    except Exception as exc:
        logger.warning("Google login failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Google sign-in is temporarily unavailable. Please try again.",
        ) from exc

    response = RedirectResponse(url="/", status_code=303)
    response.set_cookie(
        SESSION_COOKIE_NAME,
        session_id,
        max_age=max_age,
        httponly=True,
        secure=_cookie_is_secure(request),
        samesite="lax",
        path="/",
    )
    return response


@router.post("/auth/logout", name="logout")
async def logout(request: Request):
    session_id = request.cookies.get(SESSION_COOKIE_NAME)
    request.app.state.authentication_store.delete_session(session_id)
    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie(
        SESSION_COOKIE_NAME,
        httponly=True,
        secure=_cookie_is_secure(request),
        samesite="lax",
        path="/",
    )
    return response


@router.get("/api/auth/me", name="current_user")
async def current_user(request: Request):
    user = request.app.state.authentication_store.get_user_for_session(
        request.cookies.get(SESSION_COOKIE_NAME)
    )
    if user is None:
        return {"authenticated": False}
    return {
        "authenticated": True,
        "user": {
            "id": user["id"],
            "email": user["email"],
            "name": user["name"],
            "picture": user["picture"],
            "role": user["role"],
        },
    }
