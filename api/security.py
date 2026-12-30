"""Authentication, CORS, log redaction, security headers, and streaming body limits.

Pure ASGI middlewares are used instead of BaseHTTPMiddleware so incoming request
streams are bounded incrementally without buffering whole payloads into memory.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_PROD_ENV_VALUES = frozenset({"production", "prod"})
DEFAULT_DEV_CORS_ORIGINS: Tuple[str, ...] = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)

# All sensitive inference, extraction, diagnostics, and runtime endpoints.
AUTH_PROTECTED_PATHS = frozenset({
    "/rank",
    "/rank/single",
    "/rank/pdf",
    "/extract",
    "/diagnostics/phase2",
    "/diagnostics/phase4",
    "/runtime/stats",
})

# Dynamic/sensitive paths that must always carry Cache-Control: no-store.
NO_STORE_PATHS = AUTH_PROTECTED_PATHS | frozenset({
    "/health",
    "/capabilities",
})

_BEARER_RE = re.compile(r"(?i)\bbearer\s+[^\s,;\"']+")
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{8,}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$")


def normalize_path(path: str) -> str:
    """Normalize trailing slashes for security policy lookups."""
    cleaned = (path or "/").rstrip("/")
    return cleaned or "/"


def is_production() -> bool:
    """Return True when TRIADRANK_ENV explicitly selects production mode."""
    return os.environ.get("TRIADRANK_ENV", "").strip().lower() in _PROD_ENV_VALUES


def get_api_key() -> str:
    """Return the configured TRIADRANK_API_KEY (empty string if unset)."""
    return os.environ.get("TRIADRANK_API_KEY", "").strip()


def is_strict_auth_mode() -> bool:
    """Return True only when strict fail-closed auth is explicitly enabled via TRIADRANK_REQUIRE_AUTH."""
    return os.environ.get("TRIADRANK_REQUIRE_AUTH", "").strip().lower() in {"1", "true", "yes"}


def is_auth_required() -> bool:
    """Auth is required only when an API key is configured OR strict auth mode is explicitly enabled.

    Public portfolio deployments (TRIADRANK_ENV=production with no TRIADRANK_API_KEY)
    allow unauthenticated inference while retaining rate limits, upload caps,
    concurrency admission, CORS restrictions, and security headers.
    """
    return bool(get_api_key()) or is_strict_auth_mode()


def verify_bearer_token(authorization_header: Optional[str], expected_key: str) -> bool:
    """Constant-time check for an exact 'Bearer <token>' Authorization header."""
    if not authorization_header or not expected_key:
        return False
    parts = authorization_header.strip().split(" ")
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    provided = parts[1]
    if not provided:
        return False
    return secrets.compare_digest(
        provided.encode("utf-8"),
        expected_key.encode("utf-8"),
    )


def resolve_cors_origins(config_origins: Optional[Sequence[str]] = None) -> List[str]:
    """Resolve explicit CORS allow_origins with safe production defaults.

    Priority:
      1. TRIADRANK_CORS_ORIGINS env var (comma-separated explicit origins)
      2. In production when env var is unset: [] (same-origin only)
      3. config.yaml api.cors_origins (excluding wildcard '*' in production)
      4. DEFAULT_DEV_CORS_ORIGINS
    """
    env_raw = os.environ.get("TRIADRANK_CORS_ORIGINS")
    prod = is_production()
    if env_raw is not None:
        origins = [item.strip() for item in env_raw.split(",") if item.strip()]
        if prod:
            origins = [o for o in origins if o != "*"]
        return origins

    if prod:
        return []

    if config_origins is not None:
        origins = [str(item).strip() for item in config_origins if str(item).strip()]
        return origins

    return list(DEFAULT_DEV_CORS_ORIGINS)


def redact_sensitive_text(text: str) -> str:
    """Redact bearer tokens, HuggingFace tokens, active API keys, and emails."""
    if not text:
        return text
    redacted = _BEARER_RE.sub("Bearer [REDACTED]", text)
    redacted = _HF_TOKEN_RE.sub("hf_[REDACTED]", redacted)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    key = get_api_key()
    if len(key) >= 4 and key in redacted:
        redacted = redacted.replace(key, "[REDACTED]")
    return redacted


class SecretRedactionFilter(logging.Filter):
    """Best-effort logging filter to prevent accidental credential/PII output."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            scrubbed = redact_sensitive_text(rendered)
            if scrubbed != rendered:
                record.msg = scrubbed
                record.args = ()
            # Avoid leaking raw credentials in formatted tracebacks if attached.
            if record.exc_info and record.exc_info[1] is not None:
                exc_msg = str(record.exc_info[1])
                if redact_sensitive_text(exc_msg) != exc_msg:
                    record.exc_info = None
                    record.exc_text = None
        except Exception:
            pass
        return True


class PayloadTooLargeError(Exception):
    """Raised incrementally inside ASGI receive when incoming body bytes exceed limit."""

    def __init__(self, limit_bytes: int) -> None:
        super().__init__(f"Request body exceeds maximum allowed size of {limit_bytes} bytes.")
        self.limit_bytes = limit_bytes


def _parse_content_length(headers: Headers) -> Tuple[Optional[int], bool]:
    """Parse Content-Length defensively.

    Returns (length, valid). Conflicting or malformed values return (None, False).
    """
    raw_values = headers.getlist("content-length")
    if not raw_values:
        return None, True
    parsed_values: set[int] = set()
    for raw in raw_values:
        stripped = raw.strip()
        if not _ASCII_DIGITS_RE.match(stripped):
            return None, False
        parsed_values.add(int(stripped))
    if len(parsed_values) != 1:
        return None, False
    return next(iter(parsed_values)), True


class SecurityHeadersMiddleware:
    """Attach baseline security headers and no-store cache directives."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = normalize_path(scope.get("path", "/"))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("x-content-type-options", "nosniff")
                headers.setdefault("referrer-policy", "no-referrer")
                headers.setdefault("x-frame-options", "DENY")
                status_code = int(message.get("status", 200))
                if path in NO_STORE_PATHS or status_code >= 400:
                    headers["cache-control"] = "no-store"
                    headers["pragma"] = "no-cache"
            await send(message)

        await self.app(scope, receive, send_with_headers)


class AuthMiddleware:
    """Optional Bearer auth middleware; fails closed in production without a key."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") == "OPTIONS":
            await self.app(scope, receive, send)
            return

        path = normalize_path(scope.get("path", "/"))
        if path not in AUTH_PROTECTED_PATHS:
            await self.app(scope, receive, send)
            return

        expected_key = get_api_key()
        if not expected_key:
            if is_strict_auth_mode():
                response = JSONResponse(
                    status_code=503,
                    content={"detail": "Server authentication is not configured."},
                    headers={"X-Error-Code": "auth_not_configured"},
                )
                await response(scope, receive, send)
                return
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        auth_values = headers.getlist("authorization")
        auth_header = auth_values[0] if len(auth_values) == 1 else None
        if not verify_bearer_token(auth_header, expected_key):
            response = JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized."},
                headers={
                    "WWW-Authenticate": "Bearer",
                    "X-Error-Code": "unauthorized",
                },
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


class BodySizeLimitMiddleware:
    """Bound raw incoming HTTP request bytes before JSON parsing or multipart spooling.

    Handles both Content-Length and chunked transfer encoding incrementally without
    buffering the full request body in middleware memory.
    """

    def __init__(
        self,
        app: ASGIApp,
        limit_resolver: Callable[[str], Optional[int]],
    ) -> None:
        self.app = app
        self._limit_resolver = limit_resolver

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        path = normalize_path(scope.get("path", "/"))
        limit = self._limit_resolver(path)
        if limit is None:
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        content_length, length_valid = _parse_content_length(headers)
        if not length_valid:
            response = JSONResponse(
                status_code=400,
                content={"detail": "Invalid Content-Length header."},
                headers={"X-Error-Code": "invalid_content_length"},
            )
            await response(scope, receive, send)
            return

        if content_length is not None and content_length > limit:
            response = JSONResponse(
                status_code=413,
                content={
                    "detail": f"Request body exceeds maximum allowed size of {limit:,} bytes.",
                },
                headers={"X-Error-Code": "payload_too_large"},
            )
            await response(scope, receive, send)
            return

        bytes_seen = 0
        exceeded = False
        response_started = False

        async def limited_receive() -> Message:
            nonlocal bytes_seen, exceeded
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"") or b""
                bytes_seen += len(chunk)
                if bytes_seen > limit:
                    exceeded = True
                    raise PayloadTooLargeError(limit)
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            # If the stream limit tripped, suppress any downstream 400/500 response
            # produced while unwinding the parser so the caller always receives 413.
            if exceeded:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except PayloadTooLargeError:
            exceeded = True

        if exceeded and not response_started:
            response = JSONResponse(
                status_code=413,
                content={
                    "detail": f"Request body exceeds maximum allowed size of {limit:,} bytes.",
                },
                headers={"X-Error-Code": "payload_too_large"},
            )
            await response(scope, receive, send)


class ObservabilityMiddleware:
    """Pure ASGI observability wrapper recording low-cardinality metrics and spans."""

    def __init__(
        self,
        app: ASGIApp,
        observability_resolver: Callable[[], Any],
        overload_error_codes: frozenset[str],
    ) -> None:
        self.app = app
        self._observability_resolver = observability_resolver
        self._overload_error_codes = overload_error_codes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        import time

        obs = self._observability_resolver()
        method = scope.get("method", "OTHER")
        path = scope.get("path", "/")
        started = time.perf_counter()
        status_code = 500
        error_code: Optional[str] = None
        retryable = False

        async def capture_send(message: Message) -> None:
            nonlocal status_code, error_code, retryable
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 500))
                headers = Headers(raw=message.get("headers", []))
                raw_code = headers.get("x-error-code")
                if raw_code:
                    error_code = raw_code
                retryable = bool(headers.get("retry-after")) and raw_code in self._overload_error_codes
            await send(message)

        with obs.request_span(method, path):
            try:
                await self.app(scope, receive, capture_send)
            except Exception:
                status_code = 500
                raise
            finally:
                duration_ms = (time.perf_counter() - started) * 1000.0
                obs.record_request(
                    method,
                    path,
                    status_code,
                    duration_ms,
                    error_code=error_code,
                    retryable=retryable,
                )
