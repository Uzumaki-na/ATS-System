"""Per-process bounded IP rate limiter with trusted-proxy resolution.

LIMITATION: Rate-limit buckets live strictly in process memory. When running
multiple Uvicorn workers or container replicas, each process enforces its own
independent quota. Enforce shared global quotas at an upstream reverse proxy
or API gateway for multi-worker/multi-replica deployments, and list only your
own proxy IPs/CIDRs in TRUSTED_PROXIES.
"""

from __future__ import annotations

from collections import OrderedDict, deque
import ipaddress
import logging
import math
import os
import threading
import time
from typing import Callable, Deque, Optional, Sequence, Tuple, Union

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from api.security import normalize_path

logger = logging.getLogger(__name__)

IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]
IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]


def parse_trusted_proxies(raw: Optional[str] = None) -> Tuple[IPNetwork, ...]:
    """Parse comma-separated IP addresses or CIDRs into immutable network objects.

    Invalid entries are skipped and logged (fail-closed: never trusted).
    """
    value = os.environ.get("TRUSTED_PROXIES", "") if raw is None else raw
    if not value.strip():
        return ()
    networks: list[IPNetwork] = []
    for token in value.split(","):
        candidate = token.strip()
        if not candidate:
            continue
        try:
            net = ipaddress.ip_network(candidate, strict=False)
        except ValueError:
            logger.warning("Ignoring invalid TRUSTED_PROXIES entry.")
            continue
        networks.append(net)
    return tuple(networks)


def _parse_ip(raw: str) -> Optional[IPAddress]:
    try:
        return ipaddress.ip_address(raw.strip())
    except ValueError:
        return None


def _is_trusted(ip_obj: IPAddress, trusted_proxies: Sequence[IPNetwork]) -> bool:
    return any(ip_obj in net for net in trusted_proxies)


def resolve_client_ip(
    peer_host: Optional[str],
    headers: Headers,
    trusted_proxies: Sequence[IPNetwork],
) -> str:
    """Resolve client IP without trusting spoofable forwarding headers.

    Forwarding headers (X-Forwarded-For / X-Real-IP) are ONLY consulted when the
    immediate TCP peer IP is explicitly listed in trusted_proxies. When trusted,
    X-Forwarded-For is walked right-to-left to select the rightmost untrusted hop.
    """
    if not peer_host:
        return "unknown"
    peer_ip = _parse_ip(peer_host)
    if peer_ip is None:
        return peer_host[:64]

    if not trusted_proxies or not _is_trusted(peer_ip, trusted_proxies):
        return str(peer_ip)

    xff_values = headers.getlist("x-forwarded-for")
    if xff_values:
        hops = [part.strip() for header in xff_values for part in header.split(",") if part.strip()]
        parsed_hops: list[IPAddress] = []
        # Walk right-to-left (closest hop first) and stop at any malformed entry.
        for hop in reversed(hops):
            hop_ip = _parse_ip(hop)
            if hop_ip is None:
                break
            parsed_hops.append(hop_ip)
            if not _is_trusted(hop_ip, trusted_proxies):
                return str(hop_ip)
        if parsed_hops:
            return str(parsed_hops[-1])

    real_ip_raw = headers.get("x-real-ip")
    if real_ip_raw:
        real_ip = _parse_ip(real_ip_raw)
        if real_ip is not None:
            return str(real_ip)

    return str(peer_ip)


class BoundedRateLimiter:
    """Thread-safe, per-process sliding-window limiter with bounded LRU key storage."""

    def __init__(self, max_keys: int = 10_000, window_seconds: float = 60.0) -> None:
        if max_keys < 1:
            raise ValueError("max_keys must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.max_keys = int(max_keys)
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, Deque[float]] = OrderedDict()

    @property
    def key_count(self) -> int:
        with self._lock:
            return len(self._buckets)

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()

    def _evict_expired_or_oldest_locked(self, window_start: float) -> None:
        # First drop buckets whose most recent timestamp is expired.
        expired_keys = [
            key
            for key, bucket in self._buckets.items()
            if not bucket or bucket[-1] < window_start
        ]
        for key in expired_keys:
            del self._buckets[key]

        # Enforce hard key cap via LRU eviction so memory stays O(max_keys).
        while len(self._buckets) >= self.max_keys:
            self._buckets.popitem(last=False)

    def allow(
        self,
        key: str,
        limit: int,
        now: Optional[float] = None,
    ) -> Tuple[bool, int]:
        """Record a hit if under limit. Returns (allowed, retry_after_seconds)."""
        if limit <= 0:
            return True, 0
        ts = time.monotonic() if now is None else float(now)
        window_start = ts - self.window_seconds

        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is not None:
                while bucket and bucket[0] < window_start:
                    bucket.popleft()
                self._buckets.move_to_end(key)
            else:
                if len(self._buckets) >= self.max_keys:
                    self._evict_expired_or_oldest_locked(window_start)
                bucket = deque()
                self._buckets[key] = bucket

            if len(bucket) >= limit:
                retry_after = max(1, int(math.ceil((bucket[0] + self.window_seconds) - ts)))
                return False, retry_after

            bucket.append(ts)
            return True, 0


class RateLimitMiddleware:
    """Pure ASGI rate-limiting middleware honoring explicit trusted proxies only."""

    def __init__(
        self,
        app: ASGIApp,
        limiter: BoundedRateLimiter,
        limited_paths: frozenset[str],
        limit_resolver: Callable[[], int],
        trusted_proxies_resolver: Callable[[], Tuple[IPNetwork, ...]],
    ) -> None:
        self.app = app
        self._limiter = limiter
        self._limited_paths = limited_paths
        self._limit_resolver = limit_resolver
        self._trusted_proxies_resolver = trusted_proxies_resolver

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") == "OPTIONS":
            await self.app(scope, receive, send)
            return

        limit = self._limit_resolver()
        path = normalize_path(scope.get("path", "/"))
        if limit <= 0 or path not in self._limited_paths:
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        peer_host = client[0] if client else None
        headers = Headers(scope=scope)
        client_ip = resolve_client_ip(peer_host, headers, self._trusted_proxies_resolver())

        allowed, retry_after = self._limiter.allow(client_ip, limit)
        if not allowed:
            response = JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded ({limit}/min)."},
                headers={
                    "Retry-After": str(retry_after),
                    "X-Error-Code": "rate_limit_exceeded",
                },
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
