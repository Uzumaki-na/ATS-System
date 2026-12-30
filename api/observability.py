"""Privacy-safe, low-cardinality observability & optional OpenTelemetry hooks.

Design guarantees:
- Base installs work with zero extra dependencies (opentelemetry-sdk is optional).
- External exports are OFF by default (OTEL_ENABLED=0, OTEL_EXPORTER_MODE=none).
- Only strictly allowlisted, low-cardinality labels are ever recorded:
  route, method, status_class, stage, outcome, app.version.
- Never records resume/JD text, filesystem paths, request bodies, candidate IDs,
  filenames, client IPs, headers, or secrets.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import math
import os
import threading
import time
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

from api.concurrency import OVERLOAD_ERROR_CODES
from api.version import get_app_version

SERVICE_NAME = "triadrank-ats-api"
DEFAULT_VERSION = get_app_version()
_MAX_SAMPLES_PER_BUCKET = 512

ALLOWED_ROUTES = frozenset({
    "/",
    "/health",
    "/capabilities",
    "/categories",
    "/categories/{category_id}/name",
    "/rank",
    "/rank/single",
    "/rank/pdf",
    "/extract",
    "/diagnostics/phase2",
    "/diagnostics/phase4",
    "/runtime/stats",
    "/other",
})

ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "OTHER"})
ALLOWED_STATUS_CLASSES = frozenset({"2xx", "3xx", "4xx", "5xx", "other"})
ALLOWED_OUTCOMES = frozenset({"ok", "error", "overloaded", "timeout", "cancelled"})
ALLOWED_STAGES = frozenset({
    "queue_wait",
    "pdf_parse",
    "tier3_extract",
    "tier2_category",
    "tier1_cross_encoder",
    "evidence_build",
    "inference_total",
    "other",
})

ALLOWED_ATTR_KEYS = frozenset({
    "route",
    "method",
    "status_class",
    "stage",
    "outcome",
    "service.version",
    "app.version",
})


def normalize_route(path: str) -> str:
    """Map raw URL paths to a fixed low-cardinality route allowlist."""
    if path in ALLOWED_ROUTES:
        return path
    if path.startswith("/categories/") and path.endswith("/name"):
        return "/categories/{category_id}/name"
    return "/other"


def normalize_method(method: str) -> str:
    upper = (method or "").upper()
    return upper if upper in ALLOWED_METHODS else "OTHER"


def status_class(code: int) -> str:
    if 200 <= code < 300:
        return "2xx"
    if 300 <= code < 400:
        return "3xx"
    if 400 <= code < 500:
        return "4xx"
    if 500 <= code < 600:
        return "5xx"
    return "other"


def normalize_stage(stage: str) -> str:
    return stage if stage in ALLOWED_STAGES else "other"


def normalize_outcome(outcome: str) -> str:
    return outcome if outcome in ALLOWED_OUTCOMES else "error"


def sanitize_attributes(attrs: Dict[str, Any]) -> Dict[str, str]:
    """Enforce strict allowlist & bounded string values for OTel attributes."""
    clean: Dict[str, str] = {}
    for key, val in attrs.items():
        if key not in ALLOWED_ATTR_KEYS:
            continue
        if key == "route":
            clean[key] = normalize_route(str(val))
        elif key == "method":
            clean[key] = normalize_method(str(val))
        elif key == "status_class":
            s = str(val)
            clean[key] = s if s in ALLOWED_STATUS_CLASSES else "other"
        elif key == "stage":
            clean[key] = normalize_stage(str(val))
        elif key == "outcome":
            clean[key] = normalize_outcome(str(val))
        else:
            # service.version / app.version — bounded ASCII token only
            token = "".join(ch for ch in str(val) if ch.isalnum() or ch in ".-_")[:32]
            clean[key] = token or "unknown"
    return clean


def _percentile(ordered: List[float], pct: float) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


class _RollingTiming:
    __slots__ = ("count", "sum_ms", "max_ms", "min_ms", "samples", "outcomes")

    def __init__(self, max_samples: int = _MAX_SAMPLES_PER_BUCKET) -> None:
        self.count = 0
        self.sum_ms = 0.0
        self.max_ms = 0.0
        self.min_ms: Optional[float] = None
        self.samples: Deque[float] = deque(maxlen=max_samples)
        self.outcomes: Dict[str, int] = {}

    def record(self, duration_ms: float, outcome: str) -> None:
        val = max(0.0, float(duration_ms))
        self.count += 1
        self.sum_ms += val
        if val > self.max_ms:
            self.max_ms = val
        if self.min_ms is None or val < self.min_ms:
            self.min_ms = val
        self.samples.append(val)
        safe_outcome = normalize_outcome(outcome)
        self.outcomes[safe_outcome] = self.outcomes.get(safe_outcome, 0) + 1

    def snapshot(self) -> Dict[str, Any]:
        ordered = sorted(self.samples)
        return {
            "count": self.count,
            "sample_count": len(ordered),
            "sum_ms": round(self.sum_ms, 3),
            "mean_ms": round(self.sum_ms / self.count, 3) if self.count else 0.0,
            "p50_ms": round(_percentile(ordered, 50.0), 3),
            "p95_ms": round(_percentile(ordered, 95.0), 3),
            "p99_ms": round(_percentile(ordered, 99.0), 3),
            "min_ms": round(self.min_ms, 3) if self.min_ms is not None else 0.0,
            "max_ms": round(self.max_ms, 3),
            "outcomes": dict(self.outcomes),
        }


class ObservabilityManager:
    """In-process low-cardinality metrics + optional OpenTelemetry tracing/metrics."""

    def __init__(
        self,
        service_name: str = SERVICE_NAME,
        version: str = DEFAULT_VERSION,
        otel_enabled: Optional[bool] = None,
        exporter_mode: Optional[str] = None,
    ) -> None:
        self.service_name = service_name
        self.version = version
        self._started_monotonic = time.monotonic()
        self._lock = threading.Lock()
        self._routes: Dict[Tuple[str, str], _RollingTiming] = {}
        self._stages: Dict[str, _RollingTiming] = {}
        self._status_counts: Dict[str, int] = {}

        if otel_enabled is None:
            otel_enabled = os.environ.get("OTEL_ENABLED", "0") == "1"
        if exporter_mode is None:
            exporter_mode = os.environ.get("OTEL_EXPORTER_MODE", "none").strip().lower()

        self.otel_enabled = bool(otel_enabled)
        self.exporter_mode = exporter_mode if exporter_mode in ("none", "in_memory") else "none"
        self.otel_active = False
        self.otel_sdk_available = False

        self._tracer: Any = None
        self._meter: Any = None
        self._request_counter: Any = None
        self._request_hist: Any = None
        self._stage_hist: Any = None
        self._span_exporter: Any = None
        self._metric_reader: Any = None
        self._tracer_provider: Any = None
        self._meter_provider: Any = None

        if self.otel_enabled:
            self._init_otel()

    def _init_otel(self) -> None:
        try:
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor

            self.otel_sdk_available = True
            resource = Resource.create({
                "service.name": self.service_name,
                "service.version": self.version,
            })

            tracer_provider = TracerProvider(resource=resource)
            metric_readers = []
            if self.exporter_mode == "in_memory":
                from opentelemetry.sdk.metrics.export import InMemoryMetricReader
                from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
                    InMemorySpanExporter,
                )

                self._span_exporter = InMemorySpanExporter()
                tracer_provider.add_span_processor(SimpleSpanProcessor(self._span_exporter))
                self._metric_reader = InMemoryMetricReader()
                metric_readers.append(self._metric_reader)

            meter_provider = MeterProvider(resource=resource, metric_readers=metric_readers)
            self._tracer_provider = tracer_provider
            self._meter_provider = meter_provider
            self._tracer = tracer_provider.get_tracer(self.service_name, self.version)
            self._meter = meter_provider.get_meter(self.service_name, self.version)
            self._request_counter = self._meter.create_counter(
                "triadrank.http.requests",
                unit="1",
                description="Total HTTP requests by low-cardinality route and status class.",
            )
            self._request_hist = self._meter.create_histogram(
                "triadrank.http.duration_ms",
                unit="ms",
                description="HTTP request duration in milliseconds.",
            )
            self._stage_hist = self._meter.create_histogram(
                "triadrank.pipeline.stage_duration_ms",
                unit="ms",
                description="Pipeline stage duration in milliseconds.",
            )
            self.otel_active = True
        except ImportError:
            self.otel_sdk_available = False
            self.otel_active = False

    def attach_in_memory_providers(self, tracer_provider: Any, meter_provider: Any) -> None:
        """Attach test-provided OTel providers explicitly (isolated tests only)."""
        self._tracer_provider = tracer_provider
        self._meter_provider = meter_provider
        self._tracer = tracer_provider.get_tracer(self.service_name, self.version)
        self._meter = meter_provider.get_meter(self.service_name, self.version)
        self._request_counter = self._meter.create_counter(
            "triadrank.http.requests",
            unit="1",
            description="Total HTTP requests by low-cardinality route and status class.",
        )
        self._request_hist = self._meter.create_histogram(
            "triadrank.http.duration_ms",
            unit="ms",
            description="HTTP request duration in milliseconds.",
        )
        self._stage_hist = self._meter.create_histogram(
            "triadrank.pipeline.stage_duration_ms",
            unit="ms",
            description="Pipeline stage duration in milliseconds.",
        )
        self.otel_enabled = True
        self.otel_sdk_available = True
        self.otel_active = True
        self.exporter_mode = "in_memory"

    def record_request(
        self,
        method: str,
        path: str,
        status_code: int,
        duration_ms: float,
        *,
        error_code: Optional[str] = None,
        retryable: bool = False,
    ) -> None:
        route = normalize_route(path)
        safe_method = normalize_method(method)
        sc = status_class(int(status_code))
        if status_code == 503:
            is_overload = (
                retryable
                and isinstance(error_code, str)
                and error_code in OVERLOAD_ERROR_CODES
            )
            outcome = "overloaded" if is_overload else "error"
        elif status_code == 499:
            outcome = "cancelled"
        elif status_code == 504:
            outcome = "timeout"
        elif status_code >= 500:
            outcome = "error"
        else:
            outcome = "ok"

        with self._lock:
            bucket = self._routes.setdefault((safe_method, route), _RollingTiming())
            bucket.record(duration_ms, outcome)
            self._status_counts[sc] = self._status_counts.get(sc, 0) + 1

        if self.otel_active and self._request_counter is not None:
            attrs = sanitize_attributes({
                "route": route,
                "method": safe_method,
                "status_class": sc,
                "outcome": outcome,
                "app.version": self.version,
            })
            self._request_counter.add(1, attrs)
            if self._request_hist is not None:
                self._request_hist.record(max(0.0, float(duration_ms)), attrs)

    def record_stage(self, stage: str, duration_ms: float, outcome: str = "ok") -> None:
        safe_stage = normalize_stage(stage)
        safe_outcome = normalize_outcome(outcome)
        with self._lock:
            bucket = self._stages.setdefault(safe_stage, _RollingTiming())
            bucket.record(duration_ms, safe_outcome)

        if self.otel_active and self._stage_hist is not None:
            attrs = sanitize_attributes({
                "stage": safe_stage,
                "outcome": safe_outcome,
                "app.version": self.version,
            })
            self._stage_hist.record(max(0.0, float(duration_ms)), attrs)

    @contextmanager
    def stage_span(self, stage: str) -> Iterator[None]:
        safe_stage = normalize_stage(stage)
        t0 = time.perf_counter()
        outcome = "ok"
        if self.otel_active and self._tracer is not None:
            attrs = sanitize_attributes({"stage": safe_stage, "app.version": self.version})
            with self._tracer.start_as_current_span(f"triadrank.stage.{safe_stage}", attributes=attrs):
                try:
                    yield
                except BaseException:
                    outcome = "error"
                    raise
                finally:
                    self.record_stage(safe_stage, (time.perf_counter() - t0) * 1000.0, outcome)
        else:
            try:
                yield
            except BaseException:
                outcome = "error"
                raise
            finally:
                self.record_stage(safe_stage, (time.perf_counter() - t0) * 1000.0, outcome)

    @contextmanager
    def request_span(self, method: str, path: str) -> Iterator[Any]:
        route = normalize_route(path)
        safe_method = normalize_method(method)
        if self.otel_active and self._tracer is not None:
            attrs = sanitize_attributes({
                "route": route,
                "method": safe_method,
                "app.version": self.version,
            })
            with self._tracer.start_as_current_span(f"http.{safe_method} {route}", attributes=attrs) as span:
                yield span
        else:
            yield None

    def get_finished_spans(self) -> List[Any]:
        if self._span_exporter is None:
            return []
        return list(self._span_exporter.get_finished_spans())

    def get_metrics_data(self) -> Any:
        if self._metric_reader is None:
            return None
        return self._metric_reader.get_metrics_data()

    def reset(self) -> None:
        with self._lock:
            self._routes.clear()
            self._stages.clear()
            self._status_counts.clear()
            self._started_monotonic = time.monotonic()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            routes = {
                f"{method} {route}": bucket.snapshot()
                for (method, route), bucket in sorted(self._routes.items())
            }
            stages = {
                stage: bucket.snapshot()
                for stage, bucket in sorted(self._stages.items())
            }
            total_requests = sum(self._status_counts.values())
            status_counts = dict(self._status_counts)
            uptime_seconds = max(0.0, time.monotonic() - self._started_monotonic)

        return {
            "service_name": self.service_name,
            "version": self.version,
            "uptime_seconds": round(uptime_seconds, 3),
            "total_requests": total_requests,
            "status_counts": status_counts,
            "routes": routes,
            "stages": stages,
            "sample_window_max": _MAX_SAMPLES_PER_BUCKET,
            "otel": {
                "enabled": self.otel_enabled,
                "sdk_available": self.otel_sdk_available,
                "active": self.otel_active,
                "exporter_mode": self.exporter_mode,
                "external_export_enabled": False,
            },
            "contains_private_data": False,
        }
