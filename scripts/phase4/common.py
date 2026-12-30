"""Shared helpers for Phase 4 scripts (zero private payload leakage)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute full SHA-256 hex digest streaming from disk (raw bytes)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_lf_normalized(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 of a text/JSON file with CRLF normalized to LF.

    Handles ``\\r\\n`` sequences split across chunk boundaries so digests match
    identically across Windows CRLF and Linux/Git LF checkouts. Never use for
    binary model weights or PDFs.
    """
    digest = hashlib.sha256()
    pending_cr = False
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            if pending_cr:
                chunk = b"\r" + chunk
                pending_cr = False
            if chunk.endswith(b"\r"):
                pending_cr = True
                chunk = chunk[:-1]
            digest.update(chunk.replace(b"\r\n", b"\n"))
    if pending_cr:
        digest.update(b"\r")
    return digest.hexdigest()


def normalize_rel_posix(raw: str) -> str:
    """Normalize a relative POSIX path, collapsing '.', '..', and duplicate slashes."""
    import posixpath

    cleaned = str(raw or "").replace("\\", "/").strip()
    if not cleaned:
        return ""
    norm = posixpath.normpath(cleaned)
    return "" if norm == "." else norm


def is_safe_relative_posix(raw: Any) -> bool:
    if not isinstance(raw, str) or not raw.strip() or raw != raw.strip():
        return False
    if raw.startswith(("/", "\\")) or ":" in raw.replace("\\", "/").split("/", 1)[0]:
        return False
    parts = raw.replace("\\", "/").split("/")
    return ".." not in parts


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def load_json_strict(path: Path) -> Any:
    """Load JSON strictly rejecting NaN, Infinity, and -Infinity constants."""
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json)


def is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def is_hex_string(value: Any, length: int) -> bool:
    if not isinstance(value, str) or len(value) != length:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def parse_iso_utc_strict(raw: Any) -> Optional[datetime]:
    """Parse a timezone-aware ISO-8601 timestamp string into UTC datetime."""
    if not isinstance(raw, str) or not raw.strip() or raw != raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt.astimezone(timezone.utc)


def relative_posix_or_name(path: Path, root: Path = PROJECT_ROOT) -> str:
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        return resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        return resolved.name


_TEXT_EVIDENCE_SUFFIXES = frozenset({".json", ".jsonl", ".txt", ".md", ".yaml", ".yml", ".csv"})


def file_provenance(path: Path, root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    resolved = path.resolve()
    info: Dict[str, Any] = {
        "path": relative_posix_or_name(resolved, root),
        "size_bytes": int(resolved.stat().st_size),
        "sha256": sha256_file(resolved),
    }
    if resolved.suffix.lower() in _TEXT_EVIDENCE_SUFFIXES:
        info["sha256_lf"] = sha256_lf_normalized(resolved)
    return info


def partial_sha256_16(path: Path, sample_bytes: int = 2 * 1024 * 1024) -> str:
    """Match Phase 2 partial fingerprint format (first 2 MiB + last 2 MiB if > 4 MiB + size)."""
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        digest.update(fh.read(sample_bytes))
        if size > sample_bytes * 2:
            fh.seek(size - sample_bytes)
            digest.update(fh.read(sample_bytes))
    digest.update(str(size).encode("utf-8"))
    return digest.hexdigest()[:16]


def canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def safe_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception:
        return "unknown"


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile matching numpy default."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def summarize_samples(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {
            "n": 0,
            "total_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    total = float(sum(values))
    return {
        "n": len(values),
        "total_ms": round(total, 3),
        "mean_ms": round(total / len(values), 3),
        "p50_ms": round(percentile(values, 50.0), 3),
        "p95_ms": round(percentile(values, 95.0), 3),
        "p99_ms": round(percentile(values, 99.0), 3),
        "min_ms": round(float(min(values)), 3),
        "max_ms": round(float(max(values)), 3),
    }


def collect_environment_metadata() -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count_logical": os.cpu_count(),
        "git_sha": safe_git_sha(),
        "env": {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", ""),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE", ""),
            "MODEL_DEVICE": os.environ.get("MODEL_DEVICE", ""),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", ""),
        },
    }
    try:
        import torch

        meta["torch_version"] = torch.__version__
        meta["torch_num_threads"] = int(torch.get_num_threads())
        meta["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        meta["torch_version"] = "unavailable"
    try:
        import transformers

        meta["transformers_version"] = transformers.__version__
    except Exception:
        meta["transformers_version"] = "unavailable"
    try:
        import spacy

        meta["spacy_version"] = spacy.__version__
    except Exception:
        meta["spacy_version"] = "unavailable"
    return meta


def is_loopback_url(url: str) -> bool:
    """Strictly allow only loopback HTTP/HTTPS targets."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = parsed.hostname
    if not host:
        return False
    if host.casefold() == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
        return bool(addr.is_loopback)
    except ValueError:
        return False


def ensure_loopback_url(url: str) -> str:
    if not is_loopback_url(url):
        raise ValueError(
            f"Refusing non-loopback target '{url}'. Phase 4 load tests are strictly loopback-only "
            "(127.0.0.1, ::1, or localhost)."
        )
    return url.rstrip("/")


def build_minimal_pdf(pages_lines: Sequence[Sequence[str]]) -> bytes:
    """Build a valid multi-page searchable PDF in pure Python (no external deps)."""
    objects: List[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")    # placeholder 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: List[int] = []
    for lines in pages_lines:
        stream_cmds = ["BT", "/F1 11 Tf", "50 760 Td", "15 TL"]
        for idx, line in enumerate(lines):
            escaped = (
                line.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
                .encode("latin-1", "replace")
                .decode("latin-1")
            )
            if idx == 0:
                stream_cmds.append(f"({escaped}) Tj")
            else:
                stream_cmds.append(f"T* ({escaped}) Tj")
        stream_cmds.append("ET")
        content_bytes = "\n".join(stream_cmds).encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(content_bytes)} >>\nstream\n".encode("ascii")
            + content_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj_num, body in enumerate(objects, 1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_offset = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def check_no_private_keys(obj: Any, forbidden: Iterable[str]) -> List[str]:
    """Return any forbidden raw-payload keys found anywhere inside a nested JSON object."""
    bad = {k.casefold() for k in forbidden}
    hits: List[str] = []

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                key_path = f"{prefix}.{k}" if prefix else str(k)
                if str(k).casefold() in bad:
                    hits.append(key_path)
                _walk(v, key_path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{prefix}[{idx}]")

    _walk(obj, "")
    return hits
