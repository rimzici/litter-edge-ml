"""Unit and integration tests for scripts/download_resumable.py."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import os
from pathlib import Path
import re
import sys
import threading
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import download_resumable as dr  # noqa: E402

_RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")


@dataclass
class _ServerState:
    payload: bytes
    support_range: bool = True
    fail_503_once: bool = False
    drop_connection_once: bool = False
    truncate_content_once: bool = False
    requests_log: list[tuple[str, str | None]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    _503_used: bool = False
    _drop_used: bool = False
    _truncate_used: bool = False


def _make_handler(state: _ServerState) -> type[BaseHTTPRequestHandler]:
    class RangeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            range_hdr = self.headers.get("Range")
            with state.lock:
                state.requests_log.append((self.path, range_hdr))
                if state.fail_503_once and not state._503_used:
                    state._503_used = True
                    body = b"Service Unavailable"
                    self.send_response(503)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                should_drop = False
                should_truncate = False
                if state.drop_connection_once and range_hdr != "bytes=0-0" and not state._drop_used:
                    state._drop_used = True
                    should_drop = True
                elif state.truncate_content_once and range_hdr != "bytes=0-0" and not state._truncate_used:
                    state._truncate_used = True
                    should_truncate = True

            total = len(state.payload)
            if state.support_range and range_hdr:
                match = _RANGE_RE.fullmatch(range_hdr.strip())
                if not match:
                    self.send_response(416)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else total - 1
                if start >= total or end < start or end >= total:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                chunk = state.payload[start : end + 1]
                if should_truncate and len(chunk) > 16:
                    partial = chunk[: len(chunk) // 3]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{start + len(partial) - 1}/{total}")
                    self.send_header("Content-Length", str(len(partial)))
                    self.end_headers()
                    self.wfile.write(partial)
                    return

                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                if should_drop and len(chunk) > 16:
                    # Send only a prefix and close the connection abruptly to simulate socket drop.
                    self.wfile.write(chunk[: len(chunk) // 3])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(chunk)
                return

            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.end_headers()
            self.wfile.write(state.payload)

    return RangeHandler


class _LocalRangeServer:
    def __init__(self, state: _ServerState) -> None:
        self.state = state
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address
        return f"http://{host}:{port}/artifact.bin"

    def __enter__(self) -> "_LocalRangeServer":
        self.thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def test_compute_chunks() -> None:
    # Exact multiple
    assert dr.compute_chunks(100, 25) == [
        (0, 0, 24),
        (1, 25, 49),
        (2, 50, 74),
        (3, 75, 99),
    ]
    # Remainder
    assert dr.compute_chunks(10, 4) == [
        (0, 0, 3),
        (1, 4, 7),
        (2, 8, 9),
    ]
    # Smaller than chunk_size
    assert dr.compute_chunks(5, 64) == [(0, 0, 4)]

    # Invalid inputs
    for total_size, chunk_size in [(0, 10), (-5, 10), (10, 0), (10, -1)]:
        with pytest.raises(ValueError):
            dr.compute_chunks(total_size, chunk_size)


def test_partial_part_resume(tmp_path: Path) -> None:
    payload = os.urandom(16_384)
    state = _ServerState(payload=payload)
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()

    # Pre-seed the first half of chunk 0 into .part
    half = len(payload) // 2
    part_path = chunks_dir / "chunk_0000.part"
    part_path.write_bytes(payload[:half])

    with _LocalRangeServer(state) as srv:
        done_path = dr.download_chunk(
            url=srv.url,
            chunk_idx=0,
            start=0,
            end=len(payload) - 1,
            chunks_dir=chunks_dir,
            max_retries=3,
        )

    assert done_path == chunks_dir / "chunk_0000.done"
    assert done_path.is_file()
    assert not part_path.exists()
    assert done_path.read_bytes() == payload
    assert state.requests_log == [("/artifact.bin", f"bytes={half}-{len(payload) - 1}")]


def test_retry_on_503_and_truncated_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dr.time, "sleep", lambda _: None)

    payload = b"0123456789abcdef" * 1024  # 16 KiB

    # 1. HTTP 503 on first attempt, succeeds on second
    state_503 = _ServerState(payload=payload, fail_503_once=True)
    chunks_503 = tmp_path / "c503"
    with _LocalRangeServer(state_503) as srv:
        done_503 = dr.download_chunk(
            url=srv.url,
            chunk_idx=0,
            start=0,
            end=len(payload) - 1,
            chunks_dir=chunks_503,
            max_retries=3,
        )
    assert done_503.read_bytes() == payload
    assert len(state_503.requests_log) == 2

    # 2. Abrupt socket drop mid-stream on first attempt, succeeds on retry
    state_drop = _ServerState(payload=payload, drop_connection_once=True)
    chunks_drop = tmp_path / "cdrop"
    with _LocalRangeServer(state_drop) as srv:
        done_drop = dr.download_chunk(
            url=srv.url,
            chunk_idx=0,
            start=0,
            end=len(payload) - 1,
            chunks_dir=chunks_drop,
            max_retries=3,
        )
    assert done_drop.read_bytes() == payload
    assert len(state_drop.requests_log) == 2

    # 3. Truncated 206 body on first attempt, resumes remaining bytes on retry
    state_trunc = _ServerState(payload=payload, truncate_content_once=True)
    chunks_trunc = tmp_path / "ctrunc"
    with _LocalRangeServer(state_trunc) as srv:
        done_trunc = dr.download_chunk(
            url=srv.url,
            chunk_idx=0,
            start=0,
            end=len(payload) - 1,
            chunks_dir=chunks_trunc,
            max_retries=3,
        )
    assert done_trunc.read_bytes() == payload
    assert len(state_trunc.requests_log) == 2
    assert state_trunc.requests_log[0][1] == f"bytes=0-{len(payload) - 1}"
    assert state_trunc.requests_log[1][1] == f"bytes={len(payload) // 3}-{len(payload) - 1}"


def test_assemble_and_verify_md5(tmp_path: Path) -> None:
    part_a = b"alpha-" * 100
    part_b = b"beta-" * 150
    full = part_a + part_b
    expected_md5 = hashlib.md5(full).hexdigest()

    c0 = tmp_path / "chunk_0000.done"
    c1 = tmp_path / "chunk_0001.done"
    c0.write_bytes(part_a)
    c1.write_bytes(part_b)

    dest = tmp_path / "assembled.bin"
    actual_md5 = dr.assemble_and_verify_md5([c0, c1], dest, expected_md5=expected_md5.upper())
    assert actual_md5 == expected_md5
    assert dest.read_bytes() == full
    assert not dest.with_suffix(dest.suffix + ".assembling").exists()

    with pytest.raises(ValueError, match="MD5 mismatch"):
        dr.assemble_and_verify_md5([c0, c1], dest, expected_md5="0" * 32)


def test_end_to_end_download_file_resumable(tmp_path: Path) -> None:
    # 2.05 MiB so chunk_mb=1 splits into 3 chunks across 2 workers.
    payload = os.urandom(2 * 1024 * 1024 + 50_000)
    expected_md5 = hashlib.md5(payload).hexdigest()
    state = _ServerState(payload=payload)
    dest = tmp_path / "dataset.bin"

    with _LocalRangeServer(state) as srv:
        summary = dr.download_file_resumable(
            url=srv.url,
            dest=dest,
            chunk_mb=1,
            workers=2,
            expected_md5=expected_md5,
            max_retries=5,
            progress_interval=0.0,
        )

    assert dest.is_file()
    assert dest.read_bytes() == payload
    assert summary["dest"] == str(dest)
    assert summary["size_bytes"] == len(payload)
    assert summary["md5"] == expected_md5
    assert summary["chunks"] == 3
    assert not (tmp_path / f".{dest.name}.chunks").exists()


def test_end_to_end_verify_zip_and_non_range_fallback(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("hello.txt", "world" * 100)
    zip_payload = buf.getvalue()

    state = _ServerState(payload=zip_payload, support_range=False)
    dest = tmp_path / "archive.zip"

    with _LocalRangeServer(state) as srv:
        summary = dr.download_file_resumable(
            url=srv.url,
            dest=dest,
            chunk_mb=1,
            workers=4,
            verify_zip=True,
            progress_interval=0.0,
        )

    assert summary["chunks"] == 1
    assert dest.read_bytes() == zip_payload
    assert not (tmp_path / f".{dest.name}.chunks").exists()
