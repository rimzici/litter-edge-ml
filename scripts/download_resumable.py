"""Resumable, chunked, parallel HTTP file downloader with MD5 and ZIP verification."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import threading
import time
from typing import Callable
import zipfile

import requests

_CONTENT_RANGE_RE = re.compile(r"bytes\s+\d+-\d+/(\d+|\*)")
_STREAM_BLOCK_BYTES = 256 * 1024


def compute_chunks(total_size: int, chunk_size: int) -> list[tuple[int, int, int]]:
    """Split ``total_size`` bytes into inclusive ``(chunk_idx, start_byte, end_byte)`` ranges."""
    if total_size <= 0:
        raise ValueError(f"total_size must be positive, got {total_size}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    chunks: list[tuple[int, int, int]] = []
    start = 0
    chunk_idx = 0
    while start < total_size:
        end = min(start + chunk_size - 1, total_size - 1)
        chunks.append((chunk_idx, start, end))
        start = end + 1
        chunk_idx += 1
    return chunks


def probe_remote(
    url: str,
    timeout: tuple[float, float] = (15.0, 30.0),
) -> tuple[int, bool]:
    """Probe ``url`` for total byte length and HTTP Range support.

    Returns ``(total_size, supports_range)``.
    """
    headers = {"Range": "bytes=0-0"}
    with requests.get(
        url,
        headers=headers,
        stream=True,
        allow_redirects=True,
        timeout=timeout,
    ) as resp:
        resp.raise_for_status()
        supports_range = resp.status_code == 206

        if supports_range:
            content_range = resp.headers.get("Content-Range", "")
            match = _CONTENT_RANGE_RE.search(content_range)
            if match and match.group(1) != "*":
                return int(match.group(1)), True
            content_length = resp.headers.get("Content-Length")
            if content_length is not None:
                return int(content_length), True
            raise ValueError(f"Missing total size in 206 response headers: {dict(resp.headers)}")

        content_length = resp.headers.get("Content-Length")
        if content_length is None:
            raise ValueError(f"Missing Content-Length in {resp.status_code} response")
        return int(content_length), False


def _sleep_backoff(attempt: int, base: float, factor: float, jitter_max: float, cap: float = 60.0) -> None:
    delay = min(cap, base * (factor ** attempt)) + random.uniform(0.0, jitter_max)
    time.sleep(delay)


def download_chunk(
    url: str,
    chunk_idx: int,
    start: int,
    end: int,
    chunks_dir: Path,
    max_retries: int = 25,
    timeout: tuple[float, float] = (15.0, 30.0),
    progress_cb: Callable[[int], None] | None = None,
) -> Path:
    """Download a single inclusive byte range ``[start, end]`` with `.part` resume and retries."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    part_path = chunks_dir / f"chunk_{chunk_idx:04d}.part"
    done_path = chunks_dir / f"chunk_{chunk_idx:04d}.done"
    expected_len = end - start + 1

    if done_path.is_file() and done_path.stat().st_size == expected_len:
        return done_path

    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        existing = part_path.stat().st_size if part_path.is_file() else 0
        if existing > expected_len:
            part_path.unlink(missing_ok=True)
            existing = 0
        elif existing == expected_len:
            os.replace(part_path, done_path)
            return done_path

        range_header = f"bytes={start + existing}-{end}"
        try:
            with requests.get(
                url,
                headers={"Range": range_header},
                stream=True,
                allow_redirects=True,
                timeout=timeout,
            ) as resp:
                if resp.status_code in (429, 503):
                    last_error = RuntimeError(f"HTTP {resp.status_code} for chunk {chunk_idx}")
                    if attempt < max_retries:
                        _sleep_backoff(attempt, base=2.0, factor=1.7, jitter_max=1.5)
                    continue

                if resp.status_code == 416:
                    last_error = RuntimeError(f"HTTP 416 for chunk {chunk_idx} ({range_header})")
                    part_path.unlink(missing_ok=True)
                    if attempt < max_retries:
                        _sleep_backoff(min(attempt, 10), base=1.5, factor=1.5, jitter_max=1.0)
                    continue

                resp.raise_for_status()

                if existing > 0 and resp.status_code == 200:
                    mode = "wb"
                elif resp.status_code == 206 and existing > 0:
                    mode = "ab"
                else:
                    mode = "wb"

                with open(part_path, mode) as fh:
                    for block in resp.iter_content(chunk_size=_STREAM_BLOCK_BYTES):
                        if not block:
                            continue
                        fh.write(block)
                        if progress_cb is not None:
                            progress_cb(len(block))
                    fh.flush()

            actual_len = part_path.stat().st_size if part_path.is_file() else 0
            if actual_len == expected_len:
                os.replace(part_path, done_path)
                return done_path

            if actual_len > expected_len:
                part_path.unlink(missing_ok=True)
            last_error = RuntimeError(
                f"Truncated chunk {chunk_idx}: got {actual_len} bytes, expected {expected_len}"
            )
        except (requests.RequestException, OSError) as exc:
            last_error = exc

        if attempt < max_retries:
            _sleep_backoff(min(attempt, 10), base=1.5, factor=1.5, jitter_max=1.0)

    raise RuntimeError(
        f"Failed to download chunk {chunk_idx} ({start}-{end}) after {max_retries + 1} attempts: {last_error}"
    )


def assemble_and_verify_md5(
    done_paths: list[Path],
    dest_path: Path,
    expected_md5: str | None = None,
    block_size: int = 4 * 1024 * 1024,
) -> str:
    """Assemble ``done_paths`` sequentially into ``dest_path`` and optionally verify MD5."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    assembling_path = dest_path.with_suffix(dest_path.suffix + ".assembling")
    hasher = hashlib.md5()

    try:
        with open(assembling_path, "wb") as out_fh:
            for chunk_path in done_paths:
                with open(chunk_path, "rb") as in_fh:
                    while True:
                        buf = in_fh.read(block_size)
                        if not buf:
                            break
                        out_fh.write(buf)
                        hasher.update(buf)
            out_fh.flush()
            os.fsync(out_fh.fileno())

        actual_md5 = hasher.hexdigest()
        os.replace(assembling_path, dest_path)
    except Exception:
        assembling_path.unlink(missing_ok=True)
        raise

    if expected_md5 is not None and actual_md5.lower() != expected_md5.lower().strip():
        raise ValueError(
            f"MD5 mismatch for {dest_path}: expected {expected_md5.lower().strip()}, got {actual_md5}"
        )

    return actual_md5


def _format_progress(
    completed_chunks: int,
    total_chunks: int,
    bytes_done: int,
    total_size: int,
    elapsed_s: float,
) -> str:
    gb_done = bytes_done / (1024**3)
    gb_total = total_size / (1024**3)
    rate_bps = bytes_done / elapsed_s if elapsed_s > 0 else 0.0
    rate_mbs = rate_bps / (1024**2)
    remaining = max(0, total_size - bytes_done)
    eta_s = remaining / rate_bps if rate_bps > 0 else 0.0
    return (
        f"{completed_chunks}/{total_chunks} chunks | "
        f"{gb_done:.2f} / {gb_total:.2f} GB | "
        f"{rate_mbs:.2f} MB/s | ETA {eta_s:.0f}s"
    )


def download_file_resumable(
    url: str,
    dest: Path,
    chunk_mb: int = 64,
    workers: int = 4,
    expected_md5: str | None = None,
    max_retries: int = 25,
    verify_zip: bool = False,
    progress_interval: float = 30.0,
) -> dict:
    """Download ``url`` to ``dest`` in parallel resumable chunks, verify, and clean up."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.monotonic()

    total_size, supports_range = probe_remote(url)
    if not supports_range:
        effective_workers = 1
        chunks = [(0, 0, total_size - 1)]
    else:
        effective_workers = max(1, workers)
        chunks = compute_chunks(total_size, chunk_mb * 1024 * 1024)

    chunks_dir = dest.parent / f".{dest.name}.chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Seed byte progress from already-completed chunks so resumed runs report accurate progress.
    initial_bytes = 0
    for idx, start, end in chunks:
        expected_len = end - start + 1
        done_path = chunks_dir / f"chunk_{idx:04d}.done"
        part_path = chunks_dir / f"chunk_{idx:04d}.part"
        if done_path.is_file() and done_path.stat().st_size == expected_len:
            initial_bytes += expected_len
        elif part_path.is_file():
            initial_bytes += min(part_path.stat().st_size, expected_len)

    lock = threading.Lock()
    state = {
        "bytes_done": initial_bytes,
        "completed_chunks": 0,
        "last_print": start_time,
    }

    def on_progress(n_bytes: int) -> None:
        now = time.monotonic()
        with lock:
            state["bytes_done"] += n_bytes
            if progress_interval > 0 and (now - state["last_print"]) >= progress_interval:
                state["last_print"] = now
                print(
                    _format_progress(
                        state["completed_chunks"],
                        len(chunks),
                        min(state["bytes_done"], total_size),
                        total_size,
                        now - start_time,
                    ),
                    flush=True,
                )

    done_paths_by_idx: dict[int, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as executor:
        future_to_idx = {
            executor.submit(
                download_chunk,
                url,
                idx,
                start,
                end,
                chunks_dir,
                max_retries,
                (15.0, 30.0),
                on_progress,
            ): idx
            for idx, start, end in chunks
        }
        try:
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                done_paths_by_idx[idx] = fut.result()
                now = time.monotonic()
                with lock:
                    state["completed_chunks"] += 1
                    if progress_interval > 0 and (
                        state["completed_chunks"] == len(chunks)
                        or (now - state["last_print"]) >= progress_interval
                    ):
                        state["last_print"] = now
                        print(
                            _format_progress(
                                state["completed_chunks"],
                                len(chunks),
                                min(state["bytes_done"], total_size),
                                total_size,
                                now - start_time,
                            ),
                            flush=True,
                        )
        except Exception:
            for fut in future_to_idx:
                fut.cancel()
            raise

    ordered_done_paths = [done_paths_by_idx[idx] for idx, _, _ in chunks]
    actual_md5 = assemble_and_verify_md5(ordered_done_paths, dest, expected_md5=expected_md5)

    if verify_zip:
        try:
            with zipfile.ZipFile(dest, "r") as zf:
                bad_entry = zf.testzip()
        except zipfile.BadZipFile as exc:
            raise RuntimeError(f"ZIP verification failed for {dest}: {exc}") from exc
        if bad_entry is not None:
            raise RuntimeError(f"Corrupt ZIP entry in {dest}: {bad_entry}")

    shutil.rmtree(chunks_dir)
    elapsed_s = time.monotonic() - start_time

    return {
        "dest": str(dest),
        "size_bytes": dest.stat().st_size,
        "md5": actual_md5,
        "chunks": len(chunks),
        "elapsed_s": round(elapsed_s, 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for resumable file downloads."""
    parser = argparse.ArgumentParser(description="Resumable chunked parallel downloader.")
    parser.add_argument("--url", required=True, help="Source HTTP/HTTPS URL.")
    parser.add_argument("--dest", required=True, type=Path, help="Destination file path.")
    parser.add_argument("--chunk-mb", type=int, default=64, help="Chunk size in MiB (default: 64).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel chunk workers (default: 4).")
    parser.add_argument("--expected-md5", default=None, help="Optional expected MD5 hex digest.")
    parser.add_argument("--max-retries", type=int, default=25, help="Max retries per chunk (default: 25).")
    parser.add_argument("--verify-zip", action="store_true", help="Verify ZIP integrity after assembly.")
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=30.0,
        help="Progress print interval in seconds (default: 30.0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    summary = download_file_resumable(
        url=args.url,
        dest=args.dest,
        chunk_mb=args.chunk_mb,
        workers=args.workers,
        expected_md5=args.expected_md5,
        max_retries=args.max_retries,
        verify_zip=args.verify_zip,
        progress_interval=args.progress_interval,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
