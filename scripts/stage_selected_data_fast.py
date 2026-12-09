#!/usr/bin/env python3
"""Safely pre-stage frozen GenBuster/ViF selections alongside a running downloader.

One combined Range operation per ZIP member (redirects may add HTTP hops).
Download/decompress on SSD, fully validate, copy into an independently named NAS
temporary file, validate that copy, then atomically publish the final filename.
Never touches the running preparer's .expanded.part files or its manifests.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
import urllib.error
import urllib.request
import zlib

import prepare_expanded300 as expanded


def now():
    return datetime.now(timezone.utc).isoformat()


def combined_range(row):
    info = row["zip_info"]
    spec = expanded.d.SPECS[row["dataset"]]
    if info["flag_bits"] & 1 or info["compress_type"] not in (0, 8):
        raise ValueError("Encrypted or unsupported ZIP member")
    encoding = "utf-8" if info["flag_bits"] & 0x800 else "cp437"
    # Local extra length is uint16. This bounded over-read avoids two extra RTTs.
    start = info["header_offset"]
    end = min(spec["size"] - 1, start + 30 + len(row["archive_member"].encode(encoding)) + 65535 + info["compress_size"] - 1)
    if start < 0 or end < start or end - start + 1 > 128 * 1024 * 1024:
        raise ValueError("Unexpected combined Range size")
    return start, end


def decode_member(raw, row):
    info = row["zip_info"]
    if len(raw) < 30:
        raise ValueError("Incomplete ZIP header")
    fields = struct.unpack("<IHHHHHIIIHH", raw[:30])
    signature, _, flags, method = fields[:4]
    filename_length, extra_length = fields[-2:]
    if signature != 0x04034B50 or flags & 1 or method != info["compress_type"]:
        raise ValueError("ZIP local header differs from frozen catalog")
    filename = raw[30:30 + filename_length].decode("utf-8" if flags & 0x800 else "cp437")
    if filename != row["archive_member"]:
        raise ValueError("ZIP local filename differs from frozen catalog")
    offset = 30 + filename_length + extra_length
    payload = raw[offset:offset + info["compress_size"]]
    if len(payload) != info["compress_size"]:
        raise ValueError("Incomplete ZIP member payload")
    if method == 8:
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(payload, row["size_bytes"] + 1)
        if len(data) > row["size_bytes"] or decoder.unconsumed_tail:
            raise ValueError("Inflated ZIP member exceeds its frozen size")
        data += decoder.flush(row["size_bytes"] - len(data) + 1)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid ZIP deflate boundary")
    else:
        data = payload
    if len(data) != row["size_bytes"]:
        raise ValueError("ZIP member size mismatch")
    if f"{zlib.crc32(data) & 0xffffffff:08x}" != row["zip_crc32"]:
        raise ValueError("Full-member CRC32 mismatch")
    sha = hashlib.sha256(data).hexdigest()
    if row.get("sha256") and sha != row["sha256"]:
        raise ValueError("Full-member SHA256 mismatch")
    return data, sha


def fetch_member(row, endpoint, timeout, deadline):
    spec = expanded.d.SPECS[row["dataset"]]
    start, end = combined_range(row)
    url = expanded.d.url_for(spec, spec["archive"], endpoint)
    last = None
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining < 1:
            raise TimeoutError("Fast-stage time budget exhausted")
        try:
            request = expanded.d.request(url, {"Range": f"bytes={start}-{end}"})
            try:
                response = urllib.request.urlopen(request, timeout=min(timeout, remaining))
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 429):
                    raise ValueError(f"HTTP {exc.code}: source rejected the request; no automatic retry") from exc
                raise
            with response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{spec['size']}":
                    raise ValueError("Server did not honor the exact combined Range; no full ZIP fallback")
                raw = response.read(end - start + 2)
            if len(raw) != end - start + 1:
                raise OSError("Incomplete combined Range response")
            data, sha = decode_member(raw, row)
            return data, sha, len(raw), attempt + 1
        except (OSError, TimeoutError) as exc:
            last = exc
            if attempt < 2 and deadline - time.monotonic() > 2:
                time.sleep(attempt + 1)
    raise last


def publish_verified(source, destination, row, sha):
    """A final name is never created until its complete bytes have been verified."""
    verified_row = dict(row, sha256=sha)
    if destination.exists():
        existing_sha = expanded.verify_video(destination, row)
        if existing_sha != sha:
            raise ValueError("Concurrent final file differs from independently verified source")
        return "concurrent_complete_file_reused"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=destination.name + ".fast-stage-", suffix=".part", dir=destination.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as output, source.open("rb") as input_stream:
            shutil.copyfileobj(input_stream, output, 4 * 1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        expanded.verify_video(temporary, verified_row)
        if destination.exists():
            if expanded.verify_video(destination, row) != sha:
                raise ValueError("Concurrent final file differs from staged bytes")
            return "concurrent_complete_file_reused"
        # Controlled concurrency: both writers publish the same frozen member only
        # after verification. The primary preparer uses a different temporary name.
        temporary.replace(destination)
        expanded.verify_video(destination, verified_row)
        return "published_atomically"
    finally:
        if temporary.exists():
            temporary.unlink()


def stage_one(row, root, scratch, endpoint, timeout, deadline):
    started = time.monotonic()
    destination = expanded.d.safe_target(root / "datasets" / row["dataset"], row["archive_member"])
    if destination.exists():
        sha = expanded.verify_video(destination, row)
        return {"sample_id": row["sample_id"], "dataset": row["dataset"], "state": "existing_verified", "size_bytes": row["size_bytes"], "sha256": sha, "network_bytes": 0, "range_attempts": 0, "elapsed_s": time.monotonic() - started}
    if time.monotonic() >= deadline:
        raise TimeoutError("Fast-stage time budget exhausted before request")
    data, sha, transferred, attempts = fetch_member(row, endpoint, timeout, deadline)
    fd, name = tempfile.mkstemp(prefix="video-", suffix=".mp4", dir=scratch)
    source = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        del data
        expanded.verify_video(source, dict(row, sha256=sha))
        state = publish_verified(source, destination, row, sha)
    finally:
        source.unlink(missing_ok=True)
    return {"sample_id": row["sample_id"], "dataset": row["dataset"], "state": state, "size_bytes": row["size_bytes"], "sha256": sha,
            "zip_crc32": row["zip_crc32"], "network_bytes": transferred, "range_attempts": attempts, "elapsed_s": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Same data root as the running preparer")
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--catalog-sha256")
    parser.add_argument("--datasets", nargs="+", choices=("genbuster-mini", "vif-cot"), default=["genbuster-mini", "vif-cot"])
    parser.add_argument("--hf-endpoint", type=expanded.d.validate_hf_endpoint, default="https://hf-mirror.com")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--timeout", type=float, default=25)
    parser.add_argument("--max-seconds", type=float, default=900)
    parser.add_argument("--scratch-root", type=Path, default=Path("/tmp/ai-video-fast-stage"))
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Optional bounded transport check; never changes the frozen primary manifest")
    args = parser.parse_args()
    if args.timeout <= 0 or args.max_seconds <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Timeout, budget and optional limit must be positive")
    catalog, catalog_sha = expanded.load_catalog(args.catalog, args.catalog_sha256)
    rows = []
    # Reverse each dataset's order to pre-stage later queued work first.
    for name in dict.fromkeys(args.datasets):
        rows.extend(reversed([r for r in catalog["rows"] if r["dataset"] == name]))
    if args.limit is not None:
        rows = rows[:args.limit]
    args.scratch_root.mkdir(parents=True, exist_ok=True)
    if str(args.scratch_root.resolve()).startswith("/mnt/"):
        parser.error("Use local SSD for --scratch-root, not the shared /mnt filesystem")
    started, started_clock = now(), time.monotonic()
    deadline = started_clock + args.max_seconds
    completed, errors = [], []
    def snapshot(state):
        value = {"schema_version": 1, "state": state, "started_at_utc": started, "updated_at_utc": now(), "elapsed_s": time.monotonic() - started_clock,
                 "catalog_sha256": catalog_sha, "endpoint": args.hf_endpoint, "workers": args.workers, "n_expected": len(rows), "n_verified": len(completed), "n_errors": len(errors),
                 "video_bytes_verified": sum(r["size_bytes"] for r in completed), "successful_response_bytes": sum(r["network_bytes"] for r in completed),
                 "state_counts": dict(expanded.collections.Counter(r["state"] for r in completed)), "completed": completed, "errors": errors,
                 "integrity_note": "Full selected-member CRC32 and full-file SHA256; no complete archive SHA verification. Failed samples are not replaced. Failed-attempt transfer bytes and redirect hops are not measured."}
        expanded.atomic_json(args.receipt, value)
        print(json.dumps({k: value[k] for k in ("state", "elapsed_s", "n_expected", "n_verified", "n_errors", "video_bytes_verified")}), flush=True)
    snapshot("running")
    with tempfile.TemporaryDirectory(prefix="run-", dir=args.scratch_root) as scratch, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(stage_one, row, args.root.resolve(), Path(scratch), args.hf_endpoint, args.timeout, deadline): row for row in rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                completed.append(future.result())
            except Exception as exc:
                errors.append({"sample_id": row["sample_id"], "dataset": row["dataset"], "type": type(exc).__name__, "error": str(exc)})
            snapshot("running")
    snapshot("complete" if not errors else "partial_with_errors")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
