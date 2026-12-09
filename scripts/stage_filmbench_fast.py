#!/usr/bin/env python3
"""Independent FilmBench sidecar: fixed hashes, SSD downloads, atomic NAS publication.

Does not modify the live preparer or its .part files/manifests. Benchmark the same
bounded public file prefix on both endpoints before choosing a transport. Existing
final files are SHA-verified; primary in-flight files are deferred to a final pass.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import stage_selected_data_fast as fast

expanded = fast.expanded


class SourceRejected(Exception):
    pass


REJECTED_HOSTS = set()


def now():
    return datetime.now(timezone.utc).isoformat()


def bounded_open(request, timeout):
    host = urllib.parse.urlparse(request.full_url).hostname
    if host in REJECTED_HOSTS:
        raise SourceRejected("Source already denied or rate-limited this batch; no further requests")
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 429):
            REJECTED_HOSTS.add(host)
            raise SourceRejected(f"HTTP {exc.code}: no authentication or automatic retry") from exc
        raise


def read_piece(response, amount, deadline, socket_timeout=12):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Sidecar wall-time budget exhausted")
    # Each HTTP response has its own socket; no global network settings change.
    try:
        response.fp.raw._sock.settimeout(min(socket_timeout, remaining))
    except AttributeError:
        pass
    return getattr(response, "read1", response.read)(amount)


def probe(row, endpoint):
    started = time.monotonic()
    count = min(4 * 1024 * 1024, row["size_bytes"])
    deadline = started + 25
    result = {"endpoint": endpoint, "sample_id": row["sample_id"], "requested_bytes": count,
              "cache_bypass": "always HTTP; local video files are not consulted"}
    received = 0
    try:
        url = expanded.d.url_for(expanded.d.SPECS["filmbench"], row["archive_member"], endpoint)
        with bounded_open(expanded.d.request(url, {"Range": f"bytes=0-{count - 1}"}), 12) as response:
            result.update(http_status=response.status, final_host=urllib.parse.urlparse(response.url).hostname)
            honored = response.status == 206 and response.headers.get("Content-Range") == f"bytes 0-{count - 1}/{row['size_bytes']}"
            if response.status == 206 and not honored:
                raise ValueError("Probe Content-Range differs from fixed file")
            if response.status not in (200, 206):
                raise ValueError("Unexpected HTTP status")
            result["range_honored"] = honored
            while received < count:
                data = read_piece(response, min(256 * 1024, count - received), deadline)
                if not data:
                    break
                if received == 0:
                    result["time_to_first_byte_s"] = time.monotonic() - started
                received += len(data)
        if received != count:
            raise OSError("Probe prefix incomplete")
        result["success"] = True
    except Exception as exc:
        result.update(success=False, error_type=type(exc).__name__, error=str(exc))
    result.update(bytes_received=received, elapsed_s=time.monotonic() - started)
    result["bytes_per_second"] = received / result["elapsed_s"] if result["success"] else None
    return result


def direct_download(row, target, endpoint, deadline):
    """Resume only this sidecar's SSD partial; never the primary's NAS partial."""
    partial = target.with_name(target.name + ".part")
    url = expanded.d.url_for(expanded.d.SPECS["filmbench"], row["archive_member"], endpoint)
    network_bytes, last = 0, None
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > row["size_bytes"]:
            raise ValueError("Own partial exceeds fixed file size")
        if offset == row["size_bytes"]:
            expanded.verify_video(partial, row)
            partial.replace(target)
            return network_bytes, attempt
        if deadline - time.monotonic() < 1:
            raise TimeoutError("Film stage deadline reached")
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with bounded_open(expanded.d.request(url, headers), min(12, deadline - time.monotonic())) as response:
                if response.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or tuple(map(int, (match[1], match[2], match[3]))) != (offset, row["size_bytes"] - 1, row["size_bytes"]):
                        raise ValueError("Resume range does not match pinned file")
                elif response.status == 200:
                    offset = 0  # Server ignored resume; restart only our SSD file.
                else:
                    raise ValueError("Unexpected direct-file HTTP status")
                with partial.open("ab" if offset else "wb") as stream:
                    while True:
                        chunk = read_piece(response, min(256 * 1024, row["size_bytes"] - offset + 1), deadline)
                        if not chunk:
                            break
                        offset += len(chunk)
                        network_bytes += len(chunk)
                        if offset > row["size_bytes"]:
                            raise ValueError("Response exceeds fixed file size")
                        stream.write(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
            if offset != row["size_bytes"]:
                raise OSError("Direct download incomplete")
            expanded.verify_video(partial, row)
            partial.replace(target)
            return network_bytes, attempt + 1
        except OSError as exc:
            last = exc
            if attempt < 2 and deadline - time.monotonic() > 2:
                time.sleep(attempt + 1)
    raise last


def stage(row, root, scratch, endpoint, deadline, defer_active):
    started = time.monotonic()
    destination = expanded.d.safe_target(root / "datasets/filmbench", row["archive_member"])
    common = {"sample_id": row["sample_id"], "size_bytes": row["size_bytes"], "sha256": row["sha256"]}
    if destination.exists():
        expanded.verify_video(destination, row)
        return {**common, "state": "existing_verified", "network_bytes": 0, "elapsed_s": time.monotonic() - started}
    if defer_active and destination.with_name(destination.name + ".part").exists():
        return {**common, "state": "deferred_primary_inflight", "network_bytes": 0, "elapsed_s": time.monotonic() - started}
    if time.monotonic() >= deadline:
        raise TimeoutError("Film stage budget exhausted before new download")
    source = scratch / (row["sha256"] + ".mp4")
    download_started = time.monotonic()
    network_bytes, attempts = direct_download(row, source, endpoint, deadline)
    download_elapsed = time.monotonic() - download_started
    publish_started = time.monotonic()
    try:
        state = fast.publish_verified(source, destination, row, row["sha256"])
    finally:
        source.unlink(missing_ok=True)
    return {**common, "state": state, "network_bytes": network_bytes, "attempts": attempts,
            "download_elapsed_s": download_elapsed, "publish_elapsed_s": time.monotonic() - publish_started,
            "elapsed_s": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--catalog-sha256", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, default=Path("/tmp/ai-video-film-stage"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--max-seconds", type=float, default=900)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 900:
        parser.error("--max-seconds must be positive and at most 900")
    if str(args.scratch_root.resolve()).startswith("/mnt/"):
        parser.error("SSD scratch must not be on /mnt")
    catalog, catalog_sha = expanded.load_catalog(args.catalog, args.catalog_sha256)
    rows = list(reversed([r for r in catalog["rows"] if r["dataset"] == "filmbench"]))
    args.outdir.mkdir(parents=True, exist_ok=True)
    args.scratch_root.mkdir(parents=True, exist_ok=True)
    started, t0 = now(), time.monotonic()
    deadline = t0 + args.max_seconds
    results, errors, endpoint = {}, {}, None
    def status(state):
        valid = [r for r in results.values() if r["state"] != "deferred_primary_inflight"]
        value = {"state": state, "started_at_utc": started, "updated_at_utc": now(), "elapsed_s": time.monotonic() - t0,
                 "catalog_sha256": catalog_sha, "endpoint": endpoint, "workers": args.workers, "n_expected": len(rows), "n_verified": len(valid),
                 "n_deferred_primary": sum(r["state"] == "deferred_primary_inflight" for r in results.values()), "n_errors": len(errors),
                 "verified_video_bytes": sum(r["size_bytes"] for r in valid), "successful_network_bytes": sum(r.get("network_bytes", 0) for r in valid)}
        expanded.atomic_json(args.outdir / "status.json", value)
        print(json.dumps(value), flush=True)
        return value
    status("probing")
    with ThreadPoolExecutor(max_workers=2) as pool:
        routes = list(pool.map(lambda source: probe(rows[0], source), ("https://huggingface.co", "https://hf-mirror.com")))
    successful = [r for r in routes if r["success"]]
    endpoint = max(successful, key=lambda r: r["bytes_per_second"])["endpoint"] if successful else "https://hf-mirror.com"
    # Never retry an endpoint that explicitly denied/rate-limited the probe.
    selected_probe = next(r for r in routes if r["endpoint"] == endpoint)
    expanded.atomic_json(args.outdir / "routes.json", {"routes": routes, "selected_endpoint": endpoint, "note": "Same fixed four-MiB prefix; short-sample speed is not a guarantee of sustained whole-file throughput."})
    if not successful and selected_probe.get("error_type") == "SourceRejected":
        status("source_rejected")
        return 1
    with tempfile.TemporaryDirectory(prefix="run-", dir=args.scratch_root) as scratch:
        def phase(pending, defer_active):
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                future_map = {pool.submit(stage, row, args.root.resolve(), Path(scratch), endpoint, deadline, defer_active): row for row in pending}
                for future in as_completed(future_map):
                    row = future_map[future]
                    try:
                        results[row["sample_id"]] = future.result()
                        errors.pop(row["sample_id"], None)
                    except Exception as exc:
                        errors[row["sample_id"]] = {"sample_id": row["sample_id"], "type": type(exc).__name__, "error": str(exc)}
                    status("staging")
        phase(rows, True)
        deferred = [r for r in rows if results.get(r["sample_id"], {}).get("state") == "deferred_primary_inflight"]
        if deferred and deadline - time.monotonic() > 30:
            # Recheck finals first; only remaining primary files can be duplicated,
            # after the non-overlapping tail has been staged and hash-verified.
            phase(deferred, False)
    # Final independent pass observes files the original workers may have finished.
    for row in rows:
        if time.monotonic() >= deadline:
            break
        previous = results.get(row["sample_id"], {})
        if previous.get("state") not in (None, "deferred_primary_inflight") and row["sample_id"] not in errors:
            continue  # Already full-SHA checked during this sidecar; avoid a second bulk NAS read.
        target = expanded.d.safe_target(args.root.resolve() / "datasets/filmbench", row["archive_member"])
        if not target.exists():
            continue
        try:
            expanded.verify_video(target, row)
            previous = results.get(row["sample_id"], {})
            results[row["sample_id"]] = {**previous, "sample_id": row["sample_id"], "size_bytes": row["size_bytes"], "sha256": row["sha256"],
                                         "state": previous.get("state") if previous.get("state") not in (None, "deferred_primary_inflight") else "primary_completed_verified"}
            errors.pop(row["sample_id"], None)
        except ValueError as exc:
            errors[row["sample_id"]] = {"sample_id": row["sample_id"], "type": type(exc).__name__, "error": str(exc)}
    n_valid = sum(r["state"] != "deferred_primary_inflight" for r in results.values())
    final = status("complete" if n_valid == len(rows) and not errors else "partial")
    expanded.atomic_json(args.outdir / "receipt.json", {**final, "results": list(results.values()), "errors": list(errors.values()),
                          "integrity": "Every published FilmBench file matched its complete official pinned SHA256; SSD and NAS copy checked; primary .part files/manifests untouched.",
                          "note": "Already failed original preparer tasks are not reset by this sidecar. Failed-request transferred bytes are not fully counted."})
    return int(final["state"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
