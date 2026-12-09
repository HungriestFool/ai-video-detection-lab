#!/usr/bin/env python3
"""Fetch one pinned ModelScope weight, then verify all files against the HF catalog."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from fetch_defaker_weights import (
    atomic_json, file_hashes, load_catalog_file, now_utc,
    regular_destination_file, verify_files,
)


MS_REPO = "DanceText/DefakerOne2"
MS_REVISION = "04557b12c4676fbeebded6fbbe1fd5173050ba50"
WEIGHT_PATH = "preview/model.safetensors"
WEIGHT_SIZE = 4426558864
WEIGHT_SHA256 = "1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c"
WEIGHT_URL = (
    "https://modelscope.cn/api/v1/models/DanceText/DefakerOne2/repo"
    "?Revision=" + MS_REVISION + "&FilePath=preview%2Fmodel.safetensors"
)


class DownloadProtocolError(RuntimeError):
    pass


class PublicHTTPSRedirects(urllib.request.HTTPRedirectHandler):
    """Follow normal public HTTPS CDNs without logging signed URLs."""

    max_redirections = 5
    max_repeats = 2

    def __init__(self, emit):
        super().__init__()
        self.emit = emit

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        hops = getattr(req, "_aidetect_redirect_count", 0)
        if hops >= self.max_redirections:
            raise DownloadProtocolError("HTTPS redirect limit reached")
        try:
            parsed = urllib.parse.urlsplit(newurl)
            host = (parsed.hostname or "").lower().rstrip(".")
            parsed.port  # Reject malformed port syntax without printing the URL.
        except ValueError:
            raise DownloadProtocolError("Invalid redirect destination") from None
        if parsed.scheme != "https" or parsed.username is not None or parsed.password is not None:
            raise DownloadProtocolError("Redirect must use HTTPS without URL credentials")
        if not host or "%" in host or host == "localhost" or host.endswith((
            ".localhost", ".local", ".localdomain", ".internal", ".home.arpa",
        )):
            raise DownloadProtocolError("Redirect must target a public hostname")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            # Reject single-label/legacy numeric addresses; allow normal public
            # CDN hostnames returned by the official API without a brittle list.
            if "." not in host or re.fullmatch(r"[0-9.]+", host):
                raise DownloadProtocolError("Redirect must target a public hostname") from None
        else:
            if not address.is_global or address.is_multicast:
                raise DownloadProtocolError("Redirect to a non-public IP literal is not allowed")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected._aidetect_redirect_count = hops + 1
            for name in ("Authorization", "Proxy-Authorization", "Cookie", "Host"):
                redirected.remove_header(name)
            self.emit("http_redirect", http_status=code,
                      source_hostname=urllib.parse.urlsplit(req.full_url).hostname,
                      destination_hostname=host)
        return redirected


class Progress:
    """Emit bounded periodic observations even while a network read is waiting."""

    def __init__(self, log: Path, interval: float = 10):
        self.log = log
        self.interval = interval
        self.start = time.monotonic()
        self.bytes_received = 0
        self.phase = "preparing"
        self.part: Path | None = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        log.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields) -> None:
        with self.lock:
            row = {"time_utc": now_utc(), "event": event, "phase": self.phase,
                   "elapsed_s": round(time.monotonic() - self.start, 3),
                   "network_bytes_received_this_process": self.bytes_received, **fields}
            if self.part is not None:
                try:
                    row["partial_file_size_bytes"] = self.part.stat().st_size
                except FileNotFoundError:
                    pass
            line = json.dumps(row, ensure_ascii=False)
            with self.log.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            print(line, flush=True)

    def _watch(self) -> None:
        while not self.stop_event.wait(self.interval):
            self.emit("progress")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=self.interval + 1)


@contextmanager
def download_lock(destination: Path):
    path = regular_destination_file(destination, ".modelscope-download.lock")
    with path.open("a") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process is downloading to this local directory") from None
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def verify_one(destination: Path, entry: dict) -> None:
    verify_files(destination, {"files": [entry]})


def copy_small_files(source: Path, destination: Path, catalog: dict, progress: Progress) -> None:
    for entry in catalog["files"]:
        if entry["path"] == WEIGHT_PATH:
            continue
        source_file = regular_destination_file(source, entry["path"])
        verify_one(source, entry)
        target = regular_destination_file(destination, entry["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = regular_destination_file(destination, entry["path"] + ".copying")
        shutil.copyfile(source_file, temporary)
        temporary.replace(target)
        verify_one(destination, entry)
        progress.emit("copied_verified_support_file", path=entry["path"], size_bytes=entry["size_bytes"])


def download_weight(destination: Path, progress: Progress, *, timeout: float = 60,
                    attempts: int = 4, opener=None, expected_size: int = WEIGHT_SIZE,
                    expected_sha256: str = WEIGHT_SHA256) -> dict:
    """Resume only an identified .part; every response must honor the exact Range."""
    target = regular_destination_file(destination, WEIGHT_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = regular_destination_file(destination, WEIGHT_PATH + ".part")
    part_metadata = regular_destination_file(destination, WEIGHT_PATH + ".part.json")
    identity = {"url": WEIGHT_URL, "revision": MS_REVISION,
                "size_bytes": expected_size, "sha256": expected_sha256}
    if target.is_file():
        if target.stat().st_size != expected_size or file_hashes(target, expected_size)[0] != expected_sha256:
            raise ValueError("Existing final weight does not match the official catalog")
        progress.emit("reused_verified_weight", size_bytes=expected_size)
        return {"reused_complete_file": True, "resumed_from_bytes": expected_size,
                "network_bytes_received": 0, "download_elapsed_s": 0.0}
    if part.exists():
        if not part_metadata.is_file() or json.loads(part_metadata.read_text()) != identity:
            raise ValueError("Partial file identity is absent or mismatched; refusing to append")
    else:
        atomic_json(part_metadata, identity)
        part.touch(exist_ok=False)
    if part.stat().st_size > expected_size:
        raise ValueError("Partial file is larger than the expected weight")
    resumed_from = part.stat().st_size
    progress.part, progress.phase = part, "downloading"
    started, initial_bytes = time.monotonic(), progress.bytes_received
    progress.emit("download_started", expected_size_bytes=expected_size, resumed_from_bytes=resumed_from,
                  provider="modelscope", repo_id=MS_REPO, revision=MS_REVISION)
    opener = opener or urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl.create_default_context()), PublicHTTPSRedirects(progress.emit)
    )
    failures = 0
    while part.stat().st_size < expected_size:
        offset = part.stat().st_size
        request = urllib.request.Request(WEIGHT_URL, headers={
            "Range": f"bytes={offset}-", "Accept-Encoding": "identity",
            "User-Agent": "ai-video-detection-lab/1",
        })
        try:
            with opener.open(request, timeout=timeout) as response:
                status = response.status
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if status != 206 or match is None:
                    raise DownloadProtocolError("Expected HTTP 206 with a valid Content-Range; partial preserved")
                start, end, total = map(int, match.groups())
                if start != offset or not start <= end < total or total != expected_size:
                    raise DownloadProtocolError("Content-Range disagrees with requested offset or pinned size")
                length = response.headers.get("Content-Length")
                if length is None or not length.isdigit() or int(length) != end - start + 1:
                    raise DownloadProtocolError("Content-Length disagrees with Content-Range")
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise DownloadProtocolError("Compressed response cannot be appended to a byte range")
                progress.emit("range_response", status=status, start=start, end=end, total=total)
                remaining = end - start + 1
                with part.open("ab", buffering=0) as output:
                    while remaining:
                        block = response.read(min(256 * 1024, remaining))
                        if not block:
                            raise ConnectionError("Response ended before its declared byte range")
                        if output.write(block) != len(block):
                            raise OSError("Short local SSD write; partial file preserved")
                        progress.bytes_received += len(block)
                        remaining -= len(block)
                    os.fsync(output.fileno())
                failures = 0
        except urllib.error.HTTPError as error:
            # 403/429 and other 4xx are final. Do not rotate endpoints, tokens,
            # identities or retries to work around access or quota restrictions.
            if error.code < 500 or error.code > 599:
                progress.emit("http_rejected", http_status=error.code)
                raise DownloadProtocolError(f"HTTP {error.code}; stopped with partial preserved") from None
            failures += 1
            progress.emit("transient_http_error", http_status=error.code, attempt=failures)
        except urllib.error.URLError as error:
            if isinstance(error.reason, ssl.SSLCertVerificationError):
                raise DownloadProtocolError("TLS certificate verification failed") from None
            failures += 1
            progress.emit("network_error", error_type=type(error.reason).__name__, attempt=failures)
        except (TimeoutError, ConnectionError, http.client.HTTPException) as error:
            failures += 1
            progress.emit("network_error", error_type=type(error).__name__, attempt=failures)
        if failures:
            if failures >= attempts:
                raise RuntimeError("Download retry limit reached; identified .part preserved for explicit rerun")
            time.sleep(min(2 ** failures, 8))
    progress.phase = "verifying_weight"
    progress.emit("weight_downloaded", size_bytes=part.stat().st_size)
    if part.stat().st_size != expected_size or file_hashes(part, expected_size)[0] != expected_sha256:
        raise ValueError("Downloaded weight SHA-256/size mismatch; .part preserved, not published")
    part.replace(target)
    progress.part = None
    part_metadata.unlink()
    return {"reused_complete_file": False, "resumed_from_bytes": resumed_from,
            "network_bytes_received": progress.bytes_received - initial_bytes,
            "download_elapsed_s": round(time.monotonic() - started, 3)}


def publish_verified(destination: Path, target: Path, catalog: dict, progress: Progress) -> None:
    if target == destination or target in destination.parents or destination in target.parents:
        raise ValueError("Persistent copy must use a separate directory")
    progress.phase = "publishing_verified_copy"
    target.mkdir(parents=True, exist_ok=True)
    for entry in catalog["files"]:
        source = regular_destination_file(destination, entry["path"])
        final = regular_destination_file(target, entry["path"])
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            verify_one(target, entry)
            continue
        temporary = regular_destination_file(target, entry["path"] + ".copying")
        shutil.copyfile(source, temporary)
        actual_sha, actual_git = file_hashes(temporary, temporary.stat().st_size)
        if (temporary.stat().st_size != entry["size_bytes"] or
            (entry.get("expected_sha256") and actual_sha != entry["expected_sha256"]) or
            (entry.get("expected_git_blob_sha1") and actual_git != entry["expected_git_blob_sha1"])):
            raise ValueError(f"Persistent copy verification failed: {entry['path']}")
        temporary.replace(final)
        progress.emit("published_verified_file", path=entry["path"], size_bytes=entry["size_bytes"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True, help="local SSD directory; never /mnt")
    parser.add_argument("--source-dir", type=Path, help="completed HF supporting files; read only")
    parser.add_argument("--catalog-file", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True, help="persistent verification receipt")
    parser.add_argument("--progress-log", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true", help="no network or source copying")
    parser.add_argument("--publish-to", type=Path, help="independent persistent copy; preserve verified weights before inference")
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.attempts < 1:
        parser.error("timeout and attempts must be positive")
    if not args.verify_only and args.source_dir is None:
        parser.error("--source-dir is required for download")
    if args.publish_to is not None and not args.verify_only:
        parser.error("--publish-to requires --verify-only; inference is not a prerequisite")
    destination = args.dest.expanduser().absolute()
    if destination == Path("/mnt") or Path("/mnt") in destination.parents or destination.resolve() != destination:
        parser.error("--dest must be a plain local SSD path outside /mnt")
    catalog = load_catalog_file(args.catalog_file)
    weight = next(item for item in catalog["files"] if item["path"] == WEIGHT_PATH)
    if weight["size_bytes"] != WEIGHT_SIZE or weight["expected_sha256"] != WEIGHT_SHA256:
        raise ValueError("Official HF catalog does not match the checked ModelScope weight")
    destination.mkdir(parents=True, exist_ok=True)
    receipt = dict(catalog)
    previous = {}
    if args.verify_only and args.receipt.is_file():
        previous = json.loads(args.receipt.read_text())
        receipt["transfer"] = previous.get("transfer")
    receipt.update(state="verifying" if args.verify_only else "downloading", local_directory=str(destination),
                   provider="modelscope", modelscope_repo=MS_REPO, modelscope_revision=MS_REVISION,
                   modelscope_revision_scope=WEIGHT_PATH, download_url=WEIGHT_URL,
                   supporting_files_source=(str(args.source_dir.absolute()) if args.source_dir
                                            else previous.get("supporting_files_source")),
                   updated_at_utc=now_utc())
    atomic_json(args.receipt, receipt)
    with Progress(args.progress_log) as progress, download_lock(destination):
        try:
            if not args.verify_only:
                free = shutil.disk_usage(destination).free
                existing = regular_destination_file(destination, WEIGHT_PATH)
                if not existing.is_file():
                    existing = regular_destination_file(destination, WEIGHT_PATH + ".part")
                present = min(existing.stat().st_size, WEIGHT_SIZE) if existing.is_file() else 0
                if free < WEIGHT_SIZE - present + 512 * 1024 ** 2:
                    raise OSError("Insufficient local SSD space for weight plus reserve")
                copy_small_files(args.source_dir.expanduser().absolute(), destination, catalog, progress)
                receipt["transfer"] = download_weight(destination, progress, timeout=args.timeout, attempts=args.attempts)
            progress.phase = "verifying_all_files"
            receipt["files"] = verify_files(destination, catalog)
            receipt.update(state="verified", verified_at_utc=now_utc())
            atomic_json(destination / "download_manifest.json", receipt)
            atomic_json(args.receipt, receipt)
            progress.emit("all_files_verified", files=len(receipt["files"]), full_sha256_verified=True)
            if args.publish_to:
                target = args.publish_to.expanduser().absolute()
                if target.resolve() != target or "models-ms" not in target.parts:
                    raise ValueError("Publish path must be a plain independent models-ms directory")
                publish_verified(destination, target, catalog, progress)
                receipt.update(persistent_directory=str(target), persistent_copy_verified_at_utc=now_utc())
                atomic_json(target / "download_manifest.json", receipt)
                atomic_json(args.receipt, receipt)
        except Exception as error:
            receipt.update(state="failed", failed_at_utc=now_utc(), error_type=type(error).__name__)
            atomic_json(args.receipt, receipt)
            progress.emit("failed", error_type=type(error).__name__)
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
