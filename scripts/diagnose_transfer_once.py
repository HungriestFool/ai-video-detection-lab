#!/usr/bin/env python3
"""One-shot, stdlib-only transfer/I/O diagnosis; no installation or model run.

MatPool entrypoint: python3 /mnt/AI_Video_Lab_20261209/diagnose_transfer_once.py
Default output directory is reserved exclusively, so provider restarts do not
repeat traffic. No proxy, credentials, DNS changes, retries or quota workarounds.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


DEFAULT_OUTPUT = "/mnt/AI_Video_Lab_20261209/transfer-diagnostic-20261209-02"
RANGE_BYTES = 4 * 1024 * 1024
DISK_BYTES = 32 * 1024 * 1024
GLOBAL_LIMIT = 300
MODEL_REPO = "qcf568/DefakerOne2"
MODEL_REVISION = "00111bb17f534a42fa66ccd07bb82390a0019174"
MODEL_SIZE = 4426558864
MODEL_SHA256 = "1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c"
CATALOG_SHA256 = "a6081c80f25192be9ebb83e68c3e2783bf04ade756dd4da53295b8aa468c3fff"
DRIVE_ID = "1XKOlVLgFK--dlTNC71O0pHcuhwmx0_Z6"
DRIVE_SIZE = 1337515374
DRIVE_REFERENCE_SHA256 = "1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d"
MIRROR = "https://hf-mirror.com"
URLS = {
    "native_drive_4m": "https://drive.usercontent.google.com/download?id=" + DRIVE_ID + "&export=download&confirm=t",
    "defaker_mirror_4m": MIRROR + "/" + MODEL_REPO + "/resolve/" + MODEL_REVISION + "/preview/model.safetensors",
    "mirror_metadata": MIRROR + "/api/models/" + MODEL_REPO + "/revision/" + MODEL_REVISION + "?blobs=true",
    # Public read-token route: huggingface_hub/utils/_xet.py, version 1.33.0.
    # Response headers/body can contain a short-lived token: never retain them.
    "mirror_public_xet_token": MIRROR + "/api/models/" + MODEL_REPO + "/xet-read-token/" + MODEL_REVISION,
}
CURRENT_CHILD = None


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


class SafeFailure(Exception):
    pass


def public_host(url, family):
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise SafeFailure("non_public_https_url")
    if family == "drive":
        allowed = host in {"drive.google.com", "drive.usercontent.google.com"} or host.endswith(".googleusercontent.com")
    else:
        allowed = host in {"hf-mirror.com", "huggingface.co"} or host.endswith(".huggingface.co") or host.endswith(".hf.co")
    if not allowed:
        raise SafeFailure("unreviewed_redirect_host")
    return host


class Redirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, family):
        self.family, self.count = family, 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.count += 1
        if self.count > 6:
            raise SafeFailure("redirect_limit")
        public_host(newurl, self.family)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def opener(family):
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        Redirects(family),
    )


def http_worker(kind):
    status_only = kind in {"mirror_metadata", "mirror_public_xet_token"}
    family = "drive" if kind == "native_drive_4m" else "hf"
    url = URLS[kind]
    result = {"host": public_host(url, family), "status": "started"}
    if not status_only:
        result.update(bytes_read=0, requested_bytes=RANGE_BYTES, full_file_sha256_verified=False)
    emit({"progress": result})
    started = time.monotonic()
    headers = {"User-Agent": "ai-video-transfer-diagnostic/1", "Accept-Encoding": "identity"}
    if not status_only:
        headers["Range"] = "bytes=0-" + str(RANGE_BYTES - 1)
    try:
        with opener(family).open(urllib.request.Request(url, headers=headers), timeout=60) as response:
            result["host"] = public_host(response.geturl(), family)
            code = response.status
            if status_only:
                # Host and HTTP status only. Do not read metadata/token bodies,
                # inspect token values, or print response headers/URLs.
                result["status"] = "http_" + str(code)
                emit({"result": result})
                return
            result["http_status"] = code
            result["headers_s"] = time.monotonic() - started
            if code != 206:
                raise SafeFailure("range_not_honored_body_not_read")
            expected_size = DRIVE_SIZE if family == "drive" else MODEL_SIZE
            expected_range = "bytes 0-" + str(RANGE_BYTES - 1) + "/" + str(expected_size)
            if response.headers.get("Content-Range", "") != expected_range:
                raise SafeFailure("content_range_mismatch_body_not_read")
            declared = response.headers.get("Content-Length")
            if declared is not None and declared != str(RANGE_BYTES):
                raise SafeFailure("content_length_mismatch_body_not_read")
            content_type = response.headers.get_content_type()
            if content_type not in {"application/octet-stream", "binary/octet-stream", "application/zip", "application/x-pytorch", "application/x-safetensors"}:
                raise SafeFailure("unexpected_content_type_body_not_read")
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise SafeFailure("encoded_body_not_read")
            digest = hashlib.sha256()
            prefix = bytearray()
            last_emit, last_bytes = time.monotonic(), 0
            while result["bytes_read"] < RANGE_BYTES:
                remaining = RANGE_BYTES - result["bytes_read"]
                block = response.read1(min(65536, remaining))
                if not block:
                    break
                if result["bytes_read"] == 0:
                    result["ttfb_s"] = time.monotonic() - started
                digest.update(block)
                if len(prefix) < 65536:
                    prefix.extend(block[:65536 - len(prefix)])
                result["bytes_read"] += len(block)
                now = time.monotonic()
                if now - last_emit >= 1 or result["bytes_read"] - last_bytes >= 262144:
                    result["elapsed_s"] = now - started
                    emit({"progress": result})
                    last_emit, last_bytes = now, result["bytes_read"]
            if result["bytes_read"] != RANGE_BYTES:
                raise SafeFailure("partial_sample")
            if family == "drive":
                valid = bytes(prefix[:4]) == b"PK\x03\x04"
            else:
                size = struct.unpack("<Q", prefix[:8])[0] if len(prefix) >= 8 else 0
                valid = 2 <= size < expected_size - 8 and bytes(prefix[8:]).lstrip().startswith(b"{")
                if valid and size + 8 <= len(prefix):
                    valid = isinstance(json.loads(bytes(prefix[8:8 + size])), dict)
            if not valid:
                raise SafeFailure("payload_type_mismatch")
            result.update(status="sample_complete", payload_type_validated=True,
                          sample_sha256=digest.hexdigest())
    except urllib.error.HTTPError as error:
        result["status"] = "http_" + str(error.code)
        if not status_only:
            result["http_status"] = error.code
        error.close()  # No body read, no retry, including 403/429.
    except SafeFailure as error:
        result["status"] = str(error)  # Only our fixed non-sensitive codes.
    except BaseException as error:
        result["status"] = "error_" + type(error).__name__  # Never print URL/error text.
    if not status_only:
        result["elapsed_s"] = time.monotonic() - started
        if result["status"] == "sample_complete":
            result["bytes_per_second"] = result["bytes_read"] / result["elapsed_s"]
    emit({"result": result})


def io_worker(location, directory):
    result = {"location": location, "status": "started", "requested_bytes": DISK_BYTES}
    emit({"progress": result})
    name = None
    try:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = os.urandom(DISK_BYTES)  # Generate before timing disk writes.
        fd, name = tempfile.mkstemp(prefix="transfer-io-", suffix=".tmp", dir=str(directory))
        with os.fdopen(fd, "wb", buffering=0) as stream:
            started = time.monotonic()
            view = memoryview(payload)
            written = 0
            while written < len(view):
                count = stream.write(view[written:written + 1048576])
                if not count:
                    raise SafeFailure("short_write")
                written += count
            result["write_s"] = time.monotonic() - started
            started = time.monotonic()
            os.fsync(stream.fileno())
            result["fsync_s"] = time.monotonic() - started
            result["cache_drop_advised"] = False
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    result["cache_drop_advised"] = True
                except OSError:
                    pass
        emit({"progress": result})
        started = time.monotonic()
        with open(name, "rb", buffering=0) as stream:
            blocks, remaining = [], DISK_BYTES
            while remaining:
                block = stream.read(min(1048576, remaining))
                if not block:
                    break
                blocks.append(block)
                remaining -= len(block)
        result["read_s"] = time.monotonic() - started
        content = b"".join(blocks)
        if len(content) != DISK_BYTES or hashlib.sha256(content).digest() != hashlib.sha256(payload).digest():
            raise SafeFailure("disk_roundtrip_mismatch")
        result.update(status="io_complete", bytes_verified=DISK_BYTES,
                      write_and_fsync_bytes_per_second=DISK_BYTES / (result["write_s"] + result["fsync_s"]),
                      read_bytes_per_second=DISK_BYTES / result["read_s"],
                      cache_note="buffered_IO; fadvise_is_best_effort; not_a_physical_SSD_or_cold_cache_measurement")
    except SafeFailure as error:
        result["status"] = str(error)
    except BaseException as error:
        result["status"] = "error_" + type(error).__name__
    finally:
        if name:
            try:
                os.unlink(name)
            except OSError:
                result["temporary_file_cleanup_failed"] = True
    emit({"result": result})


def bounded_worker(kind, directory, seconds):
    global CURRENT_CHILD
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", kind]
    if directory:
        command += ["--worker-directory", directory]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
    CURRENT_CHILD = process
    timed_out = False
    try:
        output, _ = process.communicate(timeout=seconds)
    except subprocess.TimeoutExpired as error:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        try:
            output, _ = process.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            output = error.output or b""
    finally:
        CURRENT_CHILD = None
    last = {}
    for line in output.decode("utf-8", errors="replace").splitlines():
        try:
            packet = json.loads(line)
        except ValueError:
            continue
        last = packet.get("result", packet.get("progress", last))
    if timed_out or not last or last.get("status") == "started":
        last["status"] = "wall_clock_timeout" if timed_out else "worker_failed"
        if kind not in {"mirror_metadata", "mirror_public_xet_token"}:
            last["progress_is_lower_bound"] = True
    return last


def hard_deadline(signum, frame):
    if CURRENT_CHILD is not None:
        try:
            os.killpg(CURRENT_CHILD.pid, signal.SIGKILL)
        except OSError:
            pass
    emit({"status": "overall_300_second_limit"})
    os._exit(124)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--local-directory", default="/root/ai-video-runtime/transfer-diagnostic")
    parser.add_argument("--worker", choices=list(URLS) + ["local_io", "persistent_io"], help=argparse.SUPPRESS)
    parser.add_argument("--worker-directory", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if args.worker in URLS:
            http_worker(args.worker)
        else:
            io_worker("local_runtime" if args.worker == "local_io" else "persistent_mnt", args.worker_directory)
        return 0
    signal.signal(signal.SIGALRM, hard_deadline)
    signal.alarm(GLOBAL_LIMIT)
    started = time.monotonic()
    output = Path(args.output_dir).expanduser().resolve()
    if not str(output).startswith("/mnt/") or str(Path(args.local_directory).resolve()).startswith("/mnt/"):
        parser.error("Output must be under /mnt; local I/O must be outside /mnt")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("started.json", "diagnostic.log", "results.json")):
        emit({"status": "existing_run_preserved_no_repeat"})
        return 0
    try:
        with (output / "started.json").open("x", encoding="utf-8") as stream:
            json.dump({"started_at_utc": utc_now(), "status": "reserved"}, stream)
    except FileExistsError:
        emit({"status": "existing_run_preserved_no_repeat"})
        return 0
    report = {
        "schema_version": 1, "started_at_utc": utc_now(), "status": "running",
        "limits": {"overall_seconds": 300, "network_source_seconds_max": 60,
                   "range_bytes": RANGE_BYTES, "sequential_io_bytes": DISK_BYTES},
        "credential_or_proxy_use": False,
        "sources": {"native_scale": {"source": "official_Google_Drive", "size_bytes": DRIVE_SIZE,
                    "local_official_copy_sha256": DRIVE_REFERENCE_SHA256, "author_signature": False},
                    "defaker": {"repo": MODEL_REPO, "revision": MODEL_REVISION,
                    "file": "preview/model.safetensors", "size_bytes": MODEL_SIZE,
                    "full_sha256": MODEL_SHA256, "official_catalog_sha256": CATALOG_SHA256}},
        "results": {},
    }
    with (output / "diagnostic.log").open("x", encoding="utf-8") as log:
        def record(value):
            value = dict(value, recorded_at_utc=utc_now())
            log.write(json.dumps(value, ensure_ascii=False) + "\n"); log.flush()
            emit(value)
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            devices = [row.strip().split(", ") for row in gpu.stdout.splitlines() if row.strip()]
            if gpu.returncode or not devices or any(len(row) != 3 for row in devices):
                raise SafeFailure("target_gpu_not_verified")
            report["gpu"] = [{"name": row[0], "driver": row[1], "memory_mib": row[2]} for row in devices]
            blocked_hf = None
            jobs = [("local_io", args.local_directory, 30), ("persistent_io", str(output), 30),
                    ("mirror_metadata", None, 30), ("mirror_public_xet_token", None, 30),
                    ("native_drive_4m", None, 60), ("defaker_mirror_4m", None, 60)]
            for kind, directory, budget in jobs:
                if blocked_hf and kind in {"mirror_public_xet_token", "defaker_mirror_4m"}:
                    result = {"host": "hf-mirror.com", "status": "skipped_after_" + blocked_hf}
                else:
                    remaining = GLOBAL_LIMIT - 10 - (time.monotonic() - started)
                    if remaining <= 1:
                        result = {"status": "overall_budget_exhausted"}
                    else:
                        record({"stage": kind, "status": "started", "timeout_s": min(budget, remaining)})
                        result = bounded_worker(kind, directory, min(budget, remaining))
                if kind.startswith("mirror_") and result.get("status") in {"http_403", "http_429"}:
                    blocked_hf = result["status"]
                report["results"][kind] = result
                record({"stage": kind, "result": result})
            report["status"] = "diagnosis_complete"
        except BaseException as error:
            report.update(status="diagnosis_error", error_type=type(error).__name__)
            record({"status": "diagnosis_error", "error_type": type(error).__name__})
        report.update(finished_at_utc=utc_now(), elapsed_s=time.monotonic() - started)
        report["notes"] = ["Range samples do not validate complete model files or sustained throughput.",
                           "Metadata/token probes retain only host and status, not bodies/headers.",
                           "Disk read may be cached; local target is not independently certified physical SSD.",
                           "HTTP 403/429 ends that source without retry; no network configuration is changed."]
        with (output / "results.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        record({"status": report["status"], "results": "results.json"})
    signal.alarm(0)
    return 0 if report["status"] == "diagnosis_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
