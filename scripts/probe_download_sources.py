#!/usr/bin/env python3
"""Bounded public-artifact download probes on the actual GPU host.

Python 3.8+, standard library only. Does not install packages, read credentials,
change global mirrors, download complete artifacts, or execute downloaded code.
"""
import argparse
import datetime
import hashlib
import ipaddress
import json
import multiprocessing
import os
from pathlib import Path
import platform
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


MAX_BODY_BYTES = 4_000_000
DEFAULT_SAMPLE_BYTES = 2_000_000
DEFAULT_MODEL_SAMPLE_BYTES = 262144
DEFAULT_MODEL_TIMEOUT_SECONDS = 30
UV_FILENAME = "uv-0.9.4-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
UV_RELATIVE = "packages/fa/8a/235e90024d54aa62a5a4f0afe05ae2be3d039ecb90e3cc0048e50bb14b8d/" + UV_FILENAME
HF_PATH = "datasets/JoeLeelyf/ViF-CoT-4K/resolve/c9e9b30e47e216f72c50664c43750674a79c0ded/source_videos.zip"
HF_MODEL_PATH = "qcf568/DefakerOne2/resolve/00111bb17f534a42fa66ccd07bb82390a0019174/preview/model.safetensors"
ARTIFACTS = {
    "pypi": {
        "filename": UV_FILENAME, "size_bytes": 21308444, "payload_format": "zip",
        "sha256": "d89f88df09d571f6d06228b32a6a71100905eb64343247317d363bcd774ee870",
        "prefix_bytes": 65536,
        "prefix_sha256": "7c4a87878a9367766aeef15df47f27bdcfdfa8795dff4ca39a8600f1edd1aaf0",
        "prefix_hash_origin": "computed from the complete official wheel after matching its publisher SHA256",
        "official_metadata": "https://pypi.org/pypi/uv/0.9.4/json",
    },
    "hf": {
        "filename": "source_videos.zip", "size_bytes": 1294907616, "payload_format": "zip",
        "sha256": "6f47fc9935c6545c7c237a6d15ef8c0e7e26a6826160bb54a6f2f5e83d2c6fae",
        "repo": "JoeLeelyf/ViF-CoT-4K", "revision": "c9e9b30e47e216f72c50664c43750674a79c0ded",
        "official_metadata": "https://huggingface.co/datasets/JoeLeelyf/ViF-CoT-4K/tree/c9e9b30e47e216f72c50664c43750674a79c0ded",
    },
    "hf_model": {
        "filename": "preview/model.safetensors", "size_bytes": 4426558864, "payload_format": "safetensors",
        "sha256": "1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c",
        "repo": "qcf568/DefakerOne2", "revision": "00111bb17f534a42fa66ccd07bb82390a0019174",
        "official_metadata": "https://huggingface.co/qcf568/DefakerOne2/blob/00111bb17f534a42fa66ccd07bb82390a0019174/preview/model.safetensors",
    },
}
SOURCES = [
    {"id": "pypi_official", "group": "pypi", "kind": "official",
     "url": "https://files.pythonhosted.org/" + UV_RELATIVE,
     "index_url": "https://pypi.org/simple/",
     "evidence_url": "https://pypi.org/pypi/uv/0.9.4/json"},
    {"id": "pypi_tuna", "group": "pypi", "kind": "university_mirror",
     "url": "https://pypi.tuna.tsinghua.edu.cn/" + UV_RELATIVE,
     "index_url": "https://pypi.tuna.tsinghua.edu.cn/simple/",
     "evidence_url": "https://mirrors.tuna.tsinghua.edu.cn/help/pypi/",
     "artifact_metadata_url": "https://pypi.tuna.tsinghua.edu.cn/simple/uv/",
     "artifact_confirmation": "PEP691 exact filename, SHA256, size and relative URL matched on 2026-12-09"},
    {"id": "pypi_ustc", "group": "pypi", "kind": "university_mirror",
     "url": "https://mirrors.ustc.edu.cn/pypi/" + UV_RELATIVE,
     "index_url": "https://mirrors.ustc.edu.cn/pypi/simple/",
     "evidence_url": "https://mirrors.ustc.edu.cn/help/pypi.html",
     "artifact_metadata_url": "https://mirrors.ustc.edu.cn/pypi/simple/uv/",
     "artifact_confirmation": "PEP691 exact filename, SHA256, size and relative URL matched on 2026-12-09"},
    {"id": "hf_official", "group": "hf", "kind": "official",
     "url": "https://huggingface.co/" + HF_PATH,
     "endpoint": "https://huggingface.co",
     "evidence_url": "https://huggingface.co/docs/huggingface_hub/guides/download"},
    {"id": "hf_mirror_third_party", "group": "hf", "kind": "third_party_mirror_not_huggingface",
     "url": "https://hf-mirror.com/" + HF_PATH,
     "endpoint": "https://hf-mirror.com", "opt_in": True,
     "evidence_url": "https://hf-mirror.com/"},
    {"id": "hf_model_official", "group": "hf_model", "kind": "official",
     "url": "https://huggingface.co/" + HF_MODEL_PATH,
     "endpoint": "https://huggingface.co",
     "evidence_url": ARTIFACTS["hf_model"]["official_metadata"]},
    {"id": "hf_model_mirror_third_party", "group": "hf_model", "kind": "third_party_mirror_not_huggingface",
     "url": "https://hf-mirror.com/" + HF_MODEL_PATH,
     "endpoint": "https://hf-mirror.com", "opt_in": True,
     "evidence_url": "https://hf-mirror.com/"},
]
ALLOWED_DOMAINS = {
    "pypi": ("pythonhosted.org", "pypi.org", "tsinghua.edu.cn", "ustc.edu.cn", "sjtu.edu.cn"),
    "hf": ("huggingface.co", "hf.co", "hf-mirror.com", "amazonaws.com", "cloudfront.net"),
    "hf_model": ("huggingface.co", "hf.co", "hf-mirror.com", "amazonaws.com", "cloudfront.net"),
}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def redact_url(value):
    parsed = urllib.parse.urlsplit(value)
    host = parsed.hostname or ""
    if parsed.port:
        host += ":" + str(parsed.port)
    return urllib.parse.urlunsplit((parsed.scheme, host, parsed.path,
                                    "REDACTED" if parsed.query else "", ""))


def validate_url(value, group):
    parsed = urllib.parse.urlsplit(value)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or parsed.username is not None or parsed.password is not None:
        raise ValueError("Only HTTPS public URLs without embedded credentials are allowed")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError("IP-literal endpoints are not approved public sources")
    if not any(host == domain or host.endswith("." + domain) for domain in ALLOWED_DOMAINS[group]):
        raise ValueError("Redirect/file host needs source review: " + host)
    if parsed.port not in (None, 443):
        raise ValueError("Only normal HTTPS port 443 is allowed")
    return value


def make_request(url, count):
    return urllib.request.Request(url, method="GET", headers={
        "User-Agent": "ai-video-detection-lab-bounded-probe/1.0",
        "Accept-Encoding": "identity", "Range": "bytes=0-{}".format(count - 1)})


class PublicRedirects(urllib.request.HTTPRedirectHandler):
    """Follow reviewed HTTPS hosts without forwarding credentials or draining bodies."""
    def __init__(self, group, count, state):
        self.group, self.count, self.state = group, count, state

    def http_error_302(self, request, response, code, message, headers):
        location = headers.get("Location") or headers.get("URI")
        if not location:
            response.close()
            raise ValueError("Redirect has no location")
        destination = urllib.parse.urljoin(request.full_url, location)
        self.state["redirects"].append({"status": code, "from": redact_url(request.full_url), "to": redact_url(destination)})
        # urllib's default redirect handler drains the entire redirect body.
        # Closing it directly keeps the body budget bounded even on bad servers.
        response.close()
        if len(self.state["redirects"]) > 6:
            raise ValueError("More than six redirects")
        validate_url(destination, self.group)
        return self.parent.open(make_request(destination, self.count), timeout=request.timeout)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def validate_response(status, headers, count, total_size):
    if status != 206:
        raise ValueError("Expected HTTP 206 for a bounded byte range; response body was not read")
    expected = "bytes 0-{}/{}".format(count - 1, total_size)
    if headers.get("Content-Range") != expected:
        raise ValueError("Content-Range does not identify the requested prefix of the pinned artifact")
    if headers.get("Content-Encoding", "identity").lower() not in ("", "identity"):
        raise ValueError("Encoded response would not measure the pinned artifact bytes")
    length = headers.get("Content-Length")
    if length is not None and int(length) != count:
        raise ValueError("Content-Length differs from the requested sample")


def validate_prefix(prefix, artifact):
    prefix = bytes(prefix)
    if artifact["payload_format"] == "zip":
        if not prefix.startswith(b"PK\x03\x04"):
            raise ValueError("Response is not the expected ZIP/wheel payload")
        return {"payload_format": "zip", "payload_prefix_validated": True}
    if artifact["payload_format"] == "safetensors":
        if len(prefix) < 10:
            raise ValueError("Safetensors prefix is too short")
        header_length = int.from_bytes(prefix[:8], byteorder="little", signed=False)
        if not 2 <= header_length < artifact["size_bytes"] - 8:
            raise ValueError("Safetensors header length is outside the pinned file")
        if not prefix[8:].lstrip().startswith(b"{"):
            raise ValueError("Safetensors header does not start with a JSON object")
        complete_header = header_length <= len(prefix) - 8
        if complete_header and not isinstance(json.loads(prefix[8:8 + header_length].decode("utf-8")), dict):
            raise ValueError("Safetensors header is not a JSON object")
        return {"payload_format": "safetensors", "payload_prefix_validated": True,
                "safetensors_header_length": header_length, "complete_header_json_parsed": complete_header}
    raise ValueError("Unrecognised pinned artifact format")


def clean_error(error):
    if isinstance(error, urllib.error.HTTPError):
        return {"type": "HTTPError", "http_status": error.code, "message": "Server returned HTTP {}".format(error.code)}
    message = re.sub(r"https?://[^\s'\"]+", lambda m: redact_url(m.group(0)), str(error))
    return {"type": type(error).__name__, "message": message[:400]}


def initial_state(source, count):
    return {"source_id": source["id"], "group": source["group"], "source_kind": source["kind"],
            "request_url": redact_url(source["url"]), "success": False,
            "requested_bytes": count, "bytes_read": 0, "ttfb_s": None,
            "elapsed_s": None, "bytes_per_second": None, "transfer_bytes_per_second": None,
            "final_url": None, "final_domain": None, "redirects": [],
            "tls_validation_required": True, "tls_verified": False,
            "http_response_received": False, "range_validated": False,
            "full_file_sha256_verified": False, "error": None}


def describe_outcome(state):
    """Separate a bounded sample failure from evidence of download reachability."""
    state["sample_complete"] = state["bytes_read"] == state["requested_bytes"]
    if state["success"]:
        outcome = "complete_valid_sample"
    elif 0 < state["bytes_read"] < state["requested_bytes"]:
        outcome = "reachable_partial_sample"
    elif state["sample_complete"]:
        outcome = "sample_validation_failed"
    elif state.get("range_validated"):
        outcome = "reachable_no_body_sample"
    elif state.get("http_response_received"):
        outcome = "http_response_without_valid_sample"
    else:
        outcome = "connection_not_established_by_probe"
    state["probe_outcome"] = outcome
    return state


def group_budget(group, sample_bytes, timeout_seconds,
                 model_sample_bytes=DEFAULT_MODEL_SAMPLE_BYTES,
                 model_timeout_seconds=DEFAULT_MODEL_TIMEOUT_SECONDS):
    if group == "hf_model":
        return {"sample_bytes": model_sample_bytes, "timeout_seconds": model_timeout_seconds}
    return {"sample_bytes": sample_bytes, "timeout_seconds": timeout_seconds}


def probe_worker(connection, source, count, socket_timeout):
    state = initial_state(source, count)
    started = time.monotonic()
    try:
        artifact = ARTIFACTS[source["group"]]
        validate_url(source["url"], source["group"])
        redirects = PublicRedirects(source["group"], count, state)
        # No environment proxies, netrc, cookies, HF/PyPI tokens, authentication
        # handlers or user-supplied headers enter this credential-free probe.
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()), redirects)
        digest = hashlib.sha256()
        prefix = bytearray()
        with opener.open(make_request(source["url"], count), timeout=socket_timeout) as response:
            state.update(http_status=response.status, final_url=redact_url(response.geturl()),
                         final_domain=urllib.parse.urlsplit(response.geturl()).hostname,
                         tls_verified=True, http_response_received=True,
                         content_range=response.headers.get("Content-Range"))
            connection.send(("progress", state))
            validate_response(response.status, response.headers, count, artifact["size_bytes"])
            state["range_validated"] = True
            connection.send(("progress", state))
            reader = getattr(response, "read1", response.read)
            while state["bytes_read"] < count:
                amount = 1 if not state["bytes_read"] else min(65536, count - state["bytes_read"])
                block = reader(amount)
                if not block:
                    raise OSError("Response ended before the complete bounded sample")
                if state["ttfb_s"] is None:
                    state["ttfb_s"] = time.monotonic() - started
                digest.update(block)
                if len(prefix) < 65536:
                    prefix.extend(block[:65536 - len(prefix)])
                state["bytes_read"] += len(block)
                state["elapsed_s"] = time.monotonic() - started
                connection.send(("progress", state))
        state.update(validate_prefix(prefix, artifact))
        state["prefix_sha256"] = hashlib.sha256(prefix).hexdigest()
        if artifact.get("prefix_sha256") and state["prefix_sha256"] != artifact["prefix_sha256"]:
            raise ValueError("Downloaded prefix disagrees with the SHA-verified official wheel")
        state["sample_sha256"] = digest.hexdigest()
        state["elapsed_s"] = time.monotonic() - started
        state["bytes_per_second"] = state["bytes_read"] / state["elapsed_s"]
        transfer_time = state["elapsed_s"] - state["ttfb_s"]
        state["transfer_bytes_per_second"] = state["bytes_read"] / transfer_time if transfer_time > 0 else None
        state["success"] = True
    except Exception as error:
        state["elapsed_s"] = time.monotonic() - started
        state["error"] = clean_error(error)
        if isinstance(error, urllib.error.HTTPError):
            state.update(http_response_received=True, http_status=error.code)
            error.close()
    finally:
        connection.send(("final", state))
        connection.close()


def run_bounded(source, count, seconds):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    # The parent bounds DNS, redirects and all reads together. Do not silently
    # impose a shorter socket timeout than the caller's configured budget.
    process = context.Process(target=probe_worker, args=(sender, source, count, seconds))
    state = initial_state(source, count)
    start = time.monotonic()
    process.start()
    sender.close()
    final_received = False
    while time.monotonic() - start < seconds:
        remaining = seconds - (time.monotonic() - start)
        if receiver.poll(min(0.1, max(0, remaining))):
            try:
                kind, state = receiver.recv()
            except EOFError:
                break
            if kind == "final":
                final_received = True
                break
        elif not process.is_alive():
            break
    if not final_received:
        if process.is_alive():
            process.terminate()
        state.update(success=False, elapsed_s=time.monotonic() - start,
                     error={"type": "WallClockTimeoutOrWorkerExit", "message": "Probe did not finish within its bounded worker lifetime"})
    process.join(timeout=0.3)
    if process.is_alive():
        process.kill()
        process.join(timeout=0.3)
    receiver.close()
    state.update(timeout_seconds=seconds, socket_timeout_seconds=seconds)
    return describe_outcome(state)


def choose_sources(results, sources):
    selected = {}
    by_id = {source["id"]: source for source in sources}
    for group in sorted({source["group"] for source in sources}):
        successful = [result for result in results if result["group"] == group and result["success"]]
        hashes = {result["sample_sha256"] for result in successful}
        if len(hashes) > 1:
            official = next((row for row in successful if row["source_kind"] == "official"), None)
            for row in successful:
                if official is None or row["sample_sha256"] != official["sample_sha256"]:
                    row["success"] = False
                    row["error"] = {"type": "SampleMismatch", "message": "Successful channels returned different bytes for the identical requested range"}
                    describe_outcome(row)
            successful = [row for row in successful if row["success"]]
        if not successful:
            selected[group] = None
            continue
        winner = max(successful, key=lambda row: row["bytes_per_second"])
        source = by_id[winner["source_id"]]
        selected[group] = {"source_id": source["id"], "download_url": source["url"],
                           "source_kind": source["kind"], "final_domain": winner["final_domain"],
                           "bytes_per_second": winner["bytes_per_second"],
                           "sha256_required_for_full_download": ARTIFACTS[group]["sha256"],
                           "size_bytes_required_for_full_download": ARTIFACTS[group]["size_bytes"],
                           "selection_rule": "highest end-to-end throughput among complete equal-sized valid samples"}
        for field in ("index_url", "endpoint"):
            if field in source:
                selected[group][field] = source[field]
    return selected


def gpu_inventory():
    executable = shutil.which("nvidia-smi")
    if not executable:
        raise RuntimeError("Run the real probe on the GPU instance; nvidia-smi is unavailable. Use --self-test for local functional checks.")
    result = subprocess.run([executable, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=8)
    if result.returncode or not result.stdout.strip():
        raise RuntimeError("A visible NVIDIA GPU is required for target-host measurements")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def self_test():
    # Offline functional checks only: no network requests or fabricated timings.
    assert redact_url("https://user:secret@files.pythonhosted.org/a?token=hidden#x") == "https://files.pythonhosted.org/a?REDACTED"
    for bad in ("http://pypi.org/a", "https://user:secret@pypi.org/a", "https://127.0.0.1/a", "https://unknown.example/a"):
        try:
            validate_url(bad, "pypi")
        except ValueError:
            pass
        else:
            raise AssertionError("Unsafe URL accepted")
    validate_response(206, {"Content-Range": "bytes 0-65535/21308444", "Content-Length": "65536"}, 65536, 21308444)
    for status, headers in ((200, {}), (206, {"Content-Range": "bytes 1-65536/21308444"})):
        try:
            validate_response(status, headers, 65536, 21308444)
        except ValueError:
            pass
        else:
            raise AssertionError("Unbounded or wrong range accepted")
    header = b'{"__metadata__": {}}'
    assert validate_prefix(len(header).to_bytes(8, "little") + header, ARTIFACTS["hf_model"])["complete_header_json_parsed"]
    try:
        validate_prefix(b"PK\x03\x04" + b"\xff" * 60, ARTIFACTS["hf_model"])
    except ValueError:
        pass
    else:
        raise AssertionError("ZIP was accepted as safetensors")
    source = SOURCES[:3]
    results = []
    for index, row in enumerate(source):
        result = initial_state(row, 65536)
        result.update(success=True, sample_sha256="same" if index != 2 else "wrong",
                      bytes_per_second=index + 1, final_domain=urllib.parse.urlsplit(row["url"]).hostname)
        results.append(result)
    chosen = choose_sources(results, source)
    assert chosen["pypi"]["source_id"] == "pypi_tuna"
    assert results[2]["error"]["type"] == "SampleMismatch"
    assert group_budget("hf_model", 2000000, 12) == {"sample_bytes": 262144, "timeout_seconds": 30}
    assert group_budget("hf", 2000000, 12) == {"sample_bytes": 2000000, "timeout_seconds": 12}
    assert group_budget("hf_model", 2000000, 12, 65536, 60) == {"sample_bytes": 65536, "timeout_seconds": 60}
    model_sources = [row for row in SOURCES if row["group"] == "hf_model"]
    partial = initial_state(model_sources[0], 262144)
    partial.update(bytes_read=65536, http_response_received=True, range_validated=True)
    assert describe_outcome(partial)["probe_outcome"] == "reachable_partial_sample"
    assert partial["bytes_per_second"] is None
    complete = initial_state(model_sources[1], 262144)
    complete.update(success=True, bytes_read=262144, sample_sha256="test-only",
                    bytes_per_second=1, final_domain="hf-mirror.com")
    assert describe_outcome(complete)["probe_outcome"] == "complete_valid_sample"
    # A slow complete sample remains eligible; a partial one has no ranking.
    assert choose_sources([partial, complete], model_sources)["hf_model"]["source_id"] == model_sources[1]["id"]
    print(json.dumps({"self_test": "passed", "network_requests": 0, "speed_measurements": 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON evidence file on persistent storage")
    parser.add_argument("--groups", nargs="+", choices=sorted(ARTIFACTS), default=["pypi"])
    parser.add_argument("--include-hf-mirror", action="store_true", help="Opt in to the public third-party HF-Mirror endpoint; no tokens")
    parser.add_argument("--sample-bytes", type=int, default=DEFAULT_SAMPLE_BYTES, help="PyPI/data sample bytes per channel, 65536..4000000 (default: 2000000)")
    parser.add_argument("--timeout-seconds", type=float, default=12, help="PyPI/data per-channel wall-clock and socket limit, 1..60 seconds (default: 12)")
    parser.add_argument("--model-sample-bytes", type=int, default=DEFAULT_MODEL_SAMPLE_BYTES, help="hf_model sample bytes, identical for all model channels (default: 262144)")
    parser.add_argument("--model-timeout-seconds", type=float, default=DEFAULT_MODEL_TIMEOUT_SECONDS, help="hf_model per-channel wall-clock and socket limit, 1..60 seconds (default: 30)")
    parser.add_argument("--label", default="target-gpu", help="Optional non-secret region/run label; no hostname or IP is collected")
    parser.add_argument("--list-sources", action="store_true", help="Print pinned source metadata without accessing the network")
    parser.add_argument("--self-test", action="store_true", help="Offline local functional checks; no GPU or network")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if (not all(65536 <= count <= MAX_BODY_BYTES for count in (args.sample_bytes, args.model_sample_bytes))
            or not all(1 <= seconds <= 60 for seconds in (args.timeout_seconds, args.model_timeout_seconds))):
        parser.error("Sample must be 65536..4000000 bytes and timeout 1..60 seconds")
    if args.include_hf_mirror and not {"hf", "hf_model"}.intersection(args.groups):
        parser.error("--include-hf-mirror requires an hf or hf_model group")
    sources = [source for source in SOURCES if source["group"] in args.groups and (not source.get("opt_in") or args.include_hf_mirror)]
    budgets = {group: group_budget(group, args.sample_bytes, args.timeout_seconds,
                                  args.model_sample_bytes, args.model_timeout_seconds) for group in args.groups}
    if args.list_sources:
        print(json.dumps({"artifacts": {key: ARTIFACTS[key] for key in args.groups}, "sources": sources,
                          "sampling_by_group": budgets}, ensure_ascii=False, indent=2))
        return 0
    if args.output is None:
        parser.error("--output is required for an actual GPU-host probe")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Output already exists; preserve previous evidence and choose a new filename")
    try:
        devices = gpu_inventory()
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        print(json.dumps({"error": clean_error(error), "network_requests": 0}), file=sys.stderr)
        return 2
    report = {"schema_version": 1, "created_at_utc": utc_now(), "label": args.label,
              "execution_context": "target_gpu_host", "gpu_devices": devices,
              "python_version": platform.python_version(), "machine_architecture": platform.machine(),
              "sample_bytes_per_source": args.sample_bytes, "maximum_body_bytes_per_source": MAX_BODY_BYTES,
              "timeout_seconds_per_source": args.timeout_seconds,
              "sampling_by_group": budgets,
              "credentials_used": False, "environment_proxy_settings_used": False,
              "artifacts": {key: ARTIFACTS[key] for key in args.groups}, "sources": sources, "results": [],
              "limitations": ["Small-prefix throughput is an estimate for this host and time, not a sustained large-file benchmark.",
                              "HTTP byte ranges and equal complete sample lengths are required; unsupported or incomplete channels are excluded.",
                              "An incomplete sample can demonstrate reachability without qualifying for throughput ranking; it does not prove a source cannot download.",
                              "PyPI/data legacy scalar budgets are overridden for hf_model by sampling_by_group; compare speeds only within the same group.",
                              "A successful speed probe does not verify the complete artifact. Full download must match the pinned size and SHA256.",
                              "PyPI, PyTorch CUDA wheels, GitHub releases and Hugging Face are separate download routes; do not transfer rankings between them.",
                              "HTTPS redirects outside reviewed provider domains fail closed and require source review."]}
    for source in sources:
        budget = budgets[source["group"]]
        result = run_bounded(source, budget["sample_bytes"], budget["timeout_seconds"])
        report["results"].append(result)
        print(json.dumps({key: result[key] for key in ("source_id", "success", "probe_outcome", "bytes_read", "ttfb_s", "bytes_per_second", "final_domain", "error")}, ensure_ascii=False), flush=True)
    report["selected"] = choose_sources(report["results"], sources)
    report["finished_at_utc"] = utc_now()
    report["status"] = "selected" if all(report["selected"].values()) else "some_groups_have_no_eligible_source"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    if temporary.is_symlink():
        raise ValueError("Refusing a symlink at the report temporary path")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"status": report["status"], "output": str(args.output), "selected": report["selected"]}, ensure_ascii=False))
    return 0 if report["status"] == "selected" else 1


if __name__ == "__main__":
    sys.exit(main())
