#!/usr/bin/env python3
"""Small, read-only DNS/HTTPS diagnostics. Python 3.8+, no pip or GPU required."""
import argparse
import collections
import datetime
import ipaddress
import json
import multiprocessing
import os
from pathlib import Path
import platform
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


UV_PATH = "packages/fa/8a/235e90024d54aa62a5a4f0afe05ae2be3d039ecb90e3cc0048e50bb14b8d/uv-0.9.4-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
MODEL_PATH = "qcf568/DefakerOne2/resolve/00111bb17f534a42fa66ccd07bb82390a0019174/preview/model.safetensors"
TARGETS = [
    {"id": "pypi_metadata", "url": "https://pypi.org/pypi/uv/0.9.4/json", "kind": "official_metadata"},
    {"id": "pythonhosted_wheel", "url": "https://files.pythonhosted.org/" + UV_PATH, "kind": "official_file"},
    {"id": "tuna_wheel", "url": "https://pypi.tuna.tsinghua.edu.cn/" + UV_PATH, "kind": "university_mirror"},
    {"id": "ustc_wheel", "url": "https://mirrors.ustc.edu.cn/pypi/" + UV_PATH, "kind": "university_mirror"},
    {"id": "hf_model", "url": "https://huggingface.co/" + MODEL_PATH, "kind": "official_file"},
    {"id": "hf_mirror_model", "url": "https://hf-mirror.com/" + MODEL_PATH, "kind": "third_party_public_mirror"},
    {"id": "github_official_repo", "url": "https://github.com/matpool/matools", "kind": "official_repository_page"},
    {"id": "google_drive_model_page", "url": "https://drive.google.com/file/d/1XKOlVLgFK--dlTNC71O0pHcuhwmx0_Z6/view", "kind": "author_linked_public_model_page"},
]
ALLOWED = ("pypi.org", "pythonhosted.org", "tsinghua.edu.cn", "ustc.edu.cn", "sjtu.edu.cn",
           "huggingface.co", "hf.co", "hf-mirror.com", "amazonaws.com", "cloudfront.net",
           "github.com", "githubusercontent.com", "githubassets.com", "google.com", "googleusercontent.com", "gstatic.com")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def safe_url(url):
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    return urllib.parse.urlunsplit((parsed.scheme, host, parsed.path, "REDACTED" if parsed.query else "", ""))


def validate_public_url(url):
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or parsed.username is not None or parsed.password is not None or parsed.port not in (None, 443):
        raise ValueError("Redirect is not normal public HTTPS")
    if not any(host == domain or host.endswith("." + domain) for domain in ALLOWED):
        raise ValueError("Redirect domain requires review")


def proxy_summary(environment):
    result = {}
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy", "NO_PROXY", "no_proxy"):
        value = environment.get(key, "")
        item = {"present": key in environment, "configured": bool(value)}
        if value and key.lower() != "no_proxy":
            try:
                parsed = urllib.parse.urlsplit(value if "://" in value else "//" + value)
                host = parsed.hostname
                if not host or host.startswith(("hf_", "sk-")):
                    raise ValueError("invalid proxy host")
                item.update(host=host, port=parsed.port, credentials_present=parsed.username is not None or parsed.password is not None)
            except ValueError:
                item["parse_error"] = True
        # NO_PROXY may contain private internal domain lists; report presence only.
        result[key] = item
    return result


def system_summary():
    nameservers = []
    path = Path("/etc/resolv.conf")
    try:
        for line in path.read_text(errors="replace")[:65536].splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[0] == "nameserver":
                try:
                    ipaddress.ip_address(fields[1])
                except ValueError:
                    continue
                nameservers.append(fields[1])
    except OSError:
        pass
    info = {"utc_time": now(), "python_version": platform.python_version(),
            "openssl_version": ssl.OPENSSL_VERSION, "has_sni": ssl.HAS_SNI,
            "proxy_environment": proxy_summary(os.environ), "resolv_nameservers": nameservers}
    try:
        info["ca_store"] = ssl.create_default_context().cert_store_stats()
    except Exception as error:
        info["ca_store_error_type"] = type(error).__name__
    info["certificate_environment_present"] = {key: key in os.environ for key in
        ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")}
    return info


def classify_error(error):
    if isinstance(error, urllib.error.URLError):
        error = error.reason
    category = "error"
    if isinstance(error, socket.gaierror):
        category = "dns"
    elif isinstance(error, (TimeoutError, socket.timeout)):
        category = "timeout"
    elif isinstance(error, ssl.SSLError):
        category = "tls"
    elif isinstance(error, (ConnectionError, OSError)):
        category = "connect"
    elif isinstance(error, ValueError):
        category = "redirect_or_protocol"
    result = {"category": category, "error_type": type(error).__name__}
    if isinstance(error, ssl.SSLCertVerificationError):
        result.update(verify_code=error.verify_code, verify_message=error.verify_message[:160])
    elif isinstance(error, OSError):
        result["errno"] = error.errno
    # Raw exception strings can contain proxy credentials or signed URLs.
    return result


def request_for(url, limit):
    return urllib.request.Request(url, method="GET", headers={
        "User-Agent": "ai-video-detection-network-diagnosis/1.0", "Accept-Encoding": "identity",
        "Range": "bytes=0-{}".format(limit - 1)})


class DiagnosticRedirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, state, limit):
        self.state, self.limit = state, limit

    def http_error_302(self, request, response, code, message, headers):
        location = headers.get("Location") or headers.get("URI")
        response.close()  # Never drain an arbitrary redirect body.
        if not location:
            raise ValueError("Redirect has no location")
        destination = urllib.parse.urljoin(request.full_url, location)
        self.state.update(http_response_received=True, http_status=code)
        self.state["redirects"].append({"status": code, "from": safe_url(request.full_url), "to": safe_url(destination)})
        if len(self.state["redirects"]) > 5:
            raise ValueError("Redirect limit reached")
        validate_public_url(destination)
        return self.parent.open(request_for(destination, self.limit), timeout=request.timeout)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def dns_worker(connection, target, limit, timeout):
    started = time.monotonic()
    result = {"id": target["id"], "hostname": target["hostname"], "stage": "dns", "success": False}
    try:
        records = socket.getaddrinfo(target["hostname"], 443, type=socket.SOCK_STREAM)
        addresses = sorted({record[4][0] for record in records})[:16]
        result.update(success=True, category="dns", addresses=addresses,
                      private_address_returned=any(ipaddress.ip_address(address).is_private for address in addresses))
    except Exception as error:
        result.update(classify_error(error))
    result["elapsed_s"] = time.monotonic() - started
    connection.send(result)
    connection.close()


def https_worker(connection, target, limit, timeout):
    started = time.monotonic()
    result = {"id": target["id"], "stage": "https", "url": safe_url(target["url"]),
              "success": False, "http_response_received": False, "http_status": None,
              "bytes_read": 0, "redirects": [], "range_requested": True,
              "range_request_honored": None, "tls_validation_required": True}
    try:
        validate_public_url(target["url"])
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()), DiagnosticRedirects(result, limit))
        try:
            response = opener.open(request_for(target["url"], limit), timeout=timeout)
        except urllib.error.HTTPError as error:
            response = error  # An HTTP 403/429 is a response, not "no Internet".
        with response:
            status = response.code
            result.update(category="http", http_response_received=True, http_status=status,
                          success=200 <= status < 400, final_url=safe_url(response.geturl()),
                          final_domain=urllib.parse.urlsplit(response.geturl()).hostname,
                          tls_verified=True, headers_received_s=time.monotonic() - started,
                          content_type=response.headers.get("Content-Type", "")[:120],
                          content_length=response.headers.get("Content-Length"),
                          content_range=response.headers.get("Content-Range"),
                          server_date=response.headers.get("Date", "")[:100])
            if status == 206:
                result["range_request_honored"] = str(result["content_range"] or "").startswith("bytes 0-")
            elif status == 200:
                result["range_request_honored"] = False
                result["range_note"] = "HTTP 200 is reachable; this request was not partial content. Complete-download capability is not disproved."
            connection.send(result)
            reader = getattr(response, "read1", response.read)
            while result["bytes_read"] < limit:
                block = reader(min(16384, limit - result["bytes_read"]))
                if not block:
                    break
                result["bytes_read"] += len(block)
                connection.send(result)
            result["stopped_at_body_limit"] = result["bytes_read"] == limit
    except Exception as error:
        result.update(success=False, **classify_error(error))
    result["elapsed_s"] = time.monotonic() - started
    result["done"] = True
    connection.send(result)
    connection.close()


def run_parallel(targets, worker, stage, per_job_timeout, concurrency, body_limit, deadline):
    context = multiprocessing.get_context("spawn")
    pending = collections.deque(targets)
    active, finished = {}, []
    while (pending or active) and time.monotonic() < deadline:
        while pending and len(active) < concurrency:
            target = pending.popleft()
            reader, writer = context.Pipe(duplex=False)
            process = context.Process(target=worker, args=(writer, target, body_limit, per_job_timeout))
            process.start(); writer.close()
            active[target["id"]] = {"process": process, "pipe": reader, "start": time.monotonic(),
                                    "result": {"id": target["id"], "stage": stage, "success": False}}
        for key, job in list(active.items()):
            done = False
            while job["pipe"].poll():
                try:
                    job["result"] = job["pipe"].recv()
                except EOFError:
                    done = True; break
                if stage == "dns" or job["result"].get("done"):
                    done = True; break
            elapsed = time.monotonic() - job["start"]
            if not done and elapsed >= per_job_timeout:
                job["result"].update(success=False, category="timeout", error_type="IndependentWallClockTimeout", elapsed_s=elapsed)
                done = True
            if not done and not job["process"].is_alive():
                job["result"].update(success=False, category="worker_exit", error_type="WorkerExitedWithoutFinalResult")
                done = True
            if done:
                stop_job(job)
                finished.append(job["result"])
                print(json.dumps(job["result"], ensure_ascii=False), flush=True)
                del active[key]
        time.sleep(0.02)
    for job in active.values():
        stop_job(job)
        job["result"].update(success=False, category="total_timeout", error_type="TotalDiagnosisBudgetReached")
        finished.append(job["result"])
    for target in pending:
        finished.append({"id": target["id"], "stage": stage, "success": False, "category": "not_started_total_timeout"})
    return finished


def stop_job(job):
    if job["process"].is_alive():
        job["process"].terminate()
    job["process"].join(timeout=0.1)
    if job["process"].is_alive():
        job["process"].kill(); job["process"].join(timeout=0.1)
    job["pipe"].close()


def self_test():
    summary = proxy_summary({"HTTPS_PROXY": "http://user:very-secret@proxy.example:8080/path?token=hidden", "NO_PROXY": "private.internal"})
    serialized = json.dumps(summary)
    assert summary["HTTPS_PROXY"]["host"] == "proxy.example" and summary["HTTPS_PROXY"]["port"] == 8080
    assert all(secret not in serialized for secret in ("very-secret", "hidden", "private.internal"))
    assert safe_url("https://user:pass@huggingface.co/a?token=secret") == "https://huggingface.co/a?REDACTED"
    assert classify_error(socket.gaierror(-2, "test"))["category"] == "dns"
    assert classify_error(socket.timeout())["category"] == "timeout"
    assert classify_error(ssl.SSLError("test"))["category"] == "tls"
    print(json.dumps({"self_test": "passed", "network_requests": 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--label", default="matpool-network-diagnosis")
    parser.add_argument("--dns-timeout", type=float, default=4)
    parser.add_argument("--https-timeout", type=float, default=12)
    parser.add_argument("--total-timeout", type=float, default=90)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-bytes", type=int, default=65536)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(); return 0
    if not args.output or not 1 <= args.workers <= 4 or not 1 <= args.max_bytes <= 262144:
        parser.error("Require --output, workers 1..4 and max-bytes 1..262144")
    if not 1 <= args.dns_timeout <= 15 or not 1 <= args.https_timeout <= 30 or not 10 <= args.total_timeout <= 110:
        parser.error("DNS timeout 1..15, HTTPS timeout 1..30, total timeout 10..110 seconds")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output filename; existing evidence is preserved")
    started = time.monotonic()
    deadline = started + args.total_timeout
    report = {"schema_version": 1, "created_at_utc": now(), "label": args.label,
              "request_mode": "direct_https_no_credentials", "network_configuration_changed": False,
              "proxy_environment_used_for_requests": False, "private_system_information_sent_to_endpoints": False,
              "system": system_summary(), "targets": TARGETS,
              "limits": {"dns_timeout_s": args.dns_timeout, "https_timeout_s": args.https_timeout,
                         "total_timeout_s": args.total_timeout, "workers": args.workers, "body_bytes_per_request": args.max_bytes},
              "notes": ["HTTP 403/429 proves an HTTP response was received; it does not mean the host has no Internet.",
                        "HTTP 200 is recorded as reachable even when Range is ignored; only a bounded body prefix is read.",
                        "A page/prefix response does not prove a complete model download, repository clone or sustained throughput.",
                        "DNS and HTTPS are independently bounded; HTTPS may resolve again and see different transient results.",
                        "Proxy settings are reported with credentials removed but are not used, changed or tested by these direct probes."]}
    hosts = sorted({urllib.parse.urlsplit(target["url"]).hostname for target in TARGETS})
    report["dns"] = run_parallel([{"id": host, "hostname": host} for host in hosts], dns_worker, "dns", args.dns_timeout, args.workers, args.max_bytes, deadline)
    report["https"] = run_parallel(TARGETS, https_worker, "https", args.https_timeout, args.workers, args.max_bytes, deadline)
    report["elapsed_s"] = time.monotonic() - started
    report["finished_at_utc"] = now()
    incomplete = any(row.get("category") in ("total_timeout", "not_started_total_timeout") for row in report["dns"] + report["https"])
    report["status"] = "partial_total_timeout" if incomplete else "diagnosis_complete"
    report["summary"] = {"dns_success_count": sum(bool(row.get("success")) for row in report["dns"]),
                         "http_response_count": sum(bool(row.get("http_response_received")) for row in report["https"]),
                         "http_status_counts": dict(collections.Counter(str(row["http_status"]) for row in report["https"] if row.get("http_status") is not None))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    if temporary.is_symlink():
        raise ValueError("Refusing a symlink at the report temporary path")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"status": report["status"], "output": str(args.output), "summary": report["summary"]}, ensure_ascii=False))
    return 1 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
