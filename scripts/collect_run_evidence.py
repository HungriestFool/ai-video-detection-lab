#!/usr/bin/env python3
"""Collect an explicitly selected run's existing evidence without changing it.

Offline only: no subprocesses, network access, credentials, model/video reads,
job launches, or cloud lifecycle operations. Works on a mounted project or a
manually downloaded copy. The archive is a snapshot, not proof of completion.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import zipfile


MAX_FILE = 64 * 1024 * 1024
MAX_TOTAL = 128 * 1024 * 1024
SECRET = re.compile(
    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:hf_|ghp_|github_pat_)[A-Za-z0-9_]{16,}"
    rb"|(?:[?&]|%26)(?:token|access_token|x-amz-signature|x-goog-signature|sig)="
    rb"|[\"'](?:authorization|access_token|refresh_token|password|signed_url|download_url)[\"']\s*:\s*[\"'][^\"']+",
    re.IGNORECASE,
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def allowlist(submission, run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", submission):
        raise ValueError("Invalid submission identifier")
    if not re.fullmatch(r"r[1-9][0-9]*", run_id):
        raise ValueError("Invalid run identifier")
    bootstrap = f"resume-bootstrap-{run_id}"
    expanded = f"expanded-{submission}-{run_id}"
    paths = [f"resume-{run_id}-launch-result.json", "film-tail-library.verified.json",
             "native-sharded.verified.json"]
    paths += [f"{bootstrap}/{name}" for name in (
        "status.json", "events.jsonl", "film-tail-stage.json", "image-runtime.json",
        "python-probe-attempts.json", "python-probe-failures.json", "source-receipt.json",
        "defaker-restored.json", "native-restored.json", "ready.json",
    )]
    paths += [f"{expanded}/{name}" for name in (
        "status.json", "events.jsonl", "manifest.jsonl", "manifest.receipt.json",
        "continuation-source.json", "defaker-verified.json", "native-warm-verified.json",
        "defaker300/status.json", "defaker300/defakerone2.jsonl",
        "native300/status.json", "native300/native_scale.jsonl",
        "evaluation/results.json", "evaluation/report.md",
        "recheck-defaker/run.json", "recheck-defaker/selection.json",
        "recheck-defaker/selected_manifest.jsonl", "recheck-defaker/windows.jsonl",
        "recheck-defaker/samples.jsonl", "recheck-defaker/summary.json",
        "recheck-native/run.json", "recheck-native/selected-manifest.jsonl",
        "recheck-native/windows.jsonl", "recheck-native/clips.jsonl",
        "recheck-native/aggregate.json", "recheck-native/report.md",
    )]
    return paths


def file_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def read_regular(root_fd, relative):
    """Open beneath an already opened root, rejecting links at every component."""
    parts = Path(relative).parts
    if not parts or Path(relative).is_absolute() or any(p in (".", "..") for p in parts):
        raise ValueError("Invalid relative evidence path")
    current = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            os.close(current)
            current = child
        descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=current)
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Evidence input is not a regular file")
            if before.st_size > MAX_FILE:
                raise ValueError("Evidence file exceeds the 64 MiB limit")
            content = stream.read(MAX_FILE + 1)
            after = os.fstat(stream.fileno())
        if len(content) > MAX_FILE:
            raise ValueError("Evidence file grew beyond the 64 MiB limit")
        # Atomic replacement during a read is also a changed live snapshot.
        try:
            current_info = os.stat(parts[-1], dir_fd=current, follow_symlinks=False)
            stable = file_identity(before) == file_identity(after) == file_identity(current_info)
        except FileNotFoundError:
            stable = False
        record = {"size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                  "source_size_before": before.st_size, "source_size_after": after.st_size,
                  "source_mtime_ns_before": before.st_mtime_ns,
                  "source_mtime_ns_after": after.st_mtime_ns, "stable_during_read": stable}
        return content, record
    finally:
        os.close(current)


def collect(source_root, output, submission, run_id):
    paths = allowlist(submission, run_id)
    root = Path(os.path.abspath(source_root))
    if root.resolve(strict=True) != root:
        raise ValueError("Source root must not contain symbolic links")
    output = Path(os.path.abspath(output))
    if output.is_relative_to(root):
        raise ValueError("Evidence output must be outside the source root")
    if output.parent.resolve(strict=True) != output.parent:
        raise ValueError("Output parent must be an existing directory without symbolic links")
    receipt = {"schema_version": 1, "submission": submission, "run_id": run_id,
               "started_at_utc": utc(), "snapshot_only": True,
               "remote_job_state_inferred": False,
               "source_files_modified": False, "network_used": False,
               "included": [], "missing": [], "excluded": []}
    total = 0
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # Exclusive creation prevents replacing a previous evidence bundle.
        with output.open("xb") as target:
            with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for relative in paths:
                    try:
                        content, record = read_regular(root_fd, relative)
                        if SECRET.search(content):
                            raise ValueError("Potential credential or signed transfer content; not copied")
                        if total + len(content) > MAX_TOTAL:
                            raise ValueError("Total evidence exceeds the 128 MiB limit")
                    except FileNotFoundError:
                        receipt["missing"].append(relative)
                        continue
                    except (OSError, ValueError) as exc:
                        # No input contents or exception bodies enter the receipt.
                        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                        receipt["excluded"].append({"path": relative, "reason": reason})
                        continue
                    archive.writestr(relative, content)
                    total += len(content)
                    receipt["included"].append({"path": relative, **record})
                receipt.update(finished_at_utc=utc(), n_included=len(receipt["included"]),
                               n_missing=len(receipt["missing"]), n_excluded=len(receipt["excluded"]),
                               copied_bytes=total,
                               all_copied_files_stable=all(r["stable_during_read"] for r in receipt["included"]))
                archive.writestr("COLLECTION.json", json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    finally:
        os.close(root_fd)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--submission", default="20261209-ms-03")
    parser.add_argument("--run-id", default="r4")
    args = parser.parse_args()
    result = collect(args.source_root, args.output, args.submission, args.run_id)
    print(json.dumps({k: result[k] for k in (
        "run_id", "n_included", "n_missing", "n_excluded", "copied_bytes", "snapshot_only",
        "all_copied_files_stable")}, ensure_ascii=False))
    return 0 if result["n_included"] and not result["n_excluded"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
