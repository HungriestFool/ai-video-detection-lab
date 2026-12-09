#!/usr/bin/env python3
"""Run the project and accept one owner-staged repair without losing the GPU runtime.

This uses the existing private project mount. It opens no network listener and
does not collect credentials. The repair is installed only after both initial
jobs have ended, so files cannot change underneath a running model process.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import zipfile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--repair-wait-seconds", type=int, default=2700)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", args.submission):
        raise SystemExit("Invalid submission")
    if not 0 <= args.repair_wait_seconds <= 3600:
        raise SystemExit("Repair wait must be between 0 and 3600 seconds")
    storage = args.storage.resolve(strict=True)
    if not str(storage).startswith("/mnt/"):
        raise SystemExit("Use the existing /mnt project")
    source = args.source.resolve(strict=True)
    runtime = Path("/root/ai-video-modelscope-runtime") / args.submission
    project = runtime / "project"
    session = storage / f"session-{args.submission}"
    session.mkdir(exist_ok=False)
    env = os.environ.copy()
    env.update(AIV_MS_SUBMISSION_ID=args.submission,
               AIV_MS_PYTHON="/root/miniconda3/envs/myconda/bin/python")

    def state(stage: str, **extra: object) -> None:
        item = {"submission": args.submission, "stage": stage,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(), **extra}
        tmp = session / "status.json.tmp"
        tmp.write_text(json.dumps(item, indent=2) + "\n")
        tmp.replace(session / "status.json")
        with (session / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(item) + "\n")
        print(json.dumps(item), flush=True)

    def run(stage: str, argv: list[str], timeout: int, cwd: Path) -> int:
        state(stage, state="running")
        with (session / f"{stage}.log").open("a") as log:
            try:
                result = subprocess.run(argv, cwd=cwd, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=timeout)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
        state(stage, state="finished", exit_code=code)
        return code

    first_code = run("modelscope_baseline", ["bash", str(source / "scripts/run_modelscope_baseline.sh"),
                     str(storage)], 7260, source)
    compare_code = None
    if (project / "scripts/continue_comparison.sh").is_file():
        compare_code = run("comparison", ["bash", str(project / "scripts/continue_comparison.sh"),
                           str(storage), args.submission], 7260, project)

    ready_path = storage / f"repair-{args.submission}.ready.json"
    stop_path = storage / f"finish-{args.submission}.json"
    deadline = time.monotonic() + args.repair_wait_seconds
    last_heartbeat = 0.0
    repair_code = None
    while time.monotonic() < deadline:
        if stop_path.is_file():
            stop = json.loads(stop_path.read_text())
            if stop.get("submission") == args.submission and stop.get("finish") is True:
                state("owner_requested_finish", first_exit_code=first_code, comparison_exit_code=compare_code)
                break
        if ready_path.is_file():
            ready = json.loads(ready_path.read_text())
            filename = ready.get("file", "")
            if ready.get("submission") != args.submission or not re.fullmatch(r"[A-Za-z0-9_.-]+\.zip", filename):
                raise SystemExit("Repair receipt does not match this session")
            archive = storage / filename
            if archive.stat().st_size > 5_000_000:
                raise SystemExit("Repair source package exceeds limit")
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            if digest != ready.get("sha256"):
                raise SystemExit("Repair checksum mismatch")
            with zipfile.ZipFile(archive) as package:
                names = package.namelist()
                if len(names) != len(set(names)) or "scripts/recover_modelscope_runtime.sh" not in names:
                    raise SystemExit("Repair entrypoint missing or duplicate archive paths")
                if sum(info.file_size for info in package.infolist()) > 20_000_000:
                    raise SystemExit("Expanded repair package exceeds limit")
                for info in package.infolist():
                    relative = Path(info.filename)
                    if relative.is_absolute() or ".." in relative.parts or relative.parts[0] not in {"scripts", "src", "configs"}:
                        raise SystemExit("Unexpected repair path")
                    if info.is_dir() or ((info.external_attr >> 16) & 0o170000) == 0o120000:
                        raise SystemExit("Repair must contain ordinary files")
                    target = project / relative
                    if target.resolve() != target:
                        raise SystemExit("Repair target contains a symlink")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(package.read(info))
            state("repair_verified", source_sha256=digest)
            repair_code = run("repair", ["bash", str(project / "scripts/recover_modelscope_runtime.sh"),
                              str(storage), args.submission], 7260, project)
            break
        if time.monotonic() - last_heartbeat >= 60:
            state("awaiting_optional_repair", remaining_seconds=int(deadline - time.monotonic()),
                  first_exit_code=first_code, comparison_exit_code=compare_code,
                  note="Owner-staged project repair only; no network listener. Release instance after review.")
            last_heartbeat = time.monotonic()
        time.sleep(5)
    success = (compare_code == 0) or (repair_code == 0)
    state("session_finished", first_exit_code=first_code, comparison_exit_code=compare_code,
          repair_exit_code=repair_code, release_required=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
