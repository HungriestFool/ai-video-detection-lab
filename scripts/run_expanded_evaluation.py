#!/usr/bin/env python3
"""Run 300 fixed videos with two models, then separate full-coverage error analyses.

Uses the existing private /mnt project, local environments and official weights.
No network listener, credential access, environment recreation or new rental.
The source package is accepted by the existing one-shot owner repair mechanism.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class ExpandedRun:
    def __init__(self, storage, submission):
        self.storage, self.submission = storage, submission
        self.runtime = Path("/root/ai-video-modelscope-runtime") / submission
        self.project = self.runtime / "project"
        self.folder = storage / f"expanded-{submission}-r1"
        self.folder.mkdir(exist_ok=False)
        (self.folder / "logs").mkdir()
        self.image_python = Path("/root/miniconda3/envs/myconda/bin/python")
        self.defaker_python = self.runtime / "venvs/defakerone2/bin/python"
        self.native_python = self.runtime / "venvs/native-scale-comparison/bin/python"
        self.data = storage / "artifacts/data"
        self.manifest = self.folder / "manifest.jsonl"
        self.codes = {}
        self.child = None
        self.native_index_sha256 = None
        self.native_shard_attempted = False
        self.started = time.monotonic()
        self.deadline = self.started + 7050
        self.stage_name = "initializing"
        self.env = os.environ.copy()
        self.env.update(PYTHONUNBUFFERED="1", HF_HUB_DISABLE_TELEMETRY="1")
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            self.env.pop(name, None)
        self.status("running", plan={
            "unique_videos": 300, "baseline_predictions": 600,
            "per_dataset": {"genbuster-mini": {"real": 50, "ai": 50},
                            "vif-cot": {"real": 50, "ai": 50},
                            "filmbench": {"real": 0, "ai": 100}},
            "finetuning": False, "rechecks_separate_from_baseline": True,
            "recheck_protocol": "overlapping_original_frame_windows_not_single_whole_video_forward",
        })

    def counts(self):
        result = {}
        for model, filename in (("defakerone2", "defaker300/defakerone2.jsonl"),
                                ("native_scale", "native300/native_scale.jsonl")):
            path = self.folder / filename
            rows = []
            if path.is_file():
                for line in path.read_text(errors="replace").splitlines():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # An in-progress final line is not a completed prediction.
            valid = sum(r.get("error") is None and type(r.get("score_fake")) in (int, float)
                        and math.isfinite(r["score_fake"]) and 0 <= r["score_fake"] <= 1
                        for r in rows)
            result[model] = {"rows": len(rows), "valid_rows_pending_evaluation": valid}
        return result

    def status(self, state, **extra):
        record = {"submission": self.submission, "run": self.folder.name,
                  "state": state, "stage": self.stage_name, "updated_at_utc": utc(),
                  "expected_baseline_predictions": 600, "stage_exit_codes": self.codes,
                  "elapsed_s": round(time.monotonic() - self.started, 1),
                  "prediction_progress": self.counts(), **extra}
        atomic_json(self.folder / "status.json", record)
        with (self.folder / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)

    def stop_child(self):
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
            try:
                self.child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL)
                self.child.wait(timeout=10)

    def run_stage(self, name, command, timeout):
        self.stage_name = name
        self.status("running")
        deadline = min(self.deadline, time.monotonic() + timeout)
        if deadline <= time.monotonic():
            self.codes[name] = 124
            self.status("running", detail="Overall execution time budget exhausted")
            return 124
        with (self.folder / "logs" / (name + ".log")).open("w") as log:
            self.child = subprocess.Popen([str(x) for x in command], cwd=self.project,
                                          env=self.env, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
            last_heartbeat = time.monotonic()
            while self.child.poll() is None:
                if time.monotonic() >= deadline:
                    self.stop_child()
                    code = 124
                    break
                if time.monotonic() - last_heartbeat >= 30:
                    self.status("running")
                    last_heartbeat = time.monotonic()
                time.sleep(2)
            else:
                code = self.child.returncode
        self.child = None
        self.codes[name] = code
        self.status("running", completed_stage=name, stage_exit_code=code)
        return code

    def verify_defaker(self):
        from fetch_defaker_weights import load_catalog_file, verify_files
        catalog = load_catalog_file(self.project / "configs/defakerone2-preview.catalog.json")
        persistent = self.storage / f"artifacts/models-ms/{self.submission}/defakerone2"
        local = self.runtime / "models/defakerone2"
        verified = verify_files(persistent, catalog)
        verify_files(local, catalog)
        atomic_json(self.folder / "defaker-verified.json", {
            "verified_at_utc": utc(), "persistent": str(persistent), "local": str(local),
            "files": len(verified), "catalog_sha256": sha256(self.project / "configs/defakerone2-preview.catalog.json")})

    def copy_verified_native(self, candidate):
        from fetch_cv_weights import VARIANTS, verify_checkpoint
        spec = VARIANTS["720p"]
        digest = verify_checkpoint(candidate, spec)
        persistent = self.storage / "artifacts/models/native_scale/Qwen2.5ViT-720p.pth"
        local = self.runtime / "models/native_scale/Qwen2.5ViT-720p.pth"
        for target in (persistent, local):
            if target.resolve() != target.absolute():
                raise ValueError("Checkpoint target cannot contain a symlink")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                verify_checkpoint(target, spec)
            elif candidate.resolve() != target.resolve():
                temporary = target.with_name(target.name + ".copying")
                with candidate.open("rb") as source, temporary.open("wb") as dest:
                    shutil.copyfileobj(source, dest, 8 * 1024 * 1024)
                    dest.flush()
                    os.fsync(dest.fileno())
                verify_checkpoint(temporary, spec)
                temporary.replace(target)
        record = {"verified_at_utc": utc(), "source": str(candidate), "persistent": str(persistent),
                  "local": str(local), "size_bytes": spec["size"], "sha256": digest,
                  "sha256_origin": "fingerprint_of_complete_official_Drive_download_not_author_signature",
                  "inference_success_required": False}
        atomic_json(persistent.with_suffix(".persistence.json"), record)
        atomic_json(self.folder / "native-verified.json", record)
        return local

    def try_native(self, include_old=False, allow_transfer=True):
        candidates = [self.storage / "artifacts/models/native_scale/Qwen2.5ViT-720p.pth"]
        if include_old:
            # This historical cancelled upload is NEVER trusted by name or size.
            # It is only reusable if a fresh complete SHA-256 verification passes.
            candidates.append(self.storage / "Qwen2.5ViT-720p.upload-cancelled.pth")
        ready = self.storage / "native-checkpoint-20261209-ms03.ready.json"
        if ready.is_file():
            receipt = json.loads(ready.read_text())
            if receipt.get("file") != "Qwen2.5ViT-720p.verified.pth" or receipt.get("sha256") != "1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d" or receipt.get("size_bytes") != 1337515374:
                raise ValueError("Unexpected checkpoint upload receipt")
            candidates.append(self.storage / receipt["file"])
        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                return self.copy_verified_native(candidate)
            except (OSError, RuntimeError, ValueError) as error:
                self.status("running", checkpoint_candidate_rejected={"file": candidate.name, "reason": str(error)})
        shard_receipt = self.storage / "native-sharded.verified.json"
        shard_ready = self.storage / "native-sharded-library.ready.json"
        if (allow_transfer and shard_ready.is_file() and not shard_receipt.is_file()
                and not self.native_shard_attempted):
            self.native_shard_attempted = True
            # This file contains opaque, authorized Library transfers. Never
            # print it or put signed transfer data in source control.
            helper = self.project / "scripts/stage_native_sharded_library.py"
            if helper.is_file():
                code = self.run_stage("native_shard_transfer", [self.image_python, helper,
                    "--storage", self.storage, "--runtime", self.runtime], 1500)
                if code:
                    self.status("running", detail="Native model transfer failed; transfer items will not be retried automatically")
            else:
                self.status("running", detail="Native transfer staging helper is unavailable")
        if shard_receipt.is_file():
            receipt = json.loads(shard_receipt.read_text())
            expected_index = "38d6f3551eeef47b3ef16756b62d6051f7d107f7d79e7386fc3e59c8a03c6d08"
            index = Path(receipt["index_path"]).absolute()
            allowed_root = self.runtime / "models/native_scale_sharded"
            if (receipt.get("index_sha256") != expected_index or
                    receipt.get("original_checkpoint_sha256") != "1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d" or
                    not index.is_relative_to(allowed_root) or index.resolve() != index or
                    sha256(index) != expected_index):
                raise ValueError("Unexpected verified Native shard receipt")
            self.native_index_sha256 = expected_index
            return index
        return None

    def prepare_native_base(self):
        source = self.project / "configs/native-base"
        target = self.runtime / "models/Qwen2.5-VL-3B-Instruct"
        target.mkdir(parents=True, exist_ok=True)
        fingerprints = {
            "config.json": "7ed3eed5be6924cc800e8a5e53fc405c1aab1aaf36bad65c33403b36c56827f5",
            "preprocessor_config.json": "f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0",
        }
        for name, digest in fingerprints.items():
            if sha256(source / name) != digest:
                raise ValueError("Pinned Native base configuration checksum mismatch")
            shutil.copyfile(source / name, target / name)
        shutil.copyfile(source / "receipt.json", target / "download_receipt.json")
        return target

    def lock_manifest(self):
        source = self.data / "manifests/expanded300.manifest.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        expected = {("genbuster-mini", 0): 50, ("genbuster-mini", 1): 50,
                    ("vif-cot", 0): 50, ("vif-cot", 1): 50, ("filmbench", 1): 100}
        if len(rows) != 300 or len({r["sample_id"] for r in rows}) != 300:
            raise ValueError("Expanded manifest must contain exactly 300 distinct sample IDs")
        if dict(Counter((r["dataset"], r["label"]) for r in rows)) != expected:
            raise ValueError("Expanded manifest does not match the authorized class balance")
        for row in rows:
            if row.get("available") is False or not Path(row["path"]).is_file():
                raise ValueError("Expanded manifest contains an unavailable video")
        shutil.copyfile(source, self.manifest)
        atomic_json(self.folder / "manifest.receipt.json", {
            "verified_at_utc": utc(), "manifest_sha256": sha256(self.manifest),
            "n_videos": 300, "real": 100, "ai": 200,
            "dataset_preparation_receipt": str(self.data / "manifests/expanded300.receipt.json"),
            "duplicate_content_hashes": {k: v for k, v in Counter(r.get("sha256") for r in rows).items() if k and v > 1},
            "test_selection_uses_model_scores": False,
        })

    def baseline(self, model, checkpoint=None, base=None):
        native = model == "native_scale"
        name = "native300" if native else "defaker300"
        command = ["bash", "scripts/run_baselines.sh", "--models", model,
                   "--manifest", self.manifest, "--outdir", self.folder / name,
                   "--python", self.image_python]
        if native:
            command += ["--native-python", self.native_python, "--native-checkpoint", checkpoint,
                        "--native-base", base, "--native-source", self.project / "third_party/native_scale"]
            if self.native_index_sha256:
                custom = self.folder / "native-sharded-config.yaml"
                prepare = [self.native_python, "-c",
                    "import sys,yaml;from pathlib import Path;"
                    "c=yaml.safe_load(Path(sys.argv[1]).read_text());"
                    "c['checkpoint']['index_sha256']=sys.argv[3];"
                    "Path(sys.argv[2]).write_text(yaml.safe_dump(c,sort_keys=False))",
                    self.project / "configs/models/native_scale.yaml", custom, self.native_index_sha256]
                if self.run_stage("native_sharded_config", prepare, 30):
                    self.codes[name] = 2
                    return 2
                command += ["--native-config", custom]
        else:
            command += ["--defaker-python", self.defaker_python,
                        "--defaker-model", self.runtime / "models/defakerone2/preview",
                        "--defaker-config", self.project / "configs/models/defakerone2_16gb.yaml"]
        return self.run_stage(name, command, 1800)

    def recheck_defaker(self):
        # CLI is kept separate so no baseline file or threshold is modified.
        return self.run_stage("defaker_fullcoverage", [self.defaker_python,
            "scripts/recheck_defaker_fullcoverage.py", "--manifest", self.manifest,
            "--predictions", self.folder / "defaker300/defakerone2.jsonl",
            "--output", self.folder / "recheck-defaker",
            "--config", "configs/models/defakerone2_16gb.yaml",
            "--model-path", self.runtime / "models/defakerone2/preview",
            "--window-frames", "32", "--stride", "16",
            "--real-controls-per-dataset", "5"], 1800)

    def recheck_native(self):
        return self.run_stage("native_fullcoverage", [self.native_python,
            "scripts/recheck_native_fullcoverage.py", "--manifest", self.manifest,
            "--baseline-predictions", self.folder / "native300/native_scale.jsonl",
            "--outdir", self.folder / "recheck-native",
            "--config", self.folder / "native300/runtime-configs/native_scale.yaml",
            "--project-root", self.project, "--stride", "4"], 1800)

    def evaluate(self):
        if not self.manifest.is_file():
            return 2
        args = []
        for model, relative in (("defakerone2", "defaker300/defakerone2.jsonl"),
                                ("native_scale", "native300/native_scale.jsonl")):
            path = self.folder / relative
            if not path.exists():
                path = self.folder / ("missing-" + model + ".jsonl")
                path.touch(exist_ok=True)
            args.append(model + "=" + str(path))
        return self.run_stage("evaluation", [self.image_python, "scripts/evaluate.py",
            "--manifest", self.manifest, "--predictions", *args,
            "--outdir", self.folder / "evaluation"], 60)

    def execute(self):
        self.verify_defaker()
        self.stage_name = "check_existing_native_checkpoint"
        self.status("running")
        checkpoint = self.try_native(include_old=True, allow_transfer=True)
        data_code = self.run_stage("prepare_expanded300", [self.image_python,
            "scripts/prepare_expanded300.py", "--root", self.data,
            "--catalog", "configs/expanded300.catalog.json",
            "--catalog-sha256", "e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af",
            "--reuse-manifest", self.storage / f"comparison-{self.submission}/manifest.jsonl",
            "--hf-endpoint", "https://hf-mirror.com", "--workers", "4"], 2700)
        if data_code:
            raise RuntimeError("Expanded dataset preparation failed; no partial set substituted")
        self.lock_manifest()
        defaker_code = self.baseline("defakerone2")
        rechecked_defaker = False
        native_code = None
        if checkpoint is None:
            checkpoint = self.try_native()
        if checkpoint is None and defaker_code == 0:
            self.recheck_defaker()
            rechecked_defaker = True
        if checkpoint is None:
            self.stage_name = "awaiting_verified_native_upload"
            deadline = min(self.deadline - 600, time.monotonic() + 1800)
            last_heartbeat = 0.0
            while time.monotonic() < deadline:
                checkpoint = self.try_native()
                if checkpoint is not None:
                    break
                if time.monotonic() - last_heartbeat >= 30:
                    self.status("running", note="Waiting for owner upload completion receipt; preallocated file size is insufficient")
                    last_heartbeat = time.monotonic()
                time.sleep(10)
        if checkpoint is None:
            self.codes["native_weights"] = 1
            self.status("running", detail="No fully verified Native checkpoint available")
        else:
            base = self.prepare_native_base()
            native_code = self.baseline("native_scale", checkpoint, base)
        if defaker_code == 0 and not rechecked_defaker:
            self.recheck_defaker()
        if native_code == 0:
            self.recheck_native()
        evaluation = self.evaluate()
        required = ("prepare_expanded300", "defaker300", "native300", "defaker_fullcoverage", "native_fullcoverage", "evaluation")
        success = evaluation == 0 and all(self.codes.get(name) == 0 for name in required)
        self.stage_name = "finished"
        self.status("complete" if success else "partial_or_failed",
                    baseline_report=str(self.folder / "evaluation/report.md"),
                    note="Full-coverage rechecks are exploratory and are excluded from the 600 baseline predictions")
        return 0 if success else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", required=True, type=Path)
    parser.add_argument("--submission", required=True)
    args = parser.parse_args()
    storage = args.storage.resolve(strict=True)
    if not str(storage).startswith("/mnt/") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", args.submission):
        raise SystemExit("Use the existing private /mnt project and valid submission")
    run = ExpandedRun(storage, args.submission)
    def terminate(_signum, _frame):
        raise KeyboardInterrupt("Execution interrupted")
    signal.signal(signal.SIGTERM, terminate)
    try:
        return run.execute()
    except BaseException as error:
        run.stop_child()
        traceback.print_exc()
        run.stage_name = "failed"
        run.status("partial_or_failed", error={"type": type(error).__name__, "message": str(error)})
        try:
            run.evaluate()
        except BaseException:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
