#!/usr/bin/env python3
"""Cold restore from an owner-verified source bundle and existing NAS model files.

No model-network downloads, expired weight-transfer ready files, Git clone, or
Torch installation. The caller verifies/unpacks the ordinary source bundle
first. An optional, separately staged five-video Library transfer may run once;
otherwise only the isolated dependency installs and normal pinned dataset
downloader access the network.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

NATIVE_SOURCE_COMMIT = "f313500bc6f75a0fc53f01609c38912f36880247"
NATIVE_ARCHIVE_SHA = "dc1ccd86652e50028777f7738c5f64b8ae230cb04107a9d8de369cf41bf994c5"
INDEX_SHA = "38d6f3551eeef47b3ef16756b62d6051f7d107f7d79e7386fc3e59c8a03c6d08"
ORIGINAL_SHA = "1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d"
NATIVE_FILES = {
    "model.safetensors.index.json": (31688, INDEX_SHA),
    "model-00001-of-00004.safetensors": (410190896, "efd20d94b6c6747601face0295a1443fcec27757164049a9530b9dc6b302405a"),
    "model-00002-of-00004.safetensors": (411581680, "793cf3a9d28da1d45f52630aba70ab95fe3675ff657e841f47bd6fb4a1509b40"),
    "model-00003-of-00004.safetensors": (415938336, "09d4f72c39be9432531729b249ddcdae0f1e02737ecdc3645a96088952877823"),
    "model-00004-of-00004.safetensors": (99704586, "2489a003aac4e65ade38df5c28db5a023cd30bd36fce78b7d3752fb45e4cdc48"),
    "conversion-proof.json": (106819, "9c21617ed2894e22223ce35e49c5087ffb8c3c1a23eef3cececef9028c1c3aed"),
}

# Importing pip before Torch can disable setuptools' distutils replacement when
# Triton imports setuptools. Check pip availability without importing its API.
IMAGE_PYTHON_PROBE = r'''
import sys, json, os, venv, importlib.util
record = {"python": sys.executable, "python_version": sys.version.split()[0],
          "base_prefix": sys.base_prefix, "prefix": sys.prefix, "stage": "python_requirements",
          "setuptools_preimport": os.environ.get("AIV_PROBE_SETUPTOOLS_FIRST") == "1",
          "distutils_mode": os.environ.get("SETUPTOOLS_USE_DISTUTILS", "image_default")}
try:
    assert sys.prefix == sys.base_prefix, "Select the image base Python, not a venv"
    assert (3, 11) <= sys.version_info[:2] <= (3, 13), "Python must be 3.11-3.13"
    record["stage"] = "pip_presence"
    assert importlib.util.find_spec("pip") is not None, "pip module is unavailable"
    record["pip_available_without_import"] = True
    if record["setuptools_preimport"]:
        record["stage"] = "setuptools_import"
        import setuptools
        record["setuptools_version"] = getattr(setuptools, "__version__", None)
    record["stage"] = "torch_import"
    import torch
    record["torch"] = torch.__version__
    record["stage"] = "torchvision_import"
    import torchvision
    record["torchvision"] = torchvision.__version__
    record["setuptools_version"] = getattr(sys.modules.get("setuptools"), "__version__", None)
    record["stage"] = "torch_versions"
    assert torch.__version__.split("+")[0].startswith("2.6."), "Expected image Torch 2.6.x"
    assert torchvision.__version__.split("+")[0].startswith("0.21."), "Expected image torchvision 0.21.x"
    record["stage"] = "cuda_available"
    assert torch.cuda.is_available(), "Image Torch cannot access CUDA"
    record["cuda"] = torch.version.cuda
    record["gpu"] = torch.cuda.get_device_name(0)
    record["stage"] = "bf16_support"
    assert torch.cuda.is_bf16_supported(), "Selected GPU/runtime does not support BF16"
    record["stage"] = "bf16_matrix"
    x = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
    assert bool(((x @ x) == 32).all()), "BF16 CUDA matrix probe failed"
    record.update(state="passed", stage="complete", bf16_probe=True)
    print(json.dumps(record), flush=True)
except Exception as exc:
    record.update(state="failed", error_type=type(exc).__name__, error=str(exc))
    print(json.dumps(record), flush=True)
    raise
'''


def known_python311_distutils_failure(attempt):
    diagnostic = attempt.get("probe") or {}
    tail = attempt.get("diagnostic_tail", "")
    return (diagnostic.get("python_version", "").startswith("3.11.")
            and diagnostic.get("error_type") == "AssertionError"
            and "_distutils_hack" in tail and "AssertionError" in tail
            and "/python3.11/distutils/core.py" in tail)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def no_links(path):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Symlink path is forbidden: " + str(path))
    return path


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_file(path, size, expected_sha=None, expected_blob=None):
    path = no_links(path)
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError("Missing or wrong-size asset: " + str(path))
    s256, blob = hashlib.sha256(), hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            s256.update(block); blob.update(block)
    if expected_sha and s256.hexdigest() != expected_sha:
        raise ValueError("Full SHA256 mismatch: " + path.name)
    if expected_blob and blob.hexdigest() != expected_blob:
        raise ValueError("Git blob fingerprint mismatch: " + path.name)
    return s256.hexdigest()


def copy_asset(source, target, size, expected_sha=None, expected_blob=None):
    source, target = no_links(source), no_links(target)
    if not source.is_file() or source.stat().st_size != size:
        raise ValueError("NAS source missing or wrong size: " + str(source))
    if target.exists():
        # Existing local bytes are never replaced just because an old receipt exists.
        return check_file(target, size, expected_sha, expected_blob)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=target.name + ".restore-", dir=target.parent)
    temporary = Path(temporary_name)
    source_sha, source_blob = hashlib.sha256(), hashlib.sha1(f"blob {size}\0".encode())
    copied = 0
    try:
        with os.fdopen(fd, "wb") as output, source.open("rb") as incoming:
            for block in iter(lambda: incoming.read(8 * 1024 * 1024), b""):
                copied += len(block)
                if copied > size:
                    raise ValueError("NAS file grew beyond its pinned size")
                source_sha.update(block); source_blob.update(block); output.write(block)
            output.flush(); os.fsync(output.fileno())
        if copied != size or (expected_sha and source_sha.hexdigest() != expected_sha) or (expected_blob and source_blob.hexdigest() != expected_blob):
            raise ValueError("NAS bytes differ from fixed reference: " + source.name)
        check_file(temporary, size, source_sha.hexdigest(), expected_blob)
        temporary.replace(target)
        return source_sha.hexdigest()
    finally:
        temporary.unlink(missing_ok=True)


class Bootstrap:
    def __init__(self, args):
        self.args = args
        self.storage = no_links(args.storage.resolve(strict=True))
        self.runtime = Path("/root/ai-video-modelscope-runtime") / args.submission
        self.project = self.runtime / "project"
        self.source = no_links(args.source_project.resolve(strict=True))
        self.folder = self.storage / ("resume-bootstrap-" + args.run_id)
        self.folder.mkdir(exist_ok=True)
        (self.folder / "logs").mkdir(exist_ok=True)
        self.lock = (self.folder / "bootstrap.lock").open("a+")
        fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.started, self.stage, self.child = time.monotonic(), "initializing", None
        self.env = os.environ.copy()
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            self.env.pop(key, None)
        self.env.update(PYTHONUNBUFFERED="1", AIV_REUSE_IMAGE_TORCH="1", AIDETECT_DEVICE="cuda:0",
                        PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple", PIP_DEFAULT_TIMEOUT="20", PIP_RETRIES="2",
                        PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1", PIP_PROGRESS_BAR="off",
                        PIP_CACHE_DIR=str(self.runtime / "pip-cache"), HF_HUB_DISABLE_TELEMETRY="1")
        self.status("running")

    def status(self, state, **extra):
        record = {"state": state, "stage": self.stage, "submission": self.args.submission, "run_id": self.args.run_id,
                  "updated_at_utc": utc(), "elapsed_s": time.monotonic() - self.started, **extra}
        atomic_json(self.folder / "status.json", record)
        with (self.folder / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def stop(self):
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
            try: self.child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGKILL); self.child.wait()
        self.child = None

    def run(self, name, command, seconds):
        self.stage = name; self.status("running")
        with (self.folder / "logs" / (name + ".log")).open("w") as log:
            self.child = subprocess.Popen([str(x) for x in command], cwd=self.project,
                                          env=self.env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline, heartbeat = time.monotonic() + seconds, time.monotonic()
            while self.child.poll() is None:
                if time.monotonic() >= deadline:
                    self.stop(); raise TimeoutError(name + " exceeded its bounded stage budget")
                if time.monotonic() - heartbeat >= 30:
                    self.status("running"); heartbeat = time.monotonic()
                time.sleep(1)
            code = self.child.returncode
        self.child = None
        self.status("running", completed_stage=name, exit_code=code)
        if code:
            raise RuntimeError(name + " failed; see its stage log, exit=" + str(code))

    def prepare_project(self):
        self.stage = "restore_source"; self.status("running")
        if (self.storage / f"expanded-{self.args.submission}-{self.args.run_id}").exists():
            raise ValueError("Evaluation run directory already exists; choose a fresh run ID")
        no_links(self.runtime); self.project.mkdir(parents=True, exist_ok=True)
        if (self.project / "third_party/native_scale").exists():
            raise ValueError("Cold bootstrap expects a fresh upstream directory; preserving existing checkout")
        copied = []
        for folder in ("scripts", "src", "configs"):
            source_root = self.source / folder
            if not source_root.is_dir(): raise ValueError("Source bundle lacks " + folder)
            for source in sorted(source_root.rglob("*")):
                if "__pycache__" in source.parts or source.suffix == ".pyc": continue
                no_links(source)
                if source.is_dir(): continue
                if not source.is_file(): raise ValueError("Source bundle contains a special file")
                relative = source.relative_to(self.source)
                target = no_links(self.project / relative)
                fingerprint = sha(source)
                if source != target:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() and sha(target) != fingerprint: raise ValueError("Existing local source differs: " + str(relative))
                    if not target.exists(): shutil.copyfile(source, target)
                copied.append({"path": str(relative), "sha256": fingerprint, "size_bytes": source.stat().st_size})
        for required in ("scripts/setup_defakerone2.sh", "scripts/setup_native_scale.sh", "scripts/image_torch_reuse.py", "scripts/run_expanded_warm_resume.py", "scripts/run_expanded_evaluation.py", "configs/native-base/config.json"):
            if not (self.project / required).is_file(): raise ValueError("Source bundle missing " + required)
        atomic_json(self.folder / "source-receipt.json", {"source_project": str(self.source), "local_project": str(self.project), "files": copied})
        if shutil.disk_usage(self.runtime).free < 10 * 1024 ** 3:
            raise OSError("Need at least 10 GiB free local SSD for copied weights and isolated stacks")

    def select_python(self):
        self.stage = "select_python"; self.status("running")
        candidates = [self.args.image_python] if self.args.image_python else [
            Path("/root/miniconda3/envs/myconda/bin/python"), Path("/root/miniconda3/bin/python"),
            Path("/opt/conda/bin/python"), Path(sys.executable)]
        attempts = []
        def probe(candidate, environment, mode, preimport):
            actual_env = {**environment, "AIV_PROBE_SETUPTOOLS_FIRST": "1" if preimport else "0"}
            attempt = {"python": str(candidate), "mode": mode, "setuptools_preimport": preimport}
            try:
                result = subprocess.run([str(candidate), "-c", IMAGE_PYTHON_PROBE], text=True,
                                        capture_output=True, timeout=90, env=actual_env)
                attempt.update(returncode=result.returncode, diagnostic_tail=result.stderr[-2000:])
                try: attempt["probe"] = json.loads(result.stdout.strip().splitlines()[-1])
                except (ValueError, IndexError): attempt["probe"] = None
            except (OSError, subprocess.TimeoutExpired) as exc:
                attempt.update(returncode=None, error=type(exc).__name__)
            attempts.append(attempt)
            atomic_json(self.folder / "python-probe-attempts.json", attempts)
            return attempt

        for candidate in dict.fromkeys(candidates):
            if not candidate.is_file(): continue
            for mode in ("image_default", "stdlib_fallback"):
                environment = self.env.copy()
                if mode == "stdlib_fallback": environment["SETUPTOOLS_USE_DISTUTILS"] = "stdlib"
                ordered = probe(candidate, environment, mode, True)
                if ordered.get("returncode") != 0 or not ordered.get("probe"):
                    if mode == "image_default" and known_python311_distutils_failure(ordered): continue
                    break
                # A successful import-first probe alone cannot repair later
                # fresh setup/adapter processes. Accept only after their normal
                # Torch -> torchvision import order passes in the same env.
                natural = probe(candidate, environment, mode, False)
                if natural.get("returncode") != 0 or not natural.get("probe"):
                    if mode == "image_default" and known_python311_distutils_failure(natural): continue
                    break
                record = natural["probe"]
                overrides = {"SETUPTOOLS_USE_DISTUTILS": "stdlib"} if mode == "stdlib_fallback" else {}
                record.update(selected_mode=mode, environment_overrides=overrides,
                              ordered_and_natural_fresh_processes_passed=True)
                self.python = candidate
                self.env.update(overrides)
                self.env.update(AIV_MS_PYTHON=str(candidate), AIV_IMAGE_PYTHON=str(candidate), DEFAKER_PYTHON=str(candidate), NATIVE_SCALE_PYTHON=str(candidate),
                                DEFAKER_VENV=str(self.runtime / "venvs/defakerone2"), NATIVE_SCALE_VENV=str(self.runtime / "venvs/native-scale-comparison"))
                atomic_json(self.folder / "image-runtime.json", record)
                return
        atomic_json(self.folder / "python-probe-failures.json", attempts)
        raise RuntimeError("No compatible image Python/Torch2.6 CUDA BF16 stack; no fallback Torch download")

    def restore_models(self):
        self.stage = "restore_verified_models"; self.status("running")
        helper = load_module("cold_defaker_catalog", self.project / "scripts/fetch_defaker_weights.py")
        catalog = helper.load_catalog_file(self.project / "configs/defakerone2-preview.catalog.json")
        persistent = self.storage / f"artifacts/models-ms/{self.args.submission}/defakerone2"
        local = self.runtime / "models/defakerone2"
        files = []
        for item in catalog["files"]:
            actual = copy_asset(persistent / item["path"], local / item["path"], item["size_bytes"], item.get("expected_sha256"), item.get("expected_git_blob_sha1"))
            files.append({"path": item["path"], "size_bytes": item["size_bytes"], "sha256": actual})
        atomic_json(self.folder / "defaker-restored.json", {"verified_at_utc": utc(), "reference_revision": catalog["revision"], "files": files, "remote_downloads": False})
        native_src = self.storage / "artifacts/models/native_scale_sharded"
        native_dst = self.runtime / "models/native_scale_sharded"
        for name, (size, fingerprint) in NATIVE_FILES.items():
            copy_asset(native_src / name, native_dst / name, size, fingerprint)
        index = json.loads((native_dst / "model.safetensors.index.json").read_text())
        proof = json.loads((native_dst / "conversion-proof.json").read_text())
        shard_names = {n for n in NATIVE_FILES if n.endswith(".safetensors")}
        if index["metadata"]["source_checkpoint_sha256"] != ORIGINAL_SHA or index["metadata"]["source_checkpoint_size_bytes"] != 1337515374:
            raise ValueError("Native index source identity mismatch")
        if len(index["weight_map"]) != 392 or set(index["weight_map"].values()) != shard_names or set(index["metadata"]["shard_files"]) != shard_names:
            raise ValueError("Native index shard/tensor coverage mismatch")
        for name in shard_names:
            item = index["metadata"]["shard_files"][name]
            if (item["size_bytes"], item["sha256"]) != NATIVE_FILES[name]: raise ValueError("Native index shard identity mismatch")
        if proof.get("index_sha256") != INDEX_SHA or proof.get("all_tensors_bitwise_equal") is not True or proof.get("tensor_count") != 392:
            raise ValueError("Native conversion proof mismatch")
        old_receipt = json.loads((self.storage / "native-sharded.verified.json").read_text())
        if old_receipt.get("index_path") != str(native_dst / "model.safetensors.index.json") or old_receipt.get("index_sha256") != INDEX_SHA or old_receipt.get("original_checkpoint_sha256") != ORIGINAL_SHA:
            raise ValueError("Existing NAS Native receipt does not point to the restored fixed runtime")
        atomic_json(self.folder / "native-restored.json", {"verified_at_utc": utc(), "index_path": str(native_dst / "model.safetensors.index.json"), "index_sha256": INDEX_SHA,
                    "files": [{"file_name": n, "size_bytes": s[0], "sha256": s[1]} for n, s in NATIVE_FILES.items()], "conversion_proof_verified": True,
                    "gpu_inference_verified": False, "remote_downloads": False, "old_native_receipt_modified": False})

    def optional_film_tail(self):
        ready = self.storage / "film-tail-library.ready.json"
        if not ready.is_file():
            atomic_json(self.folder / "film-tail-stage.json", {"state": "skipped", "reason": "No separately staged transfer manifest", "updated_at_utc": utc()})
            return
        helper = self.project / "scripts/stage_remaining_film_library.py"
        try:
            if not helper.is_file():
                raise FileNotFoundError("Optional Film tail helper missing from source bundle")
            self.run("film_tail_library", [self.python, helper, "--storage", self.storage,
                     "--runtime", self.runtime, "--max-seconds", "600"], 620)
            record = {"state": "complete", "updated_at_utc": utc(), "attempts": 1}
        except (OSError, RuntimeError, TimeoutError) as exc:
            # No ready content, signed URL, or transfer error body is echoed here.
            # The original immutable-data prepare stage remains authoritative.
            record = {"state": "failed_optional", "error_type": type(exc).__name__,
                      "updated_at_utc": utc(), "attempts": 1, "continue_pinned_dataset_preparation": True}
        atomic_json(self.folder / "film-tail-stage.json", record)
        self.status("running", optional_film_tail=record)

    def execute(self):
        self.prepare_project()
        # Library delivery only needs the launcher's already running stdlib
        # Python; do it before GPU imports while its staged URLs remain valid.
        self.python = Path(sys.executable)
        self.optional_film_tail()
        self.select_python()
        archive = self.storage / f"native-scale-{NATIVE_SOURCE_COMMIT}.offline.tar.gz"
        if not no_links(archive).is_file() or sha(archive) != NATIVE_ARCHIVE_SHA:
            raise ValueError("Pinned offline Native source archive unavailable or corrupt")
        self.env["NATIVE_SCALE_SOURCE_ARCHIVE"] = str(archive)
        self.restore_models()
        self.run("setup_defaker", ["bash", self.project / "scripts/setup_defakerone2.sh"], self.args.setup_seconds)
        self.run("setup_native", ["bash", self.project / "scripts/setup_native_scale.sh"], self.args.setup_seconds)
        ready = {"status": "ready", "updated_at_utc": utc(), "runtime": str(self.runtime), "project": str(self.project), "image_python": str(self.python),
                 "image_torch_reused": True, "model_network_downloads": False, "native_source_archive_sha256": NATIVE_ARCHIVE_SHA,
                 "defaker_transformers": "5.2.0", "native_transformers": "5.27.0", "previous_experiment_outputs_modified": False}
        atomic_json(self.folder / "ready.json", ready)
        self.stage = "bootstrap_ready"; self.status("ready")
        if self.args.prepare_only: return 0
        command = [self.python, self.project / "scripts/run_expanded_warm_resume.py", "--storage", self.storage,
                   "--submission", self.args.submission, "--run-id", self.args.run_id, "--image-python", self.python,
                   "--data-seconds", "900", "--max-seconds", "14280"]
        cpu_status = self.storage / "20261209-fastfilm-01/status.json"
        if cpu_status.is_file(): command.extend(["--cpu-status", cpu_status])
        self.run("expanded_evaluation", command, 14400)
        self.stage = "finished"; self.status("complete")
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", required=True, type=Path)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--run-id", default="r2")
    parser.add_argument("--source-project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--image-python", type=Path)
    parser.add_argument("--setup-seconds", type=int, default=600)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not str(args.storage.absolute()).startswith("/mnt/") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", args.submission):
        parser.error("Use the existing /mnt storage and valid submission")
    if not re.fullmatch(r"r[1-9][0-9]*", args.run_id) or args.run_id == "r1" or not 60 <= args.setup_seconds <= 900:
        parser.error("Use a new run ID r2 or later and a 60–900s setup budget")
    boot = Bootstrap(args)
    def terminate(*_): raise KeyboardInterrupt("Cold continuation interrupted")
    signal.signal(signal.SIGTERM, terminate)
    try:
        return boot.execute()
    except BaseException as exc:
        boot.stop(); boot.status("failed", error_type=type(exc).__name__, error=str(exc))
        return 1
    finally:
        boot.lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
