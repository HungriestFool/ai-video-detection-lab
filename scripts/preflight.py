#!/usr/bin/env python3
"""Inventory the deployment runtime without reading credentials or environment variables."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


PACKAGES = ("torch", "torchvision", "transformers", "accelerate", "huggingface_hub", "av",
            "numpy", "Pillow", "PyYAML", "timm", "peft", "decord")
RUNTIME_PROBE = r'''
import json
result = {}
try:
    import torch
    result.update(torch_version=torch.__version__, torch_cuda_build=torch.version.cuda,
                  cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        result.update(device_count=torch.cuda.device_count(),
                      device_name=torch.cuda.get_device_name(0),
                      bf16_supported=torch.cuda.is_bf16_supported())
        with torch.inference_mode():
            dtype = torch.bfloat16 if result['bf16_supported'] else torch.float32
            left = torch.ones((32, 32), device='cuda', dtype=dtype)
            right = left @ left
            torch.cuda.synchronize()
            result['cuda_matmul_passed'] = bool((right == 32).all().item())
except Exception as error:
    result['torch_error'] = {'type': type(error).__name__, 'message': str(error)}
try:
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.video_utils import VideoMetadata
    result.update(qwen3_5_class_import=True,
                  qwen3_5_class_module=Qwen3_5ForConditionalGeneration.__module__)
except Exception as error:
    result['qwen3_5_class_import'] = False
    result['qwen3_5_import_error'] = {'type': type(error).__name__, 'message': str(error)}
print(json.dumps(result))
'''


def command_result(arguments: list[str], timeout: int = 20) -> dict:
    binary = shutil.which(arguments[0])
    if binary is None:
        return {"available": False, "command": arguments[0]}
    try:
        completed = subprocess.run([binary, *arguments[1:]], capture_output=True, text=True,
                                   timeout=timeout, check=False)
        return {"available": True, "returncode": completed.returncode,
                "stdout": completed.stdout.strip(), "stderr": completed.stderr.strip()}
    except subprocess.TimeoutExpired:
        return {"available": True, "error": "timeout", "timeout_s": timeout}


def gpu_inventory() -> dict:
    columns = ["index", "name", "memory.total", "memory.free", "driver_version", "compute_cap"]
    result = command_result(["nvidia-smi", "--query-gpu=" + ",".join(columns),
                             "--format=csv,noheader,nounits"])
    if result.get("returncode") == 0:
        result["devices"] = [dict(zip(columns, [cell.strip() for cell in row]))
                             for row in csv.reader(io.StringIO(result["stdout"])) if row]
        result["memory_unit"] = "MiB"
    return result


def disk_inventory(path: Path) -> dict:
    requested = path.expanduser().absolute()
    ancestor = requested
    while not ancestor.exists() and ancestor.parent != ancestor:
        ancestor = ancestor.parent
    usage = shutil.disk_usage(ancestor)
    result = {"requested_path": str(requested), "exists": requested.exists(),
              "measured_existing_ancestor": str(ancestor),
              "total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free,
              "writable_permission_hint": os.access(ancestor, os.W_OK)}
    filesystem = command_result(["findmnt", "-T", str(ancestor), "-J", "-o", "TARGET,FSTYPE"])
    if filesystem.get("returncode") == 0:
        try:
            result["mount"] = json.loads(filesystem["stdout"])
        except json.JSONDecodeError:
            result["mount"] = {"unparsed": filesystem["stdout"]}
    return result


def distribution_info() -> dict:
    path = Path("/etc/os-release")
    result = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator and key in {"ID", "VERSION_ID", "PRETTY_NAME"}:
                result[key] = value.strip('"')
    return result


def package_versions() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def runtime_probe() -> dict:
    result = command_result([sys.executable, "-c", RUNTIME_PROBE], timeout=45)
    if result.get("returncode") == 0:
        try:
            payload = json.loads(result["stdout"].splitlines()[-1])
            if result.get("stderr"):
                payload["import_warnings"] = result["stderr"]
            return payload
        except (json.JSONDecodeError, IndexError):
            result["error"] = "runtime probe produced invalid JSON"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--models-root", type=Path, default=Path("/mnt/models"))
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/data"))
    parser.add_argument("--results-root", type=Path, default=Path("/mnt/results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-runtime", action="store_true", help="import Qwen3.5 and run a tiny CUDA matmul; no weights")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=0.0, help="minimum space for each requested root")
    args = parser.parse_args(argv)
    if args.min_free_gib < 0:
        raise ValueError("min-free-gib must be nonnegative")
    ffmpeg = command_result(["ffmpeg", "-version"])
    ffprobe = command_result(["ffprobe", "-version"])
    for result in (ffmpeg, ffprobe):
        if result.get("stdout"):
            result["stdout"] = result["stdout"].splitlines()[0]
    report = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": {"version": platform.python_version(), "executable": sys.executable,
                         "supported_for_setup": (3, 11) <= sys.version_info[:2] <= (3, 13)},
              "platform": {"system": platform.system(), "machine": platform.machine(),
                           "kernel": platform.release(), "distribution": distribution_info()},
              "gpus": gpu_inventory(), "packages": package_versions(),
              "ffmpeg": ffmpeg, "ffprobe": ffprobe,
              "paths": {name: disk_inventory(getattr(args, name))
                        for name in ("project_root", "models_root", "data_root", "results_root")},
              "runtime": runtime_probe() if args.check_runtime else {"not_run": True},
              "issues": []}
    if not report["python"]["supported_for_setup"]:
        report["issues"].append("Python 3.11-3.13 required by the project setup scripts")
    if args.require_gpu and not report["gpus"].get("devices"):
        report["issues"].append("no NVIDIA GPU visible through nvidia-smi")
    for name, item in report["paths"].items():
        if item["free_bytes"] < args.min_free_gib * 1024 ** 3:
            report["issues"].append(f"insufficient free space for {name}")
    if args.check_runtime:
        if not report["runtime"].get("qwen3_5_class_import"):
            report["issues"].append("Qwen3.5 class import failed in this Python environment")
        if args.require_gpu and not report["runtime"].get("cuda_matmul_passed"):
            report["issues"].append("CUDA tensor operation did not pass in this Python environment")
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(args.output)
    print(text, end="")
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2)
