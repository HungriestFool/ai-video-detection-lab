#!/usr/bin/env python3
"""Optional image-Torch reuse: validate inheritance, lock versions, check HF stacks.

The prepare command deliberately probes the target GPU. Importing this module,
checking an installation plan, and checking dependency metadata do not use CUDA.
"""

from __future__ import annotations

import argparse
from collections import deque
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
import venv


RECORD_NAME = "image-torch-base.json"
CONSTRAINTS_NAME = "image-torch-constraints.txt"
HF_MODULES = ("transformers", "huggingface_hub", "tokenizers")
HEAVY_NAMES = {"torch", "torchvision", "torchaudio", "triton"}


def canonical(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def package_fingerprint(name: str) -> dict:
    module = importlib.import_module(name)
    return {"distribution_version": metadata.version(name),
            "module_version": str(module.__version__),
            "module_file": str(Path(module.__file__).resolve())}


def validate_base_versions(torch_version: str, torchvision_version: str) -> None:
    try:
        from packaging.version import Version
    except ModuleNotFoundError:
        from pip._vendor.packaging.version import Version

    if Version(torch_version).release[:2] != (2, 6) or Version(torch_version).is_prerelease:
        raise ValueError(f"reuse requires image torch 2.6.x; found {torch_version}")
    if Version(torchvision_version).release[:2] != (0, 21) or Version(torchvision_version).is_prerelease:
        raise ValueError(f"reuse requires image torchvision 0.21.x; found {torchvision_version}")


def inheritance_errors(record: dict, actual: dict, actual_base_prefix: str) -> list[str]:
    errors = []
    if Path(actual_base_prefix).resolve() != Path(record["base_prefix"]).resolve():
        errors.append("venv was not created with the recorded base Python")
    for name in ("torch", "torchvision"):
        for field in ("distribution_version", "module_version", "module_file"):
            if actual[name][field] != record[name][field]:
                errors.append(f"{name}.{field} changed: {actual[name][field]!r} != {record[name][field]!r}")
    return errors


def is_within(path: str, directory: str) -> bool:
    try:
        Path(path).resolve().relative_to(Path(directory).resolve())
        return True
    except ValueError:
        return False


def heavy_plan_entries(plan: dict) -> list[str]:
    names = [canonical(item["metadata"]["name"]) for item in plan.get("install", [])]
    return sorted(name for name in names if name in HEAVY_NAMES or name.startswith("nvidia-"))


def dependency_errors(required: list[str], version_of=metadata.version,
                      requires_of=metadata.requires) -> tuple[list[str], dict[str, str]]:
    """Check the required runtime dependency closure, including requested extras.

    Unrelated inherited applications are outside this closure. Dependencies of
    Torch, Transformers, PEFT, and all explicitly requested runtime packages are
    checked; conflicts in the actual model stack are never silently ignored.
    """
    from packaging.requirements import Requirement

    queue = deque((Requirement(item), frozenset()) for item in required)
    expanded, versions, errors = set(), {}, []
    while queue:
        requirement, parent_extras = queue.popleft()
        if requirement.marker and not any(
            requirement.marker.evaluate({"extra": extra}) for extra in ("", *sorted(parent_extras))
        ):
            continue
        name = canonical(requirement.name)
        try:
            installed = version_of(name)
        except metadata.PackageNotFoundError:
            errors.append(f"missing required dependency: {requirement}")
            continue
        versions[name] = installed
        if requirement.specifier and not requirement.specifier.contains(installed, prereleases=True):
            errors.append(f"dependency conflict: {requirement}; installed {installed}")
        key = (name, frozenset(requirement.extras))
        if key in expanded:
            continue
        expanded.add(key)
        for child in requires_of(name) or []:
            queue.append((Requirement(child), key[1]))
    return sorted(set(errors)), dict(sorted(versions.items()))


def prepare(environment: Path, device: str) -> None:
    import torch
    import torchvision
    try:
        from packaging.version import Version
    except ModuleNotFoundError:
        from pip._vendor.packaging.version import Version

    if sys.prefix != sys.base_prefix:
        raise ValueError("prepare must run with the selected image base Python, not another venv")
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise ValueError("the selected image Python must be 3.11-3.13")
    torch_info, vision_info = package_fingerprint("torch"), package_fingerprint("torchvision")
    validate_base_versions(torch_info["module_version"], vision_info["module_version"])
    for info in (torch_info, vision_info):
        if Version(info["distribution_version"]).base_version != Version(info["module_version"]).base_version:
            raise ValueError("image package metadata and imported binary versions disagree")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("image Torch cannot access CUDA; no fallback Torch download will be attempted")
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("image reuse preflight requires a CUDA device")
    with torch.cuda.device(target), torch.inference_mode():
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("selected image runtime/GPU does not support BF16")
        probe = torch.ones((32, 32), device=target, dtype=torch.bfloat16)
        product = probe @ probe
        torch.cuda.synchronize(target)
        if not bool((product == 32).all().item()):
            raise RuntimeError("BF16 CUDA matrix probe returned an incorrect result")
        device_name = torch.cuda.get_device_name(target)
    # This checks that torchvision's compiled extension actually loads; matching
    # Python version strings alone would miss an incompatible wheel build.
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cpu")
    if torchvision.ops.nms(boxes, torch.tensor([1.0], device="cpu"), 0.5).tolist() != [0]:
        raise RuntimeError("torchvision CPU operator probe failed")
    locked = {"torch": torch_info["distribution_version"], "torchvision": vision_info["distribution_version"]}
    for distribution in metadata.distributions():
        name = canonical(distribution.metadata.get("Name", ""))
        if name == "triton" or name.startswith("nvidia-"):
            locked[name] = distribution.version
    record = {"schema_version": 1, "base_python": sys.executable, "base_prefix": sys.base_prefix,
              "python_version": sys.version.split()[0], "torch": torch_info, "torchvision": vision_info,
              "cuda_build": torch.version.cuda, "device": str(target), "device_name": device_name,
              "bf16_cuda_probe_passed": True, "torchvision_cpu_probe_passed": True,
              "locked_distributions": dict(sorted(locked.items()))}
    environment = environment.expanduser().absolute()
    marker = environment / RECORD_NAME
    if environment.exists() and any(environment.iterdir()) and not marker.is_file():
        raise ValueError("existing environment was not created in reuse mode; choose a new venv directory")
    if marker.is_file():
        old = json.loads(marker.read_text(encoding="utf-8"))
        changed = inheritance_errors(old, {"torch": torch_info, "torchvision": vision_info}, sys.base_prefix)
        if changed:
            raise ValueError("base changed since this reuse venv was created: " + "; ".join(changed))
        config_path = environment / "pyvenv.cfg"
        if not config_path.is_file() or "include-system-site-packages = true" not in config_path.read_text().lower():
            raise ValueError("existing reuse venv does not enable system site-packages")
    else:
        venv.EnvBuilder(system_site_packages=True, with_pip=True).create(environment)
    atomic_json(marker, record)
    (environment / CONSTRAINTS_NAME).write_text(
        "".join(f"{name}=={version}\n" for name, version in sorted(locked.items())), encoding="utf-8")
    subprocess.run([str(environment / "bin/python"), str(Path(__file__).resolve()),
                    "verify-inheritance", "--venv", str(environment)], check=True)
    print(json.dumps({"image_torch_reuse": "prepared", "venv": str(environment), **record}), flush=True)


def verify_inheritance(environment: Path) -> dict:
    environment = environment.expanduser().absolute()
    if Path(sys.prefix).resolve() != environment.resolve():
        raise ValueError("verification must run with the target venv Python")
    record = json.loads((environment / RECORD_NAME).read_text(encoding="utf-8"))
    actual = {name: package_fingerprint(name) for name in ("torch", "torchvision")}
    errors = inheritance_errors(record, actual, sys.base_prefix)
    if errors:
        raise ValueError("image Torch inheritance failed: " + "; ".join(errors))
    if tuple(map(int, metadata.version("pip").split(".")[:2])) < (22, 2):
        raise ValueError("reuse mode needs pip >=22.2 for installation plans; explicitly provision pip from a tested source")
    return {"venv": str(environment), "torch": actual["torch"], "torchvision": actual["torchvision"]}


def verify_stack(environment: Path, expected_transformers: str, required: list[str]) -> None:
    report = {"validation": "failed", **verify_inheritance(environment)}
    errors, versions = dependency_errors(required + [f"transformers=={expected_transformers}", "torch", "torchvision"])
    report["required_dependency_versions"] = versions
    origins = {}
    for name in HF_MODULES:
        try:
            module = importlib.import_module(name)
            origins[name] = str(Path(module.__file__).resolve())
            if not is_within(origins[name], str(environment)):
                errors.append(f"{name} must be installed inside this venv; imported from {origins[name]}")
        except Exception as error:
            errors.append(f"cannot import {name}: {type(error).__name__}: {error}")
    report.update(hf_module_origins=origins, errors=errors)
    if not errors:
        report["validation"] = "passed"
    atomic_json(environment / "image-torch-validation.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if errors:
        raise ValueError("required runtime/HF stack validation failed: " + "; ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    create.add_argument("--venv", type=Path, required=True)
    create.add_argument("--device", default="cuda:0")
    inheritance = commands.add_parser("verify-inheritance")
    inheritance.add_argument("--venv", type=Path, required=True)
    plan = commands.add_parser("check-plan")
    plan.add_argument("--report", type=Path, required=True)
    check = commands.add_parser("verify-stack")
    check.add_argument("--venv", type=Path, required=True)
    check.add_argument("--transformers-version", required=True)
    check.add_argument("--required", nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.venv, args.device)
    elif args.command == "verify-inheritance":
        print(json.dumps({"inheritance": "passed", **verify_inheritance(args.venv)}), flush=True)
    elif args.command == "check-plan":
        planned = heavy_plan_entries(json.loads(args.report.read_text(encoding="utf-8")))
        if planned:
            raise ValueError(f"reuse mode refuses a planned Torch/CUDA binary installation: {planned}")
        print(json.dumps({"installation_plan": "no_torch_or_cuda_binary_download", "report": str(args.report)}))
    else:
        verify_stack(args.venv, args.transformers_version, args.required)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
