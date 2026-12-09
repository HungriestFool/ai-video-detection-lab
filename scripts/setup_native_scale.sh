#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
native_python="${NATIVE_SCALE_PYTHON:-python3}"
native_venv="${NATIVE_SCALE_VENV:-${project_root}/.venvs/native-scale}"
native_vendor="${project_root}/third_party/native_scale"
native_commit="f313500bc6f75a0fc53f01609c38912f36880247"
native_torch_version="${NATIVE_SCALE_TORCH_VERSION:-2.9.0}"
native_torchvision_version="${NATIVE_SCALE_TORCHVISION_VERSION:-0.24.0}"
native_torch_index="${NATIVE_SCALE_TORCH_INDEX:-${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}}"

"${native_python}" -c 'import sys; assert sys.version_info >= (3, 11), "Python >=3.11 is required"'
native_requirements=(
  'transformers==5.27.0' 'peft==0.22.0' 'safetensors==0.8.0' \
  'huggingface-hub==2.6.0' 'numpy==2.3.5' 'pandas==2.3.3' \
  'PyYAML==6.0.3' 'Pillow==12.0.0' 'decord==0.6.0'
)
if [[ "${AIV_REUSE_IMAGE_TORCH:-0}" == 1 ]]; then
  reuse_helper="${project_root}/scripts/image_torch_reuse.py"
  "${native_python}" "${reuse_helper}" prepare --venv "${native_venv}" \
    --device "${AIDETECT_DEVICE:-cuda:0}"
  "${native_venv}/bin/python" -m pip install --only-binary=:all: --no-deps --ignore-installed \
    'transformers==5.27.0' 'huggingface-hub==2.6.0' 'tokenizers>=0.23.1,<0.24.0'
  "${native_venv}/bin/python" -m pip install --only-binary=:all: --dry-run \
    --report "${native_venv}/reuse-install-plan.json" \
    -c "${native_venv}/image-torch-constraints.txt" "${native_requirements[@]}"
  "${native_venv}/bin/python" "${reuse_helper}" check-plan \
    --report "${native_venv}/reuse-install-plan.json"
  "${native_venv}/bin/python" -m pip install --only-binary=:all: \
    --report "${native_venv}/reuse-install-report.json" \
    -c "${native_venv}/image-torch-constraints.txt" "${native_requirements[@]}"
  "${native_venv}/bin/python" "${reuse_helper}" check-plan \
    --report "${native_venv}/reuse-install-report.json"
  # The shared image may contain unrelated applications with conflicting pins.
  # Validate the complete required runtime closure instead of globally ignoring
  # pip-check failures or rejecting this model for an unrelated application.
  "${native_venv}/bin/python" "${reuse_helper}" verify-stack \
    --venv "${native_venv}" --transformers-version 5.27.0 --required "${native_requirements[@]}"
else
  if [[ ! -x "${native_venv}/bin/python" ]]; then
    "${native_python}" -m venv "${native_venv}"
  fi
  "${native_venv}/bin/python" -m pip install --upgrade pip
  "${native_venv}/bin/python" -m pip install --index-url "${native_torch_index}" \
    "torch==${native_torch_version}" "torchvision==${native_torchvision_version}"
  "${native_venv}/bin/python" -m pip install "${native_requirements[@]}"
  "${native_venv}/bin/python" -m pip check
fi

if [[ -n "${NATIVE_SCALE_SOURCE_ARCHIVE:-}" ]]; then
  # Private deployment copy of the fixed official checkout; never added to Git.
  # This branch is entirely offline and never falls back to clone or fetch.
  "${native_python}" - "${NATIVE_SCALE_SOURCE_ARCHIVE}" "${native_vendor}" "${native_commit}" <<'PY_NATIVE_SOURCE'
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ARCHIVE_SHA256 = "dc1ccd86652e50028777f7738c5f64b8ae230cb04107a9d8de369cf41bf994c5"
source, destination, expected_commit = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if os.path.lexists(destination):
    raise SystemExit(f"Offline source extraction requires a fresh target; refusing existing path: {destination}")

with source.open("rb") as archive_file:
    digest = hashlib.file_digest(archive_file, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise SystemExit("Offline source archive SHA-256 does not match the pinned private deployment copy")
    archive_file.seek(0)
    with tarfile.open(fileobj=archive_file, mode="r:gz") as archive:
        members = archive.getmembers()
        seen = set()
        for member in members:
            name = member.name.rstrip("/")
            parts = name.split("/")
            if (
                not name or "\\" in name or "\x00" in name
                or parts[0] != "native_scale"
                or any(part in ("", ".", "..") for part in parts)
                or name in seen
            ):
                raise SystemExit("Unsafe or duplicate path in offline source archive")
            if not (member.isdir() or member.isfile()):
                raise SystemExit("Links, devices and special files are forbidden in the offline source archive")
            if len(parts) == 1 and not member.isdir():
                raise SystemExit("Offline source archive root must be a directory")
            seen.add(name)

        destination.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents replacement of any existing checkout.
        destination.mkdir(mode=0o700, exist_ok=False)
        try:
            for member in members:
                relative_parts = member.name.rstrip("/").split("/")[1:]
                if not relative_parts:
                    continue
                target = destination.joinpath(*relative_parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as incoming, target.open("xb") as outgoing:
                        shutil.copyfileobj(incoming, outgoing)
                    target.chmod(member.mode & 0o777)

            git_env = os.environ.copy()
            for key in list(git_env):
                if key.startswith("GIT_"):
                    del git_env[key]
            git_env.update(
                GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                GIT_ALLOW_PROTOCOL="", GIT_NO_REPLACE_OBJECTS="1",
                GIT_TERMINAL_PROMPT="0",
            )

            def git(*args):
                return subprocess.run(
                    ["git", "-c", "protocol.allow=never", "-c", "core.fsmonitor=false",
                     "-c", f"core.hooksPath={os.devnull}", "-C", str(destination), *args],
                    env=git_env, check=True, text=True, capture_output=True,
                ).stdout.strip()

            actual_commit = git("rev-parse", "--verify", "HEAD")
            if actual_commit != expected_commit:
                raise RuntimeError("Offline source checkout has an unexpected HEAD")
            if git("status", "--porcelain", "--untracked-files=no"):
                raise RuntimeError("Offline source checkout has modified tracked files")
            git("fsck", "--full", "--no-reflogs")
        except BaseException:
            # This directory was exclusively created above; pre-existing paths
            # are rejected and are never removed or overwritten.
            shutil.rmtree(destination)
            raise

print(json.dumps({
    "event": "native_scale_offline_source_verified", "commit": actual_commit,
    "archive_sha256": digest, "tracked_clean": True, "git_fsck_passed": True,
    "network_clone_or_fetch_used": False,
    "fingerprint_origin": "locally_packaged_fixed_official_checkout_not_author_signature",
}))
PY_NATIVE_SOURCE
else
  if [[ ! -d "${native_vendor}/.git" ]]; then
    mkdir -p "$(dirname "${native_vendor}")"
    git clone --filter=blob:none --no-checkout \
      https://github.com/mgiant/Qwen2.5ViT-AIGVDetection.git "${native_vendor}"
  elif [[ -n "$(git -C "${native_vendor}" status --porcelain --untracked-files=no)" ]]; then
    printf '%s\n' 'Refusing to overwrite modified upstream files.' >&2
    exit 1
  fi
  git -C "${native_vendor}" fetch --depth 1 origin "${native_commit}"
  git -C "${native_vendor}" checkout --detach "${native_commit}"
fi

"${native_venv}/bin/python" - <<'PY'
import torch, torchvision, transformers, peft, decord
from transformers import AutoVideoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
print({"torch": torch.__version__, "transformers": transformers.__version__,
       "cuda_available": torch.cuda.is_available(), "gpu_count": torch.cuda.device_count()})
PY
printf '%s\n' "Environment ready: ${native_venv}" \
  'Next: use this environment to run scripts/fetch_cv_weights.py, then the native_scale adapter.'
