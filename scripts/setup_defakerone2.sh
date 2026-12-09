#!/usr/bin/env bash
# Dedicated environment; no model weights or datasets are downloaded here.
set -euo pipefail

DEF_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DEF_ENV_PATH="${DEFAKER_VENV:-${DEF_PROJECT_ROOT}/.venvs/defakerone2}"
DEF_PYTHON="${DEFAKER_PYTHON:-python3}"
DEF_TORCH_INDEX="${DEFAKER_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
DEF_TORCH_VERSION="${DEFAKER_TORCH_VERSION:-2.9.0}"
DEF_TORCHVISION_VERSION="${DEFAKER_TORCHVISION_VERSION:-0.24.0}"

# For older drivers, select a matched official pair and wheel index together,
# e.g. 2.6.0 / 0.21.0 / https://download.pytorch.org/whl/cu118.

"${DEF_PYTHON}" -c 'import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 13), "Use Python 3.11-3.13 (3.12 recommended)"'
DEF_REQUIREMENTS=(
  'transformers==5.2.0' 'accelerate==1.12.0' 'av==16.0.1' \
  'numpy==2.2.6' 'Pillow==11.3.0' 'PyYAML==6.0.3'
)
if [[ "${AIV_REUSE_IMAGE_TORCH:-0}" == 1 ]]; then
  DEF_REUSE_HELPER="${DEF_PROJECT_ROOT}/scripts/image_torch_reuse.py"
  "${DEF_PYTHON}" "${DEF_REUSE_HELPER}" prepare --venv "${DEF_ENV_PATH}" \
    --device "${AIDETECT_DEVICE:-cuda:0}"
  # Force only the small HF stack into this venv. Never apply --ignore-installed
  # to the full dependency set: that would redownload the inherited Torch stack.
  "${DEF_ENV_PATH}/bin/python" -m pip install --only-binary=:all: --no-deps --ignore-installed \
    'transformers==5.2.0' 'huggingface-hub>=1.3.0,<2.0' 'tokenizers>=0.22.0,<=0.23.0'
  "${DEF_ENV_PATH}/bin/python" -m pip install --only-binary=:all: --dry-run \
    --report "${DEF_ENV_PATH}/reuse-install-plan.json" \
    -c "${DEF_ENV_PATH}/image-torch-constraints.txt" "${DEF_REQUIREMENTS[@]}"
  "${DEF_ENV_PATH}/bin/python" "${DEF_REUSE_HELPER}" check-plan \
    --report "${DEF_ENV_PATH}/reuse-install-plan.json"
  "${DEF_ENV_PATH}/bin/python" -m pip install --only-binary=:all: \
    --report "${DEF_ENV_PATH}/reuse-install-report.json" \
    -c "${DEF_ENV_PATH}/image-torch-constraints.txt" "${DEF_REQUIREMENTS[@]}"
  "${DEF_ENV_PATH}/bin/python" "${DEF_REUSE_HELPER}" check-plan \
    --report "${DEF_ENV_PATH}/reuse-install-report.json"
  "${DEF_ENV_PATH}/bin/python" "${DEF_REUSE_HELPER}" verify-stack \
    --venv "${DEF_ENV_PATH}" --transformers-version 5.2.0 --required "${DEF_REQUIREMENTS[@]}"
else
  "${DEF_PYTHON}" -m venv "${DEF_ENV_PATH}"
  "${DEF_ENV_PATH}/bin/python" -m pip install --upgrade 'pip>=25,<27'
  "${DEF_ENV_PATH}/bin/python" -m pip install \
    "torch==${DEF_TORCH_VERSION}" "torchvision==${DEF_TORCHVISION_VERSION}" \
    --index-url "${DEF_TORCH_INDEX}"
  "${DEF_ENV_PATH}/bin/python" -m pip install "${DEF_REQUIREMENTS[@]}"
fi

"${DEF_ENV_PATH}/bin/python" - <<'PY'
import importlib.metadata
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.video_utils import VideoMetadata
for package in ('torch', 'torchvision', 'transformers', 'accelerate', 'av', 'numpy', 'Pillow', 'PyYAML'):
    print(f'{package}=={importlib.metadata.version(package)}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
print('Qwen3.5 class import passed; no checkpoint has been loaded.')
PY

"${DEF_ENV_PATH}/bin/python" "${DEF_PROJECT_ROOT}/src/aidetect/models/defakerone2.py" --help
printf '\nEnvironment ready: %s\n' "${DEF_ENV_PATH}"
