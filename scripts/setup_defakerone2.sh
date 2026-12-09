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
"${DEF_PYTHON}" -m venv "${DEF_ENV_PATH}"
"${DEF_ENV_PATH}/bin/python" -m pip install --upgrade 'pip>=25,<27'
"${DEF_ENV_PATH}/bin/python" -m pip install \
  "torch==${DEF_TORCH_VERSION}" "torchvision==${DEF_TORCHVISION_VERSION}" \
  --index-url "${DEF_TORCH_INDEX}"
"${DEF_ENV_PATH}/bin/python" -m pip install \
  'transformers==5.2.0' 'accelerate==1.12.0' 'av==16.0.1' \
  'numpy==2.2.6' 'Pillow==11.3.0' 'PyYAML==6.0.3'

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
