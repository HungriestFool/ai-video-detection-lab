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
if [[ ! -x "${native_venv}/bin/python" ]]; then
  "${native_python}" -m venv "${native_venv}"
fi
"${native_venv}/bin/python" -m pip install --upgrade pip
"${native_venv}/bin/python" -m pip install --index-url "${native_torch_index}" \
  "torch==${native_torch_version}" "torchvision==${native_torchvision_version}"
"${native_venv}/bin/python" -m pip install \
  'transformers==5.27.0' 'peft==0.22.0' 'safetensors==0.8.0' \
  'huggingface-hub==2.6.0' 'numpy==2.3.5' 'pandas==2.3.3' \
  'PyYAML==6.0.3' 'Pillow==12.0.0' 'decord==0.6.0'
"${native_venv}/bin/python" -m pip check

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

"${native_venv}/bin/python" - <<'PY'
import torch, torchvision, transformers, peft, decord
from transformers import AutoVideoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
print({"torch": torch.__version__, "transformers": transformers.__version__,
       "cuda_available": torch.cuda.is_available(), "gpu_count": torch.cuda.device_count()})
PY
printf '%s\n' "Environment ready: ${native_venv}" \
  'Next: use this environment to run scripts/fetch_cv_weights.py, then the native_scale adapter.'
