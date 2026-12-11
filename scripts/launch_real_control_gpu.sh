#!/bin/bash
# Run inside a MatPool Zone 1 PyTorch 2.6 GPU offline job.
set -euo pipefail
umask 077
root=/mnt/AI_Video_Lab_20261209
run_id="$1"
if [[ ! "$run_id" =~ ^real-control-[0-9]{8}-r[0-9]+$ ]]; then
  printf 'Invalid real-control run ID\n' >&2
  exit 2
fi
out="$root/$run_id"
state="$root/$run_id-state"
mkdir "$state"
exec >>"$state/runner.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$state/exit-code.txt"' EXIT
phase() { printf '%s\n' "$1" > "$state/phase.txt"; }
phase reading_gpu
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$state/gpu.txt"
work="$(mktemp -d /root/real-control.XXXXXX)"
bundle="$root/expanded-resume-r4-source.zip"
printf '%s  %s\n' 1d74d31134157b58e1149ea5e570b9ac24d6e59f2ce9dce29290e014bf8d7d7d "$bundle" | sha256sum -c -
python3 -m zipfile -e "$bundle" "$work/code"
cd "$work/code"

export AIV_REUSE_IMAGE_TORCH=1 AIDETECT_DEVICE=cuda:0
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_DEFAULT_TIMEOUT=20 PIP_RETRIES=2 PYTHONUNBUFFERED=1
unset SETUPTOOLS_USE_DISTUTILS
image_probe='import sys; assert (3,11) <= sys.version_info[:2] <= (3,13); import torch; import torchvision; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__)'
image_python=""
for candidate in /root/miniconda3/envs/myconda/bin/python /root/miniconda3/bin/python /opt/conda/bin/python "$(command -v python3)"; do
  [[ -x "$candidate" ]] || continue
  if timeout 25 "$candidate" -c "$image_probe"; then
    image_python="$candidate"
    break
  fi
  if SETUPTOOLS_USE_DISTUTILS=stdlib timeout 25 "$candidate" -c "$image_probe"; then
    export SETUPTOOLS_USE_DISTUTILS=stdlib
    image_python="$candidate"
    break
  fi
done
test -n "$image_python"

model="$root/artifacts/models-ms/20261209-ms-03/defakerone2"
weight="$model/preview/model.safetensors"
if [[ ! -f "$weight" ]]; then weight="$model/model.safetensors"; fi
(printf '%s  %s\n' 1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c "$weight" | sha256sum -c -) &
weight_check_pid=$!
phase preparing_cuda
export DEFAKER_PYTHON="$image_python" DEFAKER_VENV="$work/defaker"
timeout 245 bash scripts/setup_defakerone2.sh
py="$DEFAKER_VENV/bin/python"
timeout 150 "$py" -m pip install --only-binary=:all: \
  'imageio-ffmpeg==0.6.0' 'onnxruntime-gpu==1.20.2' 'opencv-python-headless==4.12.0.88'

phase verifying_assets
wait "$weight_check_pid"
font="$work/NotoSansCJKsc-Regular.otf"
system_font=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
if [[ -s "$system_font" ]]; then
  font="$system_font"
else
  url_path=notofonts/noto-cjk
  file_path=Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf
  if ! curl --fail --location --silent --show-error --connect-timeout 8 --max-time 45 \
      "https://cdn.jsdelivr.net/gh/$url_path@Sans2.004/$file_path" -o "$font"; then
    if ! curl --fail --location --silent --show-error --connect-timeout 8 --max-time 45 \
        "https://raw.githubusercontent.com/$url_path/Sans2.004/$file_path" -o "$font"; then
      (
        cd "$work"
        timeout 70 apt-get download fonts-noto-cjk
        dpkg-deb -x fonts-noto-cjk_*.deb apt-fonts
      )
      font="$work/apt-fonts$system_font"
    fi
  fi
fi
sha256sum "$font" > "$state/font-sha256.txt"

cuda_libs="$("$py" - <<'PY'
from pathlib import Path
import site
import torch

locations = [Path(torch.__file__).parent / "lib"]
for base in site.getsitepackages():
    locations.extend((Path(base) / "nvidia").glob("*/lib"))
print(":".join(str(path) for path in locations if path.is_dir()))
PY
)"
export LD_LIBRARY_PATH="$cuda_libs:${LD_LIBRARY_PATH:-}"

phase scoring_and_rendering
official_media='https://iprsoftwaremedia.com/219/files/202612/0bbef51704a006345ae616a5d441d7ca/6b104e453d63326c3d4d51ab_nvidia-ceo-jensen-huang-gtc-dc-appearance/nvidia-ceo-jensen-huang-gtc-dc-appearance.mp4'
official_page='https://nvidianews.nvidia.com/file/nvidia-ceo-jensen-huang-gtc-dc-appearance'
media_source="${2:-$official_media}"
start="${3:-52}"
duration="${4:-24}"
export PYTHONPATH="$work/code/src"
timeout 600 "$py" "$root/run_real_control_gpu.py" \
  --source "$media_source" --source-page "$official_page" \
  --start "$start" --duration "$duration" --assets "$root/bili-identity-assets-20261210" \
  --model "$model" --config "$work/code/configs/models/defakerone2_16gb.yaml" \
  --font "$font" --profiles "$work/profiles" --out "$out"
phase completed
