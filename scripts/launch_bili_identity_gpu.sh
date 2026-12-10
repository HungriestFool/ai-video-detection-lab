#!/bin/bash
set -euo pipefail
umask 077
root=/mnt/AI_Video_Lab_20261209
state="$root/bili-identity-demo-20261210-r1-state"
out="$root/bili-identity-demo-20261210-r1"
assets="$root/bili-identity-assets-20261210"
work="$(mktemp -d /root/bili-identity-gpu.XXXXXX)"
mkdir "$state"
exec >>"$state/runner.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$state/exit-code.txt"' EXIT
phase() { printf '%s\n' "$1" > "$state/phase.txt"; }
phase reading_gpu
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$state/gpu.txt"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_DEFAULT_TIMEOUT=20 PIP_RETRIES=2
export PIP_NO_INPUT=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
for candidate in /root/miniconda3/envs/myconda/bin/python /root/miniconda3/bin/python /opt/conda/bin/python; do
  [[ -x "$candidate" ]] || continue
  if timeout 25 "$candidate" -c 'import sys,torch; assert sys.version_info[:2] >= (3,11); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.__version__, torch.backends.cudnn.version())'; then
    image_python="$candidate"
    break
  fi
done
: "${image_python:?No verified GPU Python in image}"
phase staging_assets
if [[ ! -f "$assets/receipt.json" ]]; then
  source_zip="$root/expanded-resume-r4-source.zip"
  printf '%s  %s\n' 1d74d31134157b58e1149ea5e570b9ac24d6e59f2ce9dce29290e014bf8d7d7d "$source_zip" | sha256sum -c -
  "$image_python" -m zipfile -e "$source_zip" "$work/source"
  helper="$work/source/scripts/library_transfer_helper/library_file_transfer.py"
  if ! timeout 165 "$image_python" "$helper" materialize "$work/assets.zip" --expected-sha256 3a0472da04fd3ba9f986036177f294419f13be11fab40ac0c3614113a70c74a6 \
    < "$root/bili-identity-assets-20261210.transfer.json" > "$work/materialize.log" 2>&1; then
    printf 'Portrait and model ZIP could not be staged.\n' >&2
    exit 5
  fi
  "$image_python" - "$work/assets.zip" "$assets" <<'PY'
from pathlib import Path
import shutil
import sys
import zipfile

archive, out = map(Path, sys.argv[1:])
expected = {"face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx", "jensen.jpg", "musk.jpg", "receipt.json"}
out.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as bundle:
    if set(bundle.namelist()) != expected or len(bundle.namelist()) != len(expected):
        raise ValueError("Unexpected files in face-model assets")
    for name in sorted(expected - {"receipt.json"}):
        temporary = out / (name + ".part")
        with bundle.open(name) as source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output)
        temporary.replace(out / name)
    (out / "receipt.json").write_bytes(bundle.read("receipt.json"))
PY
fi
phase preparing_gpu_environment
timeout 45 "$image_python" -m venv --system-site-packages "$work/env"
py="$work/env/bin/python"
timeout 360 "$py" -m pip install 'onnxruntime-gpu==1.20.1' 'opencv-python-headless==4.12.0.88' 'imageio-ffmpeg==0.6.0'
"$py" -m py_compile "$root/render_bili_identity_demo_gpu.py"
cuda_libs="$("$py" - <<'PY'
from pathlib import Path
import site
import torch

locations = [Path(torch.__file__).parent / "lib"]
for base in site.getsitepackages():
    locations.extend((Path(base) / "nvidia").glob("*/lib"))
print(":".join(str(p) for p in locations if p.is_dir()))
PY
)"
export LD_LIBRARY_PATH="$cuda_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ffmpeg="$("$py" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
phase rendering
timeout 900 "$py" "$root/render_bili_identity_demo_gpu.py" \
  --assets "$assets" --verified-inputs "$root/bili-public-inputs-20261210-r1" \
  --verified-predictions "$root/bili-ai-mv-20261210-r4/verified-results.txt" \
  --outdir "$out" --workdir "$work/profiles" --ffmpeg "$ffmpeg"
cp "$out/summary.json" "$out/verified-video-summary.txt"
cp "$out/cuda-and-references.json" "$out/gpu-proof.txt"
phase completed
