#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export SETUPTOOLS_USE_DISTUTILS=stdlib

root=/mnt/AI_Video_Lab_20261209
output="$root/apt-face-demo-20261210"
bundle="$root/apt-face-demo-gpu-20261210.zip"
runtime=$(mktemp -d /root/apt-face-demo-20261210.XXXXXX)
mkdir -p "$output"
exec > >(tee -a "$output/gpu.log") 2>&1
cd "$runtime"
unzip -q "$bundle"
printf '%s\n' '041ac9ef9ee0b822a04d68889e0dd5d7fe2598d5fb79b873525b5dfaf6755d1a  input.mp4' | sha256sum -c -
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m venv --system-site-packages "$runtime/python"
py="$runtime/python/bin/python"
"$py" -c 'import torch, torchvision; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name())'
"$py" -m pip install --disable-pip-version-check --quiet transformers==5.2.0 accelerate==1.12.0 av==16.0.1 opencv-python-headless==4.12.0.88 Pillow==11.3.0 PyYAML==6.0.3
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    apt-get update -qq
    apt-get install -y -qq ffmpeg
fi

model=''
while IFS= read -r -d '' checkpoint; do
    if [[ $(stat -c '%s' "$checkpoint") == 4426558864 ]]; then
        if printf '%s  %s\n' '1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c' "$checkpoint" | sha256sum -c -; then
            model=$(dirname "$checkpoint")
            break
        fi
    fi
done < <(find "$root/artifacts/models-ms/20261209-ms-03/defakerone2" -maxdepth 3 -type f -name model.safetensors -print0)
test -n "$model"

"$py" -u scripts/render_apt_face_demo.py --device cuda:0 --video input.mp4 \
    --sam assets/sam.jpg --dario assets/dario.jpg --assets assets --font assets/apt-face-labels.otf \
    --outdir "$output/gpu" --defaker-config configs/models/defakerone2_16gb.yaml --defaker-model "$model"
"$py" scripts/verify_apt_face_demo.py "$output/gpu" input.mp4 > "$output/gpu-validation.json.tmp"
mv "$output/gpu-validation.json.tmp" "$output/gpu-validation.json"
sha256sum "$output/gpu/preview.mp4"
printf '%s\n' 'APT_GPU_VALIDATION_COMPLETE'
