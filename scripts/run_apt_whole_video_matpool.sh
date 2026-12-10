#!/bin/bash
set -Eeuo pipefail

root=/mnt/AI_Video_Lab_20261209
out="$root/apt-whole-video-20261210-r1"
mkdir "$out"
exec > >(tee -a "$out/runner.log") 2>&1
export root out
trap 'code=$?; printf "%s\n" "$code" > "$out/exit-code.txt"; exit "$code"' EXIT

timeout --kill-after=15s 13m bash -s <<'TASK'
set -Eeuo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export SETUPTOOLS_USE_DISTUTILS=stdlib PYTHONUNBUFFERED=1

work=$(mktemp -d /root/apt-whole-video-r1.XXXXXX)
base=$(command -v python3)
if [[ -x /root/miniconda3/envs/myconda/bin/python ]]; then
  base=/root/miniconda3/envs/myconda/bin/python
fi

apt_sha=041ac9ef9ee0b822a04d68889e0dd5d7fe2598d5fb79b873525b5dfaf6755d1a
apt=''
for src in "$root"/*BV1pgao6yE37*.mp4 "$root/apt-original.mp4"; do
  [[ -f "$src" ]] || continue
  if printf '%s  %s\n' "$apt_sha" "$src" | sha256sum -c -; then
    apt="$src"
    break
  fi
done
test -n "$apt"
cp "$apt" "$work/apt-original.mp4"
cd "$work"
printf '%s  %s\n' "$apt_sha" apt-original.mp4 | sha256sum -c -
sha256sum apt-original.mp4 > "$out/apt-source.sha256"

bundle="$root/expanded-resume-r4-source.zip"
printf '%s  %s\n' '1d74d31134157b58e1149ea5e570b9ac24d6e59f2ce9dce29290e014bf8d7d7d' "$bundle" | sha256sum -c -
"$base" -m zipfile -e "$bundle" .
test -f src/aidetect/models/defakerone2.py
test -f configs/models/defakerone2_16gb.yaml

model=''
while IFS= read -r -d '' weight; do
  if [[ $(stat -c '%s' "$weight") == 4426558864 ]] && printf '%s  %s\n' '1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c' "$weight" | sha256sum -c -; then
    model=$(dirname "$weight")
    break
  fi
done < <(find "$root/artifacts/models-ms/20261209-ms-03/defakerone2" -maxdepth 3 -type f -name model.safetensors -print0)
test -n "$model"

"$base" -m venv --system-site-packages "$work/python"
py="$work/python/bin/python"
"$py" -c 'import torch, torchvision; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))'
"$py" -m pip install --disable-pip-version-check --quiet transformers==5.2.0 accelerate==1.12.0 av==16.0.1 PyYAML==6.0.3

predict() {
  "$py" -u src/aidetect/models/defakerone2.py --manifest "$1" --data-root "$work" \
    --config configs/models/defakerone2_16gb.yaml --model-path "$model" --output "$2"
}

printf '%s\n' '{"sample_id":"apt-full","dataset":"sam_demo","path":"apt-original.mp4"}' > "$out/apt-manifest.jsonl"
predict "$out/apt-manifest.jsonl" "$out/apt-scores.jsonl"
echo APT_WHOLE_VIDEO_COMPLETED

if ! timeout 150s "$py" -m pip install --disable-pip-version-check --quiet yt-dlp imageio-ffmpeg; then
  echo REAL_CONTROL_DEPENDENCY_INSTALL_FAILED
  exit 4
fi
mkdir "$work/bin"
ln -s "$("$py" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$work/bin/ffmpeg"
if ! timeout 150s "$py" -m yt_dlp --no-playlist --no-progress --socket-timeout 12 --retries 1 \
    --ffmpeg-location "$work/bin" --download-sections '*00:13:50-00:14:05' --force-keyframes-at-cuts \
    -f 'bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]' \
    --merge-output-format mp4 -o 'sam-real-15s.%(ext)s' 'https://www.youtube.com/watch?v=DB9mjd-65gw'; then
  echo REAL_CONTROL_SOURCE_DOWNLOAD_FAILED
  exit 5
fi
"$py" -c 'import av; f=av.open("sam-real-15s.mp4"); v=f.streams.video[0]; seconds=float(v.duration * v.time_base) if v.duration else f.duration / 1000000; assert 14.8 <= seconds <= 15.2, seconds; print("Official control video seconds", seconds)'
cp sam-real-15s.mp4 "$out/"
sha256sum sam-real-15s.mp4 > "$out/sam-real-15s.sha256"

printf '%s\n' '{"sample_id":"sam-real-15s","dataset":"sam_demo","path":"sam-real-15s.mp4","label":0}' > "$out/real-manifest.jsonl"
predict "$out/real-manifest.jsonl" "$out/real-scores.jsonl"
echo REAL_WHOLE_VIDEO_COMPLETED
TASK
