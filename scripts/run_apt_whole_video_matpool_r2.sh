#!/bin/bash
set -Eeuo pipefail
root=/mnt/AI_Video_Lab_20261209
out="$root/apt-whole-video-20261210-r2"
mkdir "$out"
exec > >(tee -a "$out/runner.log") 2>&1
export root out
trap 'code=$?; printf "%s\n" "$code" > "$out/exit-code.txt"; exit "$code"' EXIT

timeout -k 15s 10m bash -s <<'TASK'
set -Eeuo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export SETUPTOOLS_USE_DISTUTILS=stdlib AIV_REUSE_IMAGE_TORCH=1 AIDETECT_DEVICE=cuda:0
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_DEFAULT_TIMEOUT=20 PIP_RETRIES=2
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PIP_PROGRESS_BAR=off
work=$(mktemp -d /root/apt-whole-video-r2.XXXXXX)
export PIP_CACHE_DIR="$work/pip-cache"
base=$(command -v python3)
if [[ -x /root/miniconda3/envs/myconda/bin/python ]]; then
  base=/root/miniconda3/envs/myconda/bin/python
fi

stage() {
  printf '%s\n' "$1" > "$out/phase.txt"
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"
}

stage verify_inputs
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
model="$root/artifacts/models-ms/20261209-ms-03/defakerone2/preview"
printf '%s  %s\n' '1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c' "$model/model.safetensors" | sha256sum -c -

stage setup_r4_defaker
export DEFAKER_PYTHON="$base" DEFAKER_VENV="$work/defaker"
timeout -k 10s 330s bash scripts/setup_defakerone2.sh
py="$DEFAKER_VENV/bin/python"

predict() {
  "$py" -u src/aidetect/models/defakerone2.py --manifest "$1" --data-root "$work" \
    --config configs/models/defakerone2_16gb.yaml --model-path "$model" --output "$2"
}

stage infer_apt
printf '%s\n' '{"sample_id":"apt-full","dataset":"sam_demo","path":"apt-original.mp4"}' > "$out/apt-manifest.jsonl"
predict "$out/apt-manifest.jsonl" "$out/apt-scores.jsonl"
cp "$out/apt-scores.jsonl" "$out/apt-result.txt"
echo APT_WHOLE_VIDEO_COMPLETED

stage get_real_control
real_url=https://upload.wikimedia.org/wikipedia/commons/8/87/Human_connection_is_still_important_to_people_Sam_Altman.webm
if [[ -f "$root/Human_connection_is_still_important_to_people_Sam_Altman.webm" ]]; then
  cp "$root/Human_connection_is_still_important_to_people_Sam_Altman.webm" source-real.webm
else
  curl --fail --location --connect-timeout 12 --max-time 65 --max-filesize 16000000 \
    --user-agent 'AI-Video-Lab/1.0 (public WEF research control)' \
    --output source-real.webm "$real_url"
fi
sha256sum source-real.webm > "$out/real-recording.sha256"
printf '%s\n' "$real_url" 'World Economic Forum, 2024-01-18, Davos' \
  'Excerpt 00:05-00:20; original is VP9 WebM; excerpt is encoded as H.264/AAC.' > "$out/real-source.txt"
if command -v ffmpeg >/dev/null; then
  encoder=$(command -v ffmpeg)
else
  timeout 80s "$py" -m pip install --only-binary=:all: imageio-ffmpeg==0.6.0
  encoder=$("$py" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
fi
timeout 60s "$encoder" -nostdin -hide_banner -loglevel error -y -ss 5 -i source-real.webm -t 15 \
  -map 0:v:0 -map '0:a:0?' -c:v libx264 -crf 18 -preset veryfast -c:a aac -movflags +faststart sam-real-15s.mp4
"$py" -c 'import av; f=av.open("sam-real-15s.mp4"); v=f.streams.video[0]; seconds=float(v.duration * v.time_base) if v.duration else f.duration / 1000000; assert 14.8 <= seconds <= 15.2, seconds; print("Real control seconds", seconds)'
cp sam-real-15s.mp4 "$out/"
sha256sum sam-real-15s.mp4 > "$out/sam-real-15s.sha256"

stage infer_real
printf '%s\n' '{"sample_id":"sam-real-15s","dataset":"sam_demo","path":"sam-real-15s.mp4","label":0}' > "$out/real-manifest.jsonl"
predict "$out/real-manifest.jsonl" "$out/real-scores.jsonl"
cp "$out/real-scores.jsonl" "$out/real-result.txt"
stage complete
TASK
