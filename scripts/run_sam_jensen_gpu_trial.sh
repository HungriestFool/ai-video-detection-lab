#!/bin/bash
# GPU-only DefakerOne2 whole-video trial. Run as a MatPool Zone 1 offline job.
set -euo pipefail
umask 077
root=/mnt/AI_Video_Lab_20261209
out="$root/sam-jensen-gpu-20261210-r1"
inputs="$root/sam-jensen-demo-inputs"
mkdir "$out"
mkdir -p "$inputs"
exec >>"$out/runner.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$out/exit-code.txt"' EXIT
phase() { printf '%s\n' "$1" > "$out/phase.txt"; }
work="$(mktemp -d /root/sam-jensen-gpu.XXXXXX)"
source_zip="$root/expanded-resume-r4-source.zip"
weight_root="$root/artifacts/models-ms/20261209-ms-03/defakerone2"
sam_url='https://video.twimg.com/amplify_video/1973067439198867456/vid/avc1/1280x720/8WBsT7Zrsuw2Djie.mp4'
sam_hash='8e581c6b3bea6e0cb6356153872f0902d1809e664f64de2607631010d1bc2982'
phase preparing
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$out/gpu.txt"
printf '%s  %s\n' 1d74d31134157b58e1149ea5e570b9ac24d6e59f2ce9dce29290e014bf8d7d7d "$source_zip" | sha256sum -c -
python3 -m zipfile -e "$source_zip" "$work/code"
(
  if printf '%s  %s\n' "$sam_hash" "$inputs/sam-sora2-720p.mp4" | sha256sum -c --status; then exit 0; fi
  if curl --fail --silent --show-error --location --connect-timeout 12 --max-time 60 "$sam_url" -o "$work/sam.mp4" &&
      printf '%s  %s\n' "$sam_hash" "$work/sam.mp4" | sha256sum -c -; then
    cp "$work/sam.mp4" "$inputs/sam-sora2-720p.mp4.part"
    mv "$inputs/sam-sora2-720p.mp4.part" "$inputs/sam-sora2-720p.mp4"
  fi
) > "$out/sam-transfer.txt" 2>&1 &
transfer_pid=$!
cd "$work/code"
export AIV_REUSE_IMAGE_TORCH=1 AIDETECT_DEVICE=cuda:0 SETUPTOOLS_USE_DISTUTILS=stdlib
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_DEFAULT_TIMEOUT=20 PIP_RETRIES=2
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PYTHONUNBUFFERED=1
export DEFAKER_PYTHON=python3 DEFAKER_VENV="$work/defaker"
phase preparing_cuda
timeout 240 bash scripts/setup_defakerone2.sh
py="$DEFAKER_VENV/bin/python"
"$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))'
model_file="$weight_root/preview/model.safetensors"
if [[ ! -f "$model_file" ]]; then model_file="$weight_root/model.safetensors"; fi
printf '%s  %s\n' 1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c "$model_file" | sha256sum -c -
wait "$transfer_pid"
phase scoring
score() {
  local id="$1" video="$2" label="$3" url="$4"
  "$py" - "$id" "$video" "$label" "$url" "$out" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import av

sample_id, path_arg, label, url, out_arg = sys.argv[1:]
path = Path(path_arg)
out = Path(out_arg)
with av.open(str(path)) as container:
    stream = container.streams.video[0]
    metadata = dict(
        width=stream.codec_context.width, height=stream.codec_context.height,
        fps=str(stream.average_rate), frames=stream.frames or None,
        duration_s=container.duration / av.time_base, size_bytes=path.stat().st_size,
    )
with path.open("rb") as handle:
    metadata["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
metadata.update(sample_id=sample_id, source_url=url)
(out / f"{sample_id}-source.txt").write_text(json.dumps(metadata) + "\n")
sample = dict(sample_id=sample_id, path=str(path), label=json.loads(label), dataset="demo-spot-check")
(out / f"{sample_id}-manifest.jsonl").write_text(json.dumps(sample) + "\n")
PY
  timeout 150 "$py" src/aidetect/models/defakerone2.py \
    --config configs/models/defakerone2_16gb.yaml --device cuda:0 --dtype bfloat16 \
    --model-path "$weight_root" --manifest "$out/$id-manifest.jsonl" \
    --output "$out/$id-scores.jsonl"
  cp "$out/$id-scores.jsonl" "$out/$id-result.txt"
}
rc=0
if printf '%s  %s\n' "$sam_hash" "$inputs/sam-sora2-720p.mp4" | sha256sum -c --status; then
  (set -e; score sam-sora2 "$inputs/sam-sora2-720p.mp4" 1 'https://x.com/OpenAI/status/1973075422058623274')
else
  printf 'Sam input is absent or failed verification.\n' > "$out/sam-input-error.txt"
  rc=2
fi
if [[ -s "$inputs/jensen-BV1VRHr6AEZ6.mp4" ]]; then
  (set -e; score jensen-tour "$inputs/jensen-BV1VRHr6AEZ6.mp4" null 'https://www.bilibili.com/video/BV1VRHr6AEZ6/')
else
  printf 'Jensen input is absent. Expected a direct copy of BV1VRHr6AEZ6.\n' > "$out/jensen-input-error.txt"
  rc=2
fi
if [[ "$rc" == 0 ]]; then phase completed; else phase partial_missing_input; fi
exit "$rc"
