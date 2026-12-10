#!/bin/bash
# Run from a Zone 1 offline GPU job. One argument per clip, in BV_ID:duration_seconds format.
set -euo pipefail
umask 077
if [[ $# -lt 2 || ! "$1" =~ ^bili-ai-mv-[a-z0-9-]+$ ]]; then
  printf 'Usage: %s bili-ai-mv-RUN BV_ID:DURATION [BV_ID:DURATION ...]\n' "$0" >&2
  exit 64
fi
run_id="$1"
shift
declare -A seen=()
for clip in "$@"; do
  if [[ ! "$clip" =~ ^(BV[a-zA-Z0-9]{10}):([1-9][0-9]*)$ ]]; then
    printf 'Invalid clip argument %s\n' "$clip" >&2
    exit 64
  fi
  id="${BASH_REMATCH[1]}"
  if [[ "${seen[$id]:-}" ]]; then
    printf 'Duplicate BV ID %s\n' "$id" >&2
    exit 64
  fi
  seen[$id]=1
done
root=/mnt/AI_Video_Lab_20261209
out="$root/$run_id"
mkdir "$out"
mkdir "$out/inputs"
exec >>"$out/runner.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$out/exit-code.txt"' EXIT
phase() { printf '%s\n' "$1" > "$out/phase.txt"; }
work="$(mktemp -d /root/bili-ai-mv.XXXXXX)"
source_zip="$root/expanded-resume-r4-source.zip"
weight_root="$root/artifacts/models-ms/20261209-ms-03/defakerone2"
phase verifying_source
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$out/gpu.txt"
printf '%s  %s\n' 1d74d31134157b58e1149ea5e570b9ac24d6e59f2ce9dce29290e014bf8d7d7d "$source_zip" | sha256sum -c -
python3 -m zipfile -e "$source_zip" "$work/code"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_DEFAULT_TIMEOUT=15 PIP_RETRIES=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PYTHONUNBUFFERED=1
cd "$work/code"
export AIV_REUSE_IMAGE_TORCH=1 AIDETECT_DEVICE=cuda:0
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_DEFAULT_TIMEOUT=20 PIP_RETRIES=2
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 PYTHONUNBUFFERED=1
phase selecting_image_python
unset SETUPTOOLS_USE_DISTUTILS
image_probe='import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 13), sys.version; import torch; import torchvision; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); torch.zeros(1, device="cuda", dtype=torch.bfloat16); print(sys.executable, sys.version, torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))'
candidates=(
  /root/miniconda3/envs/myconda/bin/python /root/miniconda3/bin/python /opt/conda/bin/python
  "$(command -v python3.12 || true)" "$(command -v python3.11 || true)"
  "$(command -v python || true)" "$(command -v python3 || true)"
)
for root_dir in /root/miniconda3/envs /root/anaconda3/envs /opt/conda/envs; do
  if [[ -d "$root_dir" ]]; then
    while IFS= read -r candidate; do candidates+=("$candidate"); done \
      < <(find "$root_dir" -maxdepth 3 -path '*/bin/python' -print)
  fi
done
DEFAKER_PYTHON=
for candidate in "${candidates[@]}"; do
  [[ -x "$candidate" ]] || continue
  printf 'Checking image Python %s\n' "$candidate"
  if timeout 20 "$candidate" -c "$image_probe"; then
    DEFAKER_PYTHON="$candidate"
    break
  fi
  if "$candidate" -c 'import sys; assert sys.version_info[:2] == (3, 11)' 2>/dev/null &&
      SETUPTOOLS_USE_DISTUTILS=stdlib timeout 20 "$candidate" -c "$image_probe"; then
    export SETUPTOOLS_USE_DISTUTILS=stdlib
    DEFAKER_PYTHON="$candidate"
    break
  fi
done
if [[ -z "$DEFAKER_PYTHON" ]]; then
  printf 'No image Python passed the CUDA BF16 probe.\n' >&2
  exit 3
fi
export DEFAKER_PYTHON DEFAKER_VENV="$work/defaker"
(
  set -e
  if [[ -n "${AIV_BILI_INPUT_DIR:-}" ]]; then
    for clip in "$@"; do
      id="${clip%%:*}"
      source="$AIV_BILI_INPUT_DIR/$id.mp4"
      if [[ -s "$source" ]]; then
        cp "$source" "$work/$id.mp4"
        printf 'downloaded\n' > "$out/$id-download-status.txt"
      else
        printf 'no_verified_local_media\n' > "$out/$id-download-status.txt"
      fi
    done
    exit 0
  fi
  timeout 35 "$DEFAKER_PYTHON" -m venv "$work/media-venv"
  timeout 75 "$work/media-venv/bin/python" -m pip install --quiet yt-dlp
  downloader="$work/media-venv/bin/yt-dlp"
  "$downloader" --version > "$out/downloader-version.txt"
  format='bv[height=720][ext=mp4]/b[height=720][ext=mp4]/bv[height<=1080][ext=mp4]/b[height<=1080][ext=mp4]'
  pids=()
  for clip in "$@"; do
    id="${clip%%:*}"
    url="https://www.bilibili.com/video/$id/?p=1"
    (
      if timeout 155 "$downloader" --ignore-config --no-playlist --no-progress \
        --socket-timeout 12 --retries 1 --fragment-retries 1 \
        -f "$format" -o "$work/$id.mp4" "$url"; then
        printf 'downloaded\n' > "$out/$id-download-status.txt"
      else
        rc=$?
        printf 'download_failed %s\n' "$rc" > "$out/$id-download-status.txt"
      fi
    ) > "$out/$id-download.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
) > "$out/acquisition.log" 2>&1 &
acquisition_pid=$!
phase preparing_cuda
timeout 240 bash scripts/setup_defakerone2.sh
py="$DEFAKER_VENV/bin/python"
"$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))'
model_file="$weight_root/preview/model.safetensors"
if [[ ! -f "$model_file" ]]; then model_file="$weight_root/model.safetensors"; fi
printf '%s  %s\n' 1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c "$model_file" | sha256sum -c -
if ! wait "$acquisition_pid"; then
  phase acquisition_environment_failed
  exit 4
fi
phase validating_inputs
"$py" - "$work" "$out" "$@" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import av

work, out = map(Path, sys.argv[1:3])


def validate_download(bvid, expected_seconds):
    status = out / f"{bvid}-download-status.txt"
    if not status.exists() or status.read_text().strip() != "downloaded":
        raise ValueError("download did not complete")
    source = work / f"{bvid}.mp4"
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        seconds = container.duration / av.time_base
        if abs(seconds - expected_seconds) > 2:
            raise ValueError(f"duration {seconds:.3f}s, expected {expected_seconds}s")
        metadata = {
            "duration_s": seconds,
            "width": stream.codec_context.width,
            "height": stream.codec_context.height,
            "fps": str(stream.average_rate),
            "source_frames": stream.frames or None,
            "codec": stream.codec_context.name,
            "size_bytes": source.stat().st_size,
        }
    if not metadata["width"] or not metadata["height"]:
        raise ValueError("the media has no usable video dimensions")
    with source.open("rb") as handle:
        metadata["sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    creator_dir = os.environ.get("AIV_BILI_INPUT_DIR")
    if creator_dir:
        original = json.loads((Path(creator_dir) / f"{bvid}.receipt.json").read_text())
        if (
            original["sample_id"] != bvid
            or original["sha256"] != metadata["sha256"]
            or original["size_bytes"] != metadata["size_bytes"]
        ):
            raise ValueError("creator input receipt does not match video content")
        metadata["media_source_url"] = original["creator_release"]
    destination = out / "inputs" / source.name
    temporary = destination.with_suffix(".mp4.part")
    shutil.copyfile(source, temporary)
    with temporary.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError("NAS copy hash mismatch")
    temporary.replace(destination)
    metadata.update(
        sample_id=bvid,
        source_url=f"https://www.bilibili.com/video/{bvid}/",
        source_part=1,
        path=str(destination),
    )
    return metadata


with (out / "manifest.jsonl").open("w") as manifest, (
    out / "input-receipts.jsonl"
).open("w") as receipts:
    for clip in sys.argv[3:]:
        bvid, expected = clip.split(":")
        try:
            metadata = validate_download(bvid, int(expected))
        except (OSError, ValueError, IndexError, KeyError, TypeError) as error:
            receipts.write(json.dumps({"sample_id": bvid, "error": str(error)}) + "\n")
            continue
        receipts.write(json.dumps(metadata) + "\n")
        manifest.write(
            json.dumps(
                {
                    "sample_id": bvid,
                    "path": metadata["path"],
                    "label": None,
                    "dataset": "bilibili-ai-mv-spot-check",
                }
            )
            + "\n"
        )
PY
if [[ ! -s "$out/manifest.jsonl" ]]; then
  phase no_verified_inputs
  exit 2
fi
phase scoring
timeout 360 "$py" src/aidetect/models/defakerone2.py \
  --config configs/models/defakerone2_16gb.yaml --device cuda:0 --dtype bfloat16 \
  --model-path "$weight_root" --manifest "$out/manifest.jsonl" \
  --output "$out/defakerone2.jsonl"
cp "$out/defakerone2.jsonl" "$out/predictions.txt"
"$py" - "$out" "$@" <<'PY'
from collections import Counter
import json
import math
from pathlib import Path
import sys

out = Path(sys.argv[1])
expected = [clip.split(":")[0] for clip in sys.argv[2:]]
receipts = {item["sample_id"]: item for item in map(json.loads, (out / "input-receipts.jsonl").read_text().splitlines())}
rows = list(map(json.loads, (out / "defakerone2.jsonl").read_text().splitlines()))
counts = Counter(row["sample_id"] for row in rows)
results = {row["sample_id"]: row for row in rows}
all_valid = set(counts).issubset(expected)
with (out / "verified-results.txt").open("w") as handle:
    for bvid in expected:
        row = results.get(bvid)
        source = receipts[bvid]
        score = row.get("score_fake") if row else None
        valid = (
            "error" not in source
            and counts[bvid] == 1
            and not row.get("error")
            and isinstance(score, (int, float))
            and math.isfinite(score)
            and 0 <= score <= 1
            and row.get("pred_label") == int(score >= 0.5)
        )
        all_valid &= valid
        handle.write(json.dumps({"source": source, "prediction": row, "valid": valid, "row_count": counts[bvid]}) + "\n")
sys.exit(0 if all_valid else 2)
PY
phase completed
