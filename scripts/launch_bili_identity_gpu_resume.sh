#!/bin/bash
set -euo pipefail
umask 077
root=/mnt/AI_Video_Lab_20261209
run_id="${1:-bili-identity-demo-20261211-r6}"
if [[ ! "$run_id" =~ ^bili-identity-demo-[0-9]{8}-r[0-9]+$ ]]; then
  printf 'Invalid identity demo run ID\n' >&2
  exit 2
fi
state="$root/$run_id-state"
out="$root/$run_id"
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
parts="$root/bili-identity-transfer-parts-20261210"
if [[ ! -f "$assets/receipt.json" && -d "$parts" ]]; then
  "$image_python" - "$parts" "$assets" <<'PARTS'
import base64
import binascii
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import zipfile

parts, out = map(Path, sys.argv[1:])
files = [parts / f"bili-face-assets-{i:03d}.txt" for i in range(28)]
if all(f.is_file() for f in files):
    with TemporaryDirectory() as scratch:
        encoded = b"".join(f.read_bytes() for f in files)
        try:
            data = base64.b64decode(encoded)
        except binascii.Error:
            data = b""
        if hashlib.sha256(data).hexdigest() != "3a0472da04fd3ba9f986036177f294419f13be11fab40ac0c3614113a70c74a6":
            print("Transfer parts are not yet a verified archive", flush=True)
        else:
            source = Path(scratch) / "bundle.zip"
            source.write_bytes(data)
            names = {"face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx", "jensen.jpg", "musk.jpg", "receipt.json"}
            out.mkdir(exist_ok=True)
            with zipfile.ZipFile(source) as archive:
                if set(archive.namelist()) != names or len(archive.namelist()) != len(names):
                    raise ValueError("Unexpected transfer members")
                for name in sorted(names - {"receipt.json"}) + ["receipt.json"]:
                    target = out / name
                    temporary = target.with_suffix(target.suffix + ".verified-part")
                    with archive.open(name) as reader, temporary.open("wb") as writer:
                        shutil.copyfileobj(reader, writer)
                    temporary.replace(target)
            print("Verified asset archive assembled from NAS", flush=True)
PARTS
fi
if [[ ! -f "$assets/receipt.json" ]]; then
  "$image_python" - "$root" "$assets" <<'PY'
from pathlib import Path
import hashlib
import json
import shutil
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

root, out = map(Path, sys.argv[1:])
receipt = root / "bili-identity-receipt.json"
records = json.loads(receipt.read_text())["files"]
expected = {"jensen.jpg", "musk.jpg", "face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"}
if set(records) != expected:
    raise SystemExit("Unexpected face-demo asset manifest")
out.mkdir(exist_ok=True)
for name in sorted(expected):
    target = out / name
    entry = records[name]
    if target.is_file() and target.stat().st_size == entry["size_bytes"]:
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]:
                continue
    source = root / f"bili-identity-{name}"
    temporary = out / (name + ".part")
    if source.is_file() and source.stat().st_size == entry["size_bytes"]:
        with source.open("rb") as stream:
            local_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if local_sha != entry["sha256"]:
            source = None
    else:
        source = None
    if source is not None:
        shutil.copyfile(source, temporary)
    else:
        urls = {"jensen.jpg":"https://iprsoftwaremedia.com/219/files/202604/f0e9efa72f909f3f08cdd0a48ff92880/69e6b9293d633260eec67804_jensen-1920x1920/jensen-1920x1920_6a7e6ad5-c215-4503-b70d-fe6e5e9de205-prv.jpg","musk.jpg":"https://upload.wikimedia.org/wikipedia/commons/3/34/Elon_Musk_Royal_Society_%28crop2%29.jpg","face_detection_yunet_2023mar.onnx":"https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx","face_recognition_sface_2021dec.onnx":"https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"}
        print(f"Fetching public asset {name}", flush=True)
        if name == "face_recognition_sface_2021dec.onnx":
            from concurrent.futures import ThreadPoolExecutor, as_completed
            from subprocess import DEVNULL, run
            from tempfile import TemporaryDirectory

            candidates = [
                ("hugging-face-mirror", "https://hf-mirror.com/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"),
                ("opencv-github-lfs", "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"),
            ]
            with TemporaryDirectory(prefix="sface-download-") as scratch:
                def fetch(candidate):
                    label, url = candidate
                    dest = Path(scratch) / label
                    result = run(["curl", "--location", "--fail", "--silent",
                                  "--connect-timeout", "12", "--max-time", "95",
                                  "--retry", "1", "--retry-max-time", "105",
                                  "--max-filesize", str(entry["size_bytes"]),
                                  "--output", str(dest), url], stdout=DEVNULL)
                    if result.returncode or not dest.is_file() or dest.stat().st_size != entry["size_bytes"]:
                        return label, None, f"curl={result.returncode}"
                    with dest.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                            return label, None, "hash mismatch"
                    return label, dest, "verified"

                verified = False
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for item in as_completed([pool.submit(fetch, candidate) for candidate in candidates]):
                        label, path, outcome = item.result()
                        print(f"SFace {label}: {outcome}", flush=True)
                        if path is not None and not verified:
                            shutil.copyfile(path, temporary)
                            verified = True
                if not verified:
                    raise SystemExit("SFace not staged from either public route")
        else:
            request = Request(urls[name], headers={"User-Agent": "ai-video-detection-lab/1.0"})
            try:
                with urlopen(request, timeout=25) as stream, temporary.open("wb") as dest:
                    size = 0
                    while block := stream.read(1024 * 1024):
                        size += len(block)
                        if size > entry["size_bytes"]:
                            raise SystemExit(f"Public asset exceeds known size: {name}")
                        dest.write(block)
            except HTTPError as error:
                raise SystemExit(f"Public asset {name}: HTTP {error.code}") from None
            except (OSError, URLError) as error:
                raise SystemExit(f"Public asset {name}: {error}") from None
    with temporary.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if temporary.stat().st_size != entry["size_bytes"] or digest != entry["sha256"]:
        raise SystemExit(f"Asset verification failed: {name}")
    temporary.replace(target)
    print(f"Verified {name}")
shutil.copyfile(receipt, out / "receipt.json")
PY
fi
phase preparing_gpu_environment
timeout 45 "$image_python" -m venv --system-site-packages "$work/env"
py="$work/env/bin/python"
timeout 360 "$py" -m pip install 'onnxruntime-gpu==1.20.2' 'opencv-python-headless==4.12.0.88' 'imageio-ffmpeg==0.6.0'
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
