#!/bin/bash
# Stage a known public-release artifact and retain its per-video provenance.
set -euo pipefail
umask 077
root=/mnt/AI_Video_Lab_20261209
destination="$root/bili-public-inputs-20261210-r1"
id="${1:?sample ID required}"
digest="${2:-}"
if [[ ! "$id" =~ ^BV[a-zA-Z0-9]{10}$ ]]; then exit 64; fi
mkdir -p "$destination"
work="$(mktemp -d /tmp/bili-public.XXXXXX)"
exec >>"$destination/$id-stage.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$destination/$id-stage-exit.txt"' EXIT
if [[ "$id" == BV1ThpK6dEhU && -z "$digest" ]]; then
  # The original wrapper extracted this fully but used hashlib.file_digest on Python 3.10.
  cp "$root/bili-uptown-creator-stage-r1/BV1ThpK6dEhU.mp4.part" "$work/$id.mp4"
  cat > "$work/receipt.json" <<'JSON'
{"bilibili_url":"https://www.bilibili.com/video/BV1ThpK6dEhU/","creator_release":"https://x.com/garylau_ai/status/2107670481155522952","duration_s":143.058141,"height":720,"sample_id":"BV1ThpK6dEhU","sha256":"c1c59f062aefe4e3317884916e346da061a0cf5da87625f33e3c963bf01c8d81","size_bytes":31126789,"width":1280}
JSON
else
  if [[ ! "$digest" =~ ^[0-9a-f]{64}$ ]]; then exit 64; fi
  bundle="$root/expanded-resume-r4-source.zip"
  printf '%s  %s\n' 1d74d31134157b58e1149ea5e570b9ac24d6e59f2ce9dce29290e014bf8d7d7d "$bundle" | sha256sum -c -
  python3 -m zipfile -e "$bundle" "$work/project"
  helper="$work/project/scripts/library_transfer_helper/library_file_transfer.py"
  if ! timeout 165 python3 "$helper" materialize "$work/public-input.zip" --expected-sha256 "$digest" \
    < "$root/bili-public-$id.transfer.json" > "$work/materialize.log" 2>&1; then
    printf 'ZIP transfer failed for %s\n' "$id" >&2
    exit 2
  fi
fi
python3 - "$id" "$work" "$destination" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

sample_id = sys.argv[1]
work, destination = map(Path, sys.argv[2:])
name = f"{sample_id}.mp4"
archive = work / "public-input.zip"
raw = work / name
receipt_path = work / "receipt.json"
if archive.is_file():
    with zipfile.ZipFile(archive) as bundle:
        if sorted(bundle.namelist()) != sorted([name, "receipt.json"]):
            raise ValueError("Unexpected filenames in the archive")
        with bundle.open(name) as source, raw.open("wb") as output:
            shutil.copyfileobj(source, output)
        receipt_path.write_bytes(bundle.read("receipt.json"))
receipt = json.loads(receipt_path.read_bytes())
if receipt["sample_id"] != sample_id or raw.stat().st_size != receipt["size_bytes"]:
    raise ValueError("Receipt does not match the clip ID or bytes")
temporary = destination / f".{name}.part"
hash_value = hashlib.sha256()
with raw.open("rb") as source, temporary.open("wb") as output:
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        hash_value.update(chunk)
        output.write(chunk)
if hash_value.hexdigest() != receipt["sha256"]:
    raise ValueError("MP4 failed SHA256 verification")
temporary.replace(destination / name)
(destination / f"{sample_id}.receipt.json").write_bytes(receipt_path.read_bytes())
print(json.dumps(receipt, sort_keys=True))
PY
