#!/bin/bash
# Transfer input bytes only. Model inference is handled by the separate CUDA job.
set -euo pipefail
umask 077
root=/mnt/AI_Video_Lab_20261209
out="$root/sam-jensen-media-r4"
mkdir "$out"
exec >"$out/transfer.log" 2>&1
trap 'code=$?; printf "%s\n" "$code" > "$out/exit-code.txt"' EXIT
work="$(mktemp -d /tmp/sam-jensen-stage.XXXXXX)"
bundle="$root/expanded-resume-r4-source.zip"
printf '%s  %s\n' 1d74d31134157b58e1149ea5e570b9ac24d6e59f2ce9dce29290e014bf8d7d7d "$bundle" | sha256sum -c -
python3 -m zipfile -e "$bundle" "$work/project"
helper="$work/project/scripts/library_transfer_helper/library_file_transfer.py"
timeout 165 python3 "$helper" materialize "$work/inputs.zip" --expected-sha256 93eb2334de711377536c5f76794384e110a8dcab30aabea0db5933bec274eee9 \
  < "$root/sam-jensen-media-r4.transfer.json" > "$work/materialize.log" 2>&1 || {
    printf 'The archive could not be materialized. Check descriptor expiration and storage connectivity.\n'
    exit 2
  }
python3 - "$work/inputs.zip" "$root/sam-jensen-demo-inputs" "$out" <<'PY'
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

archive, destination, evidence = map(Path, sys.argv[1:])
expected = {
    "sam-sora2-720p.mp4": (23118056, "8e581c6b3bea6e0cb6356153872f0902d1809e664f64de2607631010d1bc2982"),
    "jensen-BV1VRHr6AEZ6-x720p.mp4": (12545248, "dbb9c999aba4dce4e08c8439f814c335843d5056b50496e11f4fd66126b35573"),
}
destination.mkdir(exist_ok=True)
def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
materialized = []
with zipfile.ZipFile(archive) as z:
    if sorted(z.namelist()) != sorted(expected):
        raise RuntimeError("Unexpected files in input archive")
    for name, (size, digest) in expected.items():
        target = destination / name
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=destination, prefix="." + name + ".", delete=False) as tmp:
                pending = Path(tmp.name)
                try:
                    with z.open(name) as source:
                        shutil.copyfileobj(source, tmp)
                    tmp.flush()
                    if (pending.stat().st_size, fingerprint(pending)) != (size, digest):
                        raise RuntimeError("Input integrity check failed for " + name)
                    pending.replace(target)
                finally:
                    if pending.exists():
                        pending.unlink()
        if (target.stat().st_size, fingerprint(target)) != (size, digest):
            raise RuntimeError("Existing input failed verification for " + name)
        materialized.append({"file": name, "size": size, "sha256": digest})
(evidence / "verified-inputs.txt").write_text(json.dumps(materialized, indent=2) + "\n")
PY
