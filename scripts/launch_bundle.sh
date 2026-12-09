#!/usr/bin/env bash
# Run an uploaded project bundle as a normal cloud-container batch job.
set -euo pipefail
set +x
if (($# != 3)); then
  printf 'Usage: bash launch_bundle.sh BUNDLE.zip EXPECTED_SHA256 PERSISTENT_PROJECT_ROOT\n' >&2
  exit 2
fi
bundle_path="$1"
expected_sha256="$2"
project_storage="$3"
if [[ ! "${expected_sha256}" =~ ^[a-f0-9]{64}$ ]] || [[ "${project_storage}" != /mnt/* ]]; then
  printf '%s\n' 'A SHA256 and a dedicated /mnt project directory are required.' >&2
  exit 2
fi
mkdir -p "${project_storage}"
exec > >(tee -a "${project_storage}/bootstrap.log") 2>&1
printf 'Starting batch at %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
python3 - "${bundle_path}" "${expected_sha256}" "${project_storage}/project" <<'PY'
import hashlib, pathlib, stat, sys, zipfile
bundle, expected, destination = sys.argv[1:]
data = pathlib.Path(bundle).read_bytes()
actual = hashlib.sha256(data).hexdigest()
if actual != expected:
    raise SystemExit('Uploaded project bundle SHA256 mismatch')
root = pathlib.Path(destination)
root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(bundle) as archive:
    for item in archive.infolist():
        path = pathlib.PurePosixPath(item.filename)
        if path.is_absolute() or '..' in path.parts or '\\' in item.filename:
            raise SystemExit('Unsafe archive path')
        if stat.S_ISLNK(item.external_attr >> 16):
            raise SystemExit('Source bundle cannot contain symlinks')
        target = root.joinpath(*path.parts)
        if root.resolve() not in (target.resolve(), *target.resolve().parents):
            raise SystemExit('Archive destination escapes project directory')
    archive.extractall(root)
print('Verified and extracted project bundle', actual, flush=True)
PY
export AIV_PERSIST_ROOT="${project_storage}/artifacts"
export AIV_RUNTIME_ROOT="${AIV_RUNTIME_ROOT:-/root/ai-video-runtime}"
export AIV_DATA_MODE="${AIV_DATA_MODE:-full}"
if [[ -f "${project_storage}/Qwen2.5ViT-720p.pth" ]]; then
  python3 - "${project_storage}" <<'PY'
import hashlib, pathlib, shutil, sys
root = pathlib.Path(sys.argv[1])
source = root / 'Qwen2.5ViT-720p.pth'
digest = hashlib.sha256()
with source.open('rb') as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        digest.update(block)
# Local digest of the complete publicly downloaded release, not a publisher signature.
expected = '1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d'
if source.stat().st_size != 1337515374 or digest.hexdigest() != expected:
    raise SystemExit('Pre-staged CV checkpoint transfer verification failed')
target = root / 'artifacts/models/native_scale/Qwen2.5ViT-720p.pth'
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    shutil.copyfile(source, target)
print('Pre-staged CV checkpoint verified', flush=True)
PY
fi
export AIV_TIMEOUT_ACTIVE=1
export AIV_TIMEOUT_DEADLINE="$(( $(date +%s) + 14400 ))"
job_code=0
timeout --signal=TERM --kill-after=60s 14400 \
  bash "${project_storage}/project/scripts/cloud_job.sh" || job_code=$?
python3 - "${project_storage}" "${job_code}" <<'PY'
from datetime import datetime, timezone
import json, pathlib, sys
root, code = pathlib.Path(sys.argv[1]), int(sys.argv[2])
record = {'ended_at_utc': datetime.now(timezone.utc).isoformat(), 'exit_code': code,
          'status': 'complete' if code == 0 else 'failed',
          'details': 'See artifacts/runs/*/status.json and job.log'}
(root / 'bootstrap-result.json').write_text(json.dumps(record, indent=2) + '\n')
PY
exit "${job_code}"
