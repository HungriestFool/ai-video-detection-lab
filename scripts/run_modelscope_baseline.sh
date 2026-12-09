#!/usr/bin/env bash
# Independent ModelScope baseline. Never claims or removes .cloud_job.lock.
set -euo pipefail
set +x

source_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
project_storage="${1:-/mnt/AI_Video_Lab_20261209}"
submission="${AIV_MS_SUBMISSION_ID:-20261209-01}"
image_python="${AIV_MS_PYTHON:-/root/miniconda3/envs/myconda/bin/python}"
runtime_root="${AIV_MS_RUNTIME_ROOT:-/root/ai-video-modelscope-runtime}"
job_timeout="${AIV_MS_TIMEOUT_SECONDS:-7200}"

if [[ "${project_storage}" == --help || "${project_storage}" == -h ]]; then
  cat <<'USAGE'
Usage: AIV_MS_SUBMISSION_ID=20261209-01 bash scripts/run_modelscope_baseline.sh /mnt/AI_Video_Lab_20261209

Independent normal batch entrypoint; release the instance explicitly after reviewing outputs.
Reusing a submission ID skips duplicate execution, including provider restarts.
The script does not use the old .cloud_job.lock or active HF weight directory.

Defaults: verified image Python /root/miniconda3/envs/myconda/bin/python,
Torch reuse, TUNA pip, local SSD weights, 8M/32-frame Defaker profile.
AIV_MS_PYTHON / AIV_MS_RUNTIME_ROOT / AIV_MS_TIMEOUT_SECONDS override these paths/deadline.
First run GenBuster10. If all30 is staged, run it too; otherwise try staging uploaded
bundles once, then finish without waiting if unavailable. Preserve results under
PROJECT/modelscope-baseline-SUBMISSION and verified weights under
PROJECT/artifacts/models-ms/SUBMISSION/defakerone2 immediately after verification,
before inference. Prefer a fully verified persistent copy over a new download.
USAGE
  exit 0
fi
if (($# > 1)) || [[ ! "${submission}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$ ]] || [[ ! "${job_timeout}" =~ ^[1-9][0-9]*$ ]]; then
  printf '%s\n' 'Invalid arguments, submission identifier or timeout.' >&2; exit 2
fi
case "${project_storage}" in /mnt/*) ;; *) printf '%s\n' 'Use the existing project directory under /mnt.' >&2; exit 2 ;; esac
case "${runtime_root}/" in /root/*) ;; *) printf '%s\n' 'Runtime must be a dedicated local /root directory.' >&2; exit 2 ;; esac
if [[ ! -x "${image_python}" || ! -d "${project_storage}/artifacts" ]]; then
  printf '%s\n' 'Verified image Python or existing persistent artifacts directory is missing.' >&2; exit 2
fi
if [[ "${AIV_MS_TIMEOUT_ACTIVE:-0}" != 1 ]]; then
  export AIV_MS_TIMEOUT_ACTIVE=1 AIV_MS_SUBMISSION_ID="${submission}"
  exec timeout --signal=TERM --kill-after=45s "${job_timeout}s" bash "${BASH_SOURCE[0]}" "${project_storage}"
fi

run_root="${project_storage}/modelscope-baseline-${submission}"
local_root="${runtime_root}/${submission}"
local_project="${local_root}/project"
local_weights="${local_root}/models/defakerone2"
source_weights="${project_storage}/artifacts/models/defakerone2"
data_root="${project_storage}/artifacts/data"
first_manifest="${data_root}/manifests/prestaged-genbuster10.jsonl"
all_manifest="${data_root}/manifests/prestaged-all30.jsonl"
publish_root="${project_storage}/artifacts/models-ms/${submission}/defakerone2"

# A stable persistent directory is the submission reservation. No shared HF lock.
if ! mkdir "${run_root}" 2>/dev/null; then
  if [[ -d "${run_root}" ]]; then
    printf 'Submission already reserved; skipping duplicate: %s\n' "${submission}"
    exit 0
  fi
  printf '%s\n' 'Unable to reserve persistent submission directory.' >&2; exit 2
fi
exec > >(tee -a "${run_root}/job.log") 2>&1
stage="initializing"
first_code=""
all_code=""
all_state="not_attempted"
publish_code=""

write_status() {
  "${image_python}" - "${run_root}" "${submission}" "$1" "${stage}" "$2" \
    "${first_code}" "${all_code}" "${all_state}" "${publish_code}" "${local_weights}" "${publish_root}" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import json, sys
folder, submission, state, stage, code, first, all_code, all_state, publish, local, saved = sys.argv[1:]
root = Path(folder)
value = {'submission_id': submission, 'state': state, 'stage': stage,
         'updated_at_utc': datetime.now(timezone.utc).isoformat(),
         'exit_code': int(code) if code else None,
         'first10_exit_code': int(first) if first else None,
         'all30_state': all_state, 'all30_exit_code': int(all_code) if all_code else None,
         'publish_exit_code': int(publish) if publish else None,
         'local_model_directory': local, 'persistent_model_directory': saved,
         'first10_report': str(root / 'first10/evaluation/report.md'),
         'all30_report': str(root / 'all30/evaluation/report.md'),
         'release_policy': 'explicit instance release required after outputs are reviewed'}
temporary = root / 'status.json.tmp'
temporary.write_text(json.dumps(value, indent=2) + '\n')
temporary.replace(root / 'status.json')
with (root / 'events.jsonl').open('a') as stream:
    stream.write(json.dumps(value) + '\n')
print(json.dumps(value), flush=True)
PY
}

finish() {
  local code="$?"
  trap - EXIT INT TERM
  set +e
  exec >>"${run_root}/job.log" 2>&1
  if [[ "${code}" -eq 0 ]]; then write_status complete "${code}"; else write_status failed "${code}"; fi
  exit "${code}"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
write_status running ""

stage="copy_source"
write_status running ""
"${image_python}" - "${source_project}" "${local_project}" "${run_root}" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
source, target, run = map(Path, sys.argv[1:])
if source.resolve() != source or target.resolve() != target:
    raise SystemExit('Source/runtime paths must not contain symlinks')
if source == target or source in target.parents or target in source.parents:
    raise SystemExit('Source and copied project must be separate')
if target.exists():
    raise SystemExit('Local submission project already exists; select a new submission ID')
target.mkdir(parents=True)
records = []
for name in ('scripts', 'src', 'configs'):
    directory = source / name
    for path in directory.rglob('*'):
        if path.is_symlink():
            raise SystemExit('Source bundle must contain ordinary files')
        if path.is_file() and '__pycache__' not in path.parts:
            relative = path.relative_to(source)
            output = target / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, output)
            records.append({'path': str(relative), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest()})
(run / 'source-manifest.json').write_text(json.dumps(records, indent=2) + '\n')
PY
cd "${local_project}"

export PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
unset PIP_EXTRA_INDEX_URL
export PIP_CACHE_DIR="${local_root}/cache/pip"
export HF_HOME="${local_root}/cache/huggingface"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export AIV_REUSE_IMAGE_TORCH=1 DEFAKER_PYTHON="${image_python}"
export DEFAKER_VENV="${local_root}/venvs/defakerone2"
export AIDETECT_PYTHON="${image_python}" AIDETECT_DEVICE="${AIDETECT_DEVICE:-cuda:0}"

check_manifest_count() {
  "${image_python}" - "$1" "$2" <<'PY'
from pathlib import Path
import json, sys
path, expected = Path(sys.argv[1]), int(sys.argv[2])
rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
if len(rows) != expected or len({row['sample_id'] for row in rows}) != expected:
    raise SystemExit(f'Expected {expected} unique staged samples: {path}')
for row in rows:
    if type(row.get('label')) is not int or row['label'] not in (0, 1):
        raise SystemExit('Invalid staged ground truth')
    video = Path(row['path'])
    video = video if video.is_absolute() else path.parent / video
    if not video.is_file():
        raise SystemExit('Staged video is missing')
print(json.dumps({'staged_manifest': str(path), 'samples': expected}), flush=True)
PY
}
stage="validate_first10"
write_status running ""
check_manifest_count "${first_manifest}" 10

stage="setup_defakerone2"
write_status running ""
bash scripts/setup_defakerone2.sh

stage="reuse_persistent_weight"
write_status running ""
reuse_code=0
"${image_python}" - "${project_storage}/artifacts/models-ms" "${local_weights}" "${run_root}" <<'PY' || reuse_code=$?
import json, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from fetch_defaker_weights import atomic_json, load_catalog_file, verify_files
from fetch_defaker_modelscope import Progress, publish_verified

saved_root, destination, run = map(Path, sys.argv[1:])
catalog = load_catalog_file(Path('configs/defakerone2-preview.catalog.json'))
for source in sorted(saved_root.glob('*/defakerone2'), reverse=True):
    if source.resolve() != source:
        continue
    # Incomplete copies are cheap to reject before reading a multi-GB weight.
    if any(not (source / row['path']).is_file() or
           (source / row['path']).stat().st_size != row['size_bytes'] for row in catalog['files']):
        continue
    try:
        verify_files(source, catalog)
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({'event': 'persistent_candidate_rejected',
                          'directory': str(source), 'error_type': type(error).__name__}), flush=True)
        continue
    with Progress(run / 'weight-progress.jsonl') as progress:
        # The same verified-copy helper also checks every copied file before
        # publishing its final local name. No model download is attempted here.
        publish_verified(source, destination, catalog, progress)
    receipt = {'supporting_files_source': str(source),
               'transfer': {'reused_persistent_copy': True, 'source_directory': str(source),
                            'network_bytes_received': 0}, 'verified_files': len(catalog['files'])}
    atomic_json(run / 'weight-reuse.json', receipt)
    atomic_json(run / 'weight-receipt.json', receipt)
    print(json.dumps({'event': 'persistent_model_reused', **receipt}), flush=True)
    raise SystemExit(0)
print(json.dumps({'event': 'no_complete_verified_persistent_model'}), flush=True)
raise SystemExit(3)
PY
if [[ "${reuse_code}" -eq 3 ]]; then
  stage="download_modelscope_weight"
  write_status running ""
  "${image_python}" scripts/fetch_defaker_modelscope.py \
    --source-dir "${source_weights}" --dest "${local_weights}" \
    --catalog-file configs/defakerone2-preview.catalog.json \
    --receipt "${run_root}/weight-receipt.json" --progress-log "${run_root}/weight-progress.jsonl"
elif [[ "${reuse_code}" -ne 0 ]]; then
  exit "${reuse_code}"
fi

# Preserve the complete verified model before any model-loading or inference
# error can end this job and release the VM's local SSD.
stage="publish_verified_weight"
write_status running ""
if "${image_python}" scripts/fetch_defaker_modelscope.py \
  --verify-only --dest "${local_weights}" --catalog-file configs/defakerone2-preview.catalog.json \
  --receipt "${run_root}/weight-receipt.json" --progress-log "${run_root}/weight-progress.jsonl" \
  --publish-to "${publish_root}"; then
  publish_code=0
else
  publish_code=$?
  exit "${publish_code}"
fi
write_status running ""

stage="first10_baseline"
write_status running ""
if bash scripts/run_baselines.sh --models defakerone2 \
  --manifest "${first_manifest}" --outdir "${run_root}/first10" \
  --defaker-model "${local_weights}/preview" \
  --defaker-config configs/models/defakerone2_16gb.yaml \
  --defaker-python "${DEFAKER_VENV}/bin/python" --python "${image_python}"; then
  first_code=0
else
  first_code=$?
  exit "${first_code}"
fi
write_status running ""

if [[ ! -f "${all_manifest}" && -f scripts/stage_smoke30.py ]]; then
  stage="try_stage_all30_once"
  write_status running ""
  if timeout --signal=TERM --kill-after=5s 180s "${image_python}" scripts/stage_smoke30.py \
    --bundle-dir "${project_storage}" --data-root "${data_root}" >"${run_root}/stage-all30.log" 2>&1; then
    all_state="staged"
  else
    all_state="not_ready"
  fi
fi
if [[ -f "${all_manifest}" ]]; then
  stage="all30_baseline"
  all_state="running"
  write_status running ""
  if check_manifest_count "${all_manifest}" 30 && bash scripts/run_baselines.sh --models defakerone2 \
    --manifest "${all_manifest}" --outdir "${run_root}/all30" \
    --defaker-model "${local_weights}/preview" \
    --defaker-config configs/models/defakerone2_16gb.yaml \
    --defaker-python "${DEFAKER_VENV}/bin/python" --python "${image_python}"; then
    all_code=0; all_state="complete"
  else
    all_code=$?; all_state="failed"
  fi
else
  all_state="not_ready"
  printf '%s\n' 'All30 is not ready; preserving the completed first10 without waiting.'
fi

stage="finished"
if [[ -n "${all_code}" && "${all_code}" -ne 0 ]]; then exit "${all_code}"; fi
exit 0
