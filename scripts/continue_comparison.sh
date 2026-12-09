#!/usr/bin/env bash
# Sequential continuation in the existing, verified ModelScope GPU runtime.
set -euo pipefail
set +x

storage="${1:-/mnt/AI_Video_Lab_20261209}"
submission="${2:-${AIV_MS_SUBMISSION_ID:-}}"
image_python="${AIV_MS_PYTHON:-/root/miniconda3/envs/myconda/bin/python}"
runtime="${AIV_MS_RUNTIME_ROOT:-/root/ai-video-modelscope-runtime}/${submission}"
project="${runtime}/project"
run="${storage}/comparison-${submission}"
data="${storage}/artifacts/data"
deadline="${AIV_COMPARISON_TIMEOUT_SECONDS:-7200}"
if (($# > 2)) || [[ ! "${submission}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$ ]] || [[ ! "${deadline}" =~ ^[1-9][0-9]*$ ]]; then
  printf '%s\n' 'Usage: bash continue_comparison.sh PERSISTENT_ROOT SUBMISSION_ID'; exit 2
fi
case "${storage}" in /mnt/*) ;; *) printf '%s\n' 'Persistent root must be under /mnt'; exit 2 ;; esac
case "${runtime}" in /root/*) ;; *) printf '%s\n' 'Runtime must be under /root'; exit 2 ;; esac
if [[ "${AIV_COMPARISON_TIMEOUT_ACTIVE:-0}" != 1 ]]; then
  export AIV_COMPARISON_TIMEOUT_ACTIVE=1
  exec timeout --signal=TERM --kill-after=45s "${deadline}s" bash "${BASH_SOURCE[0]}" "${storage}" "${submission}"
fi
if ! mkdir "${run}" 2>/dev/null; then
  if [[ -d "${run}" ]]; then printf '%s\n' 'Comparison already reserved; preserving results and skipping duplicate.'; exit 0; fi
  exit 2
fi
mkdir "${run}/logs"
exec > >(tee -a "${run}/job.log") 2>&1
stage=initializing
defaker_code=""
native_code=""
evaluation_code=""
manifest="${run}/manifest.jsonl"

status() {
  "${image_python}" - "${run}" "${submission}" "$1" "${stage}" "$2" "${defaker_code}" "${native_code}" "${evaluation_code}" <<'PY'
from datetime import datetime, timezone
import json, sys
from pathlib import Path
folder, submission, state, stage, code, defaker, native, evaluation = sys.argv[1:]
row = {"submission_id": submission, "state": state, "stage": stage,
       "updated_at_utc": datetime.now(timezone.utc).isoformat(), "expected_predictions": 60,
       "exit_code": int(code) if code else None,
       "defaker_exit_code": int(defaker) if defaker else None,
       "native_exit_code": int(native) if native else None,
       "evaluation_exit_code": int(evaluation) if evaluation else None,
       "report": str(Path(folder) / "evaluation/report.md")}
temporary = Path(folder) / "status.json.tmp"
temporary.write_text(json.dumps(row, indent=2) + "\n")
temporary.replace(Path(folder) / "status.json")
with (Path(folder) / "events.jsonl").open("a") as stream:
    stream.write(json.dumps(row) + "\n")
print(json.dumps(row), flush=True)
PY
}
evaluate() {
  local defaker="${run}/defaker30/defakerone2.jsonl"
  local native="${run}/native30/native_scale.jsonl"
  if [[ ! -f "${manifest}" ]]; then return 2; fi
  if [[ ! -f "${defaker}" ]]; then defaker="${run}/missing-defakerone2.jsonl"; : >"${defaker}"; fi
  if [[ ! -f "${native}" ]]; then native="${run}/missing-native_scale.jsonl"; : >"${native}"; fi
  "${image_python}" "${project}/scripts/evaluate.py" --manifest "${manifest}" \
    --predictions "defakerone2=${defaker}" "native_scale=${native}" \
    --outdir "${run}/evaluation" >"${run}/logs/evaluation.log" 2>&1
}
finish() {
  local code="$?"
  trap - EXIT INT TERM
  set +e
  if [[ -z "${evaluation_code}" && -f "${manifest}" ]]; then
    evaluate; evaluation_code=$?
  fi
  if [[ "${code}" -eq 0 && "${evaluation_code}" != 0 ]]; then code=1; fi
  if [[ "${code}" -eq 0 ]]; then status complete "${code}"; else status partial_or_failed "${code}"; fi
  exit "${code}"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
status running ""

cd "${project}"
"${image_python}" - "${storage}/artifacts/models-ms/${submission}/defakerone2" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from fetch_defaker_weights import load_catalog_file, verify_files
catalog = load_catalog_file(Path('configs/defakerone2-preview.catalog.json'))
verified = verify_files(Path(sys.argv[1]), catalog)
print(json.dumps({'event': 'persistent_defaker_model_verified', 'files': len(verified),
                  'first10_success_required': False}), flush=True)
PY
export AIDETECT_PYTHON="${image_python}"
export DEFAKER_VENV="${runtime}/venvs/defakerone2"
export NATIVE_SCALE_PYTHON="${image_python}"
export NATIVE_SCALE_VENV="${runtime}/venvs/native-scale-comparison"
export AIV_REUSE_IMAGE_TORCH=1
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_DISABLE_PIP_VERSION_CHECK=1
export AIV_HF_ENDPOINT=https://hf-mirror.com
export NATIVE_SCALE_SOURCE_ARCHIVE="${NATIVE_SCALE_SOURCE_ARCHIVE:-${storage}/native-scale-f313500bc6f75a0fc53f01609c38912f36880247.offline.tar.gz}"

run_stage() {
  stage="$1"; shift
  status running ""
  local code=0
  "$@" >"${run}/logs/${stage}.log" 2>&1 || code=$?
  printf 'Stage %s exit=%s; log=%s\n' "${stage}" "${code}" "${run}/logs/${stage}.log"
  return "${code}"
}
run_stage stage_vif "${image_python}" scripts/stage_data_for_comparison.py stage-vif \
  --bundle-dir "${storage}" --data-root "${data}"
run_stage prepare_filmbench "${image_python}" scripts/prepare_datasets.py \
  --datasets filmbench --mode smoke --root "${data}" --hf-endpoint https://hf-mirror.com \
  --filmbench-catalog configs/filmbench-smoke10.catalog.json
run_stage lock_manifest "${image_python}" scripts/stage_data_for_comparison.py lock \
  --data-root "${data}" --manifest "${storage}/all-smoke30-verified.manifest.jsonl" --output "${manifest}"

failed=0
if run_stage defaker30 bash scripts/run_baselines.sh --models defakerone2 \
  --manifest "${manifest}" --outdir "${run}/defaker30" \
  --defaker-model "${runtime}/models/defakerone2/preview" \
  --defaker-config configs/models/defakerone2_16gb.yaml \
  --defaker-python "${DEFAKER_VENV}/bin/python" --python "${image_python}"; then
  defaker_code=0
else
  defaker_code=$?; failed=1
fi
status running ""
native_weights="${runtime}/models/native_scale"
native_base="${runtime}/models/Qwen2.5-VL-3B-Instruct"
native_persistent="${storage}/artifacts/models/native_scale"
native_checkpoint_copy() {
  "${image_python}" - "$1" "${native_weights}" "${native_persistent}" <<'PY'
import json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from fetch_cv_weights import VARIANTS, verify_checkpoint
action, local, persistent = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
source_root, target_root = (persistent, local) if action == 'restore' else (local, persistent)
name = 'Qwen2.5ViT-720p.pth'
source, target = source_root / name, target_root / name
if any(path.resolve() != path.absolute() for path in (source, target)):
    raise SystemExit('Native checkpoint paths must not contain symlinks')
if action == 'restore' and not source.exists():
    print(json.dumps({'event': 'native_persistent_copy_absent'}), flush=True)
    raise SystemExit(0)
digest = verify_checkpoint(source, VARIANTS['720p'])
target.parent.mkdir(parents=True, exist_ok=True)
if target.exists():
    verify_checkpoint(target, VARIANTS['720p'])
else:
    temporary = target.with_name(target.name + '.copying')
    if temporary.resolve() != temporary.absolute():
        raise SystemExit('Native copying path must not be a symlink')
    with source.open('rb') as incoming, temporary.open('wb') as outgoing:
        shutil.copyfileobj(incoming, outgoing, 8 * 1024 * 1024)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    verify_checkpoint(temporary, VARIANTS['720p'])
    temporary.replace(target)
receipt = {'event': 'native_checkpoint_' + action + '_verified', 'path': str(target),
           'size_bytes': target.stat().st_size, 'sha256': digest,
           'sha256_origin': 'locally_recorded_complete_official_download_not_author_signature',
           'inference_success_required': False}
target.with_suffix('.persistence.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt), flush=True)
PY
}
if run_stage native_setup bash scripts/setup_native_scale.sh \
  && run_stage native_restore native_checkpoint_copy restore \
  && run_stage native_weights "${NATIVE_SCALE_VENV}/bin/python" scripts/fetch_cv_weights.py \
    --variant 720p --output-dir "${native_weights}" --skip-base \
  && run_stage native_publish native_checkpoint_copy publish \
  && run_stage native_base "${NATIVE_SCALE_VENV}/bin/python" scripts/fetch_cv_weights.py \
    --skip-checkpoint --base-output-dir "${native_base}" --hf-endpoint https://hf-mirror.com \
  && run_stage native30 bash scripts/run_baselines.sh --models native_scale \
    --manifest "${manifest}" --outdir "${run}/native30" \
    --native-checkpoint "${native_weights}/Qwen2.5ViT-720p.pth" --native-base "${native_base}" \
    --native-source "${project}/third_party/native_scale" \
    --native-python "${NATIVE_SCALE_VENV}/bin/python" --python "${image_python}"; then
  native_code=0
else
  native_code=$?; failed=1
fi
stage=evaluation
status running ""
if evaluate; then evaluation_code=0; else evaluation_code=$?; failed=1; fi
stage=finished
exit "${failed}"
