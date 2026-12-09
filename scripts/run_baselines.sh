#!/usr/bin/env bash
# Two isolated environments, one locked manifest, explicit failure accounting.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
control_python="${AIDETECT_PYTHON:-python3}"
data_root="${AIDETECT_DATA_ROOT:-}"
manifest="${AIDETECT_MANIFEST:-}"
outdir="${AIDETECT_OUTDIR:-}"
defaker_python="${DEFAKER_VENV:-${project_root}/.venvs/defakerone2}/bin/python"
native_python="${NATIVE_SCALE_VENV:-${project_root}/.venvs/native-scale}/bin/python"
defaker_config="${project_root}/configs/models/defakerone2.yaml"
native_config="${project_root}/configs/models/native_scale.yaml"
defaker_model="${DEFAKER_MODEL_PATH:-}"
native_checkpoint="${NATIVE_SCALE_CHECKPOINT:-}"
native_base="${NATIVE_SCALE_BASE:-}"
native_source="${NATIVE_SCALE_SOURCE:-}"
device="${AIDETECT_DEVICE:-cuda:0}"
model_selection="${AIV_MODELS:-both}"

usage() {
  cat <<'USAGE'
Usage: bash scripts/run_baselines.sh --manifest FILE --outdir NEW_DIRECTORY [options]

  --manifest FILE           Shared JSONL; default $AIDETECT_MANIFEST or DATA_ROOT/manifests/smoke.jsonl
  --outdir DIR              New directory for logs, manifests, predictions and report
  --models SELECTION        both (default), defakerone2, or native_scale; also $AIV_MODELS
  --data-root DIR           Resolve relative video paths (default: manifest parent)
  --defaker-model DIR       Local DefakerOne2 preview directory (optional pinned online load)
  --native-checkpoint FILE  Official Native-Scale 720p checkpoint at another location
  --native-base DIR         Pinned Qwen2.5 base configuration directory
  --native-source DIR       Clean pinned Native-Scale source checkout
  --defaker-config FILE     Default configs/models/defakerone2.yaml
  --native-config FILE      Default configs/models/native_scale.yaml
  --defaker-python FILE     Default ${DEFAKER_VENV:-.venvs/defakerone2}/bin/python
  --native-python FILE      Default ${NATIVE_SCALE_VENV:-.venvs/native-scale}/bin/python
  --python FILE             Standard-library Python for orchestration and metrics
  --device DEVICE           Default cuda:0
  -h, --help                Show this help

Each model processes one preflight sample before the full shared manifest.
Failed preflight skips that model's batch. The other model still runs.
Exit 0: all expected predictions valid; 1: partial/failed run; 2: invalid inputs.
USAGE
}

while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --manifest|--outdir|--models|--data-root|--defaker-model|--native-checkpoint|--native-base|--native-source|--defaker-config|--native-config|--defaker-python|--native-python|--python|--device)
      if (($# < 2)) || [[ -z "$2" ]]; then
        printf 'Missing value for %s\n' "$1" >&2; exit 2
      fi
      case "$1" in
        --manifest) manifest="$2" ;; --outdir) outdir="$2" ;;
        --models) model_selection="$2" ;;
        --data-root) data_root="$2" ;; --defaker-model) defaker_model="$2" ;;
        --native-checkpoint) native_checkpoint="$2" ;; --native-base) native_base="$2" ;;
        --native-source) native_source="$2" ;; --defaker-config) defaker_config="$2" ;;
        --native-config) native_config="$2" ;; --defaker-python) defaker_python="$2" ;;
        --native-python) native_python="$2" ;; --python) control_python="$2" ;;
        --device) device="$2" ;;
      esac
      shift 2 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done
case "${model_selection}" in
  both) models=(defakerone2 native_scale) ;;
  defakerone2|native_scale) models=("${model_selection}") ;;
  *) printf '%s\n' '--models must be both, defakerone2, or native_scale.' >&2; exit 2 ;;
esac
if [[ -z "${manifest}" && -n "${data_root}" ]]; then
  manifest="${data_root}/manifests/smoke.jsonl"
fi
if [[ -z "${manifest}" || -z "${outdir}" ]]; then
  usage >&2; exit 2
fi

# Validation and manifest locking happen before allocating either GPU model.
if ! "${control_python}" - "${manifest}" "${data_root}" "${outdir}" "${models[@]}" <<'PY'
from collections import Counter
from datetime import datetime, timezone
import hashlib, json
from pathlib import Path
import sys

source, root_arg, destination, *models = sys.argv[1:]
source = Path(source).expanduser().resolve()
root = Path(root_arg).expanduser().resolve() if root_arg else source.parent
out = Path(destination).expanduser().resolve()
if out.exists():
    raise SystemExit(f"Output directory already exists; choose a new run: {out}")
rows, seen = [], set()
for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
        continue
    row = json.loads(line)
    if not isinstance(row, dict) or any(key not in row for key in ("sample_id", "path", "dataset", "label")):
        raise SystemExit(f"Invalid manifest object at line {number}")
    if not all(isinstance(row[key], str) and row[key] for key in ("sample_id", "path", "dataset")):
        raise SystemExit(f"Invalid manifest strings at line {number}")
    if row["sample_id"] in seen or type(row["label"]) is not int or row["label"] not in (0, 1):
        raise SystemExit(f"Duplicate ID or invalid ground truth at line {number}")
    if row.get("available") is False:
        raise SystemExit(f"Sample has not been downloaded: {row['sample_id']}")
    path = Path(row["path"]).expanduser()
    path = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_file():
        raise SystemExit(f"Video file missing: {path}")
    row["path"] = str(path)
    rows.append(row); seen.add(row["sample_id"])
if not rows:
    raise SystemExit("Manifest is empty")
out.mkdir(parents=True)
for child in ("logs", "preflight", "runtime-configs"):
    (out / child).mkdir()
locked = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
(out / "manifest.jsonl").write_text(locked, encoding="utf-8")
(out / "preflight" / "manifest.jsonl").write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
metadata = {"status": "prepared", "started_at": datetime.now(timezone.utc).isoformat(),
            "source_manifest": str(source), "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "locked_manifest_sha256": hashlib.sha256(locked.encode()).hexdigest(),
            "samples": len(rows), "models": models, "expected_predictions": len(models) * len(rows),
            "datasets": dict(Counter(row["dataset"] for row in rows)),
            "preflight_sample_id": rows[0]["sample_id"]}
(out / "status.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(metadata, ensure_ascii=False))
PY
then
  exit 2
fi
outdir="$("${control_python}" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "${outdir}")"
locked_manifest="${outdir}/manifest.jsonl"
preflight_manifest="${outdir}/preflight/manifest.jsonl"

record_stage() {
  "${control_python}" - "${outdir}/stages.jsonl" "$1" "$2" "$3" "$4" <<'PY'
from datetime import datetime, timezone
import json, sys
path, model, stage, code, log = sys.argv[1:]
record = {"model": model, "stage": stage, "exit_code": int(code),
          "status": "complete" if code == "0" else "failed", "log": log,
          "finished_at": datetime.now(timezone.utc).isoformat()}
with open(path, "a", encoding="utf-8") as stream:
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
print(json.dumps(record, ensure_ascii=False), flush=True)
PY
}

run_model() {
  local model="$1" input="$2" output="$3"
  if [[ "${model}" == "defakerone2" ]]; then
    local -a command=("${defaker_python}" "${project_root}/src/aidetect/models/defakerone2.py"
      --config "${defaker_config}" --manifest "${input}" --output "${output}" --device "${device}")
    if [[ -n "${defaker_model}" ]]; then command+=(--model-path "${defaker_model}"); fi
    "${command[@]}"
  else
    "${native_python}" "${project_root}/src/aidetect/models/native_scale.py" \
      --config "${native_config}" --project-root "${project_root}" \
      --manifest "${input}" --output "${output}" --device "${device}"
  fi
}

native_config_status=0
if [[ "${model_selection}" != defakerone2 && -n "${native_checkpoint}${native_base}${native_source}" ]]; then
  if "${native_python}" - "${native_config}" "${outdir}/runtime-configs/native_scale.yaml" \
    "${native_checkpoint}" "${native_base}" "${native_source}" >"${outdir}/logs/native_config.log" 2>&1 <<'PY'
from pathlib import Path
import sys, yaml
source, target, checkpoint, base, upstream = sys.argv[1:]
cfg = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
for value, group, key in ((checkpoint, "checkpoint", "path"), (base, "base_model", "directory"), (upstream, "upstream", "directory")):
    if value:
        cfg[group][key] = str(Path(value).expanduser().resolve())
Path(target).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
PY
  then
    native_config="${outdir}/runtime-configs/native_scale.yaml"
  else
    native_config_status=$?
  fi
  record_stage native_scale config "${native_config_status}" "${outdir}/logs/native_config.log"
fi

declare -A preflight_status
for model in "${models[@]}"; do
  output="${outdir}/preflight/${model}.jsonl"
  log="${outdir}/logs/${model}_preflight.log"
  printf 'Starting %s preflight; log: %s\n' "${model}" "${log}"
  if [[ "${model}" == "native_scale" && "${native_config_status}" -ne 0 ]]; then
    code="${native_config_status}"
    printf '%s\n' 'Native-Scale effective configuration could not be prepared; see native_config.log.' >"${log}"
  elif run_model "${model}" "${preflight_manifest}" "${output}" >"${log}" 2>&1; then
    if "${control_python}" - "${preflight_manifest}" "${output}" >>"${log}" 2>&1 <<'PY'
import json, math, sys
from pathlib import Path
expected = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
rows = [json.loads(line) for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if line.strip()]
if len(rows) != 1 or rows[0].get("sample_id") != expected["sample_id"]:
    raise SystemExit("Preflight did not return the expected single sample")
row = rows[0]; score = row.get("score_fake")
if row.get("error") is not None or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
    raise SystemExit("Preflight prediction is missing, failed or invalid")
if type(row.get("pred_label")) is not int or row["pred_label"] not in (0, 1):
    raise SystemExit("Preflight pred_label must be 0 or 1")
PY
    then code=0; else code=$?; fi
  else
    code=$?
  fi
  preflight_status["${model}"]="${code}"
  record_stage "${model}" preflight "${code}" "${log}"
done

failed=0
for model in "${models[@]}"; do
  output="${outdir}/${model}.jsonl"
  log="${outdir}/logs/${model}_batch.log"
  if [[ "${preflight_status[${model}]}" -ne 0 ]]; then
    code="${preflight_status[${model}]}"
    printf '%s\n' 'Batch skipped because this model failed preflight.' >"${log}"
  elif run_model "${model}" "${locked_manifest}" "${output}" >"${log}" 2>&1; then
    code=0
  else
    code=$?
  fi
  if [[ "${code}" -ne 0 ]]; then failed=1; fi
  # Empty file means zero predictions. The evaluator reports every missing row;
  # no score, class label or successful model response is synthesized here.
  if [[ ! -e "${output}" ]]; then : >"${output}"; fi
  record_stage "${model}" batch "${code}" "${log}"
done

prediction_args=()
for model in "${models[@]}"; do prediction_args+=("${model}=${outdir}/${model}.jsonl"); done
if "${control_python}" "${project_root}/scripts/evaluate.py" \
  --manifest "${locked_manifest}" \
  --predictions "${prediction_args[@]}" \
  --outdir "${outdir}/evaluation" >"${outdir}/logs/evaluation.log" 2>&1; then
  evaluation_code=0
else
  evaluation_code=$?
  failed=1
fi
record_stage evaluation report "${evaluation_code}" "${outdir}/logs/evaluation.log"
"${control_python}" - "${outdir}" "${failed}" <<'PY'
from datetime import datetime, timezone
import json, sys
from pathlib import Path
out, failed = Path(sys.argv[1]), int(sys.argv[2])
path = out / "status.json"
status = json.loads(path.read_text(encoding="utf-8"))
status.update(status="complete" if not failed else "partial_with_errors",
              finished_at=datetime.now(timezone.utc).isoformat(), exit_code=failed,
              stages=[json.loads(line) for line in (out / "stages.jsonl").read_text(encoding="utf-8").splitlines()])
report = out / "evaluation" / "results.json"
if report.is_file():
    results = json.loads(report.read_text(encoding="utf-8"))
    status.update(n_valid_predictions=results["n_valid_predictions"], n_errors=results["n_errors"],
                  report=str(out / "evaluation" / "report.md"))
path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(status, ensure_ascii=False))
PY
exit "${failed}"
