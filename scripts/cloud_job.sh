#!/usr/bin/env bash
# MatPool batch entrypoint. It uses normal container execution, not SSH/Jupyter.
# /mnt contains plain persistent files; Python environments and vendor code stay
# on local storage because the persistent mount does not support symlinks.
set -euo pipefail
set +x

source_project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
persist_root="${AIV_PERSIST_ROOT:-/mnt/ai-video}"
runtime_root="${AIV_RUNTIME_ROOT:-/root/ai-video-runtime}"
bootstrap_python="${AIV_BOOTSTRAP_PYTHON:-python3}"
data_mode="${AIV_DATA_MODE:-smoke}"
model_selection="${AIV_MODELS:-both}"
input_manifest="${AIV_INPUT_MANIFEST:-}"
job_id="${AIV_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
job_timeout="${AIV_JOB_TIMEOUT_SECONDS:-14400}"

usage() {
  cat <<'USAGE'
Usage: bash /mnt/project/scripts/cloud_job.sh [--plan | --help]

Run as the container's normal batch entrypoint. Configure MatPool's supported
stop/release-on-exit policy separately; this script exits and does not call an
undocumented billing or instance API. Do not use it to bypass an SSH/Jupyter
access restriction.

Environment:
  AIV_PERSIST_ROOT   Default /mnt/ai-video; models, data, logs and results
  AIV_RUNTIME_ROOT   Default /root/ai-video-runtime; must not be under /mnt
  AIV_JOB_ID         Optional unique run identifier; existing runs are preserved
  AIV_JOB_TIMEOUT_SECONDS  Default 14400; TERM then 45 seconds for final status
  AIV_DATA_MODE      smoke (default): only the same 30 initial videos
                    full: complete two mixed sets + 10 FilmBench clips
  AIV_MODELS        both (default), defakerone2, or native_scale
  AIV_INPUT_MANIFEST Optional existing JSONL; skip dataset downloads and use its videos
  AIV_BOOTSTRAP_PYTHON  Existing Python, default python3
  AIV_PYTHON        Optional explicit Python 3.11-3.13 for model environments
  AIV_MANAGED_PYTHON  1 (default): install local managed Python 3.12 if necessary
  AIV_PROBE_DOWNLOAD_SOURCES  1: measure public package/model/data routes first
  AIV_PROBE_ONLY     1: finish after recording on-host download probes
  AIV_REUSE_IMAGE_TORCH  1: explicitly reuse verified image Torch 2.6/vision 0.21
  AIV_DEFAKER_CONFIG Optional YAML, relative to the local project or absolute
  AIV_MIN_PERSIST_FREE_GB / AIV_MIN_LOCAL_FREE_GB  Defaults 45 / 25
  AIDETECT_DEVICE   Default cuda:0
  Torch profile is selected from the visible NVIDIA driver before installation:
    driver <570: torch2.6.0 / torchvision0.21.0 / CUDA11.8
    driver >=570: torch2.9.0 / torchvision0.24.0 / CUDA12.8
  DEFAKER_TORCH_VERSION / DEFAKER_TORCHVISION_VERSION / DEFAKER_TORCH_INDEX
  NATIVE_SCALE_TORCH_VERSION / NATIVE_SCALE_TORCHVISION_VERSION /
  NATIVE_SCALE_TORCH_INDEX (or TORCH_INDEX_URL) override those defaults.

Outputs: PERSIST/runs/JOB_ID/{status.json,events.jsonl,job.log,preflight-*.json,
                            source-manifest.json,baseline/}
Duplicate jobs are rejected by an exclusively created persistent lock file.
After an untrappable host loss, check that the old instance is stopped before
manually removing its stale .cloud_job.lock; the script never removes another
job's lock or existing result directory.
USAGE
}

if (($#)); then
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --plan)
      printf 'source=%s\npersistent=%s\nlocal_runtime=%s\ndata_mode=%s\nmodels=%s\ninput_manifest=%s\n' \
        "${source_project}" "${persist_root}" "${runtime_root}" "${data_mode}" "${model_selection}" "${input_manifest}"
      printf '%s\n' 'Stages: copy source; common preflight; labelled data; each selected model setup, weights, one-sample preflight and batch; combined report; exit.'
      exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
fi
case "${model_selection}" in
  both) models=(defakerone2 native_scale) ;;
  defakerone2|native_scale) models=("${model_selection}") ;;
  *) printf '%s\n' 'AIV_MODELS must be both, defakerone2, or native_scale.' >&2; exit 2 ;;
esac
if [[ ! "${job_id}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || [[ "${data_mode}" != full && "${data_mode}" != smoke ]]; then
  printf '%s\n' 'Invalid AIV_JOB_ID or AIV_DATA_MODE.' >&2; exit 2
fi
if [[ ! "${job_timeout}" =~ ^[1-9][0-9]*$ ]]; then
  printf '%s\n' 'AIV_JOB_TIMEOUT_SECONDS must be a positive integer.' >&2; exit 2
fi
if [[ "${AIV_TIMEOUT_ACTIVE:-0}" != 1 ]]; then
  command -v timeout >/dev/null
  export AIV_TIMEOUT_ACTIVE=1 AIV_JOB_ID="${job_id}"
  export AIV_TIMEOUT_DEADLINE="$(( $(date +%s) + job_timeout ))"
  # GNU timeout owns the process group, so a deadline also terminates installer
  # or model descendants. The child receives TERM and has time to save status.
  exec timeout --signal=TERM --kill-after=45s "${job_timeout}s" bash "${BASH_SOURCE[0]}"
fi
command -v "${bootstrap_python}" >/dev/null

# Resolve paths before enforcing the local/persistent separation.
mapfile -t paths < <("${bootstrap_python}" - "${persist_root}" "${runtime_root}" <<'PY'
from pathlib import Path
import sys
for value in sys.argv[1:]:
    print(Path(value).expanduser().resolve())
PY
)
if ((${#paths[@]} != 2)); then printf '%s\n' 'Path resolution failed.' >&2; exit 2; fi
persist_root="${paths[0]}"
runtime_root="${paths[1]}"
case "${runtime_root}/" in /mnt/*) printf '%s\n' 'Runtime must be on local storage, not /mnt.' >&2; exit 2 ;; esac
if [[ "${runtime_root}" == / || "${persist_root}" == / || "${persist_root}" == "${runtime_root}" ]]; then
  printf '%s\n' 'Unsafe or overlapping root directories.' >&2; exit 2
fi
case "${persist_root}/" in "${runtime_root}/"*|"${source_project}/"*) printf '%s\n' 'Persistent data must not be nested inside runtime or source code.' >&2; exit 2 ;; esac
case "${runtime_root}/" in "${persist_root}/"*) printf '%s\n' 'Runtime must not be nested inside persistent data.' >&2; exit 2 ;; esac

run_root="${persist_root}/runs/${job_id}"
local_project="${runtime_root}/projects/${job_id}"
models_root="${persist_root}/models"
data_root="${persist_root}/data"
lock_path="${persist_root}/.cloud_job.lock"
started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
stage="initializing"
job_outcome="failed"
lock_owned=0
active_pid=""

mkdir -p "${persist_root}/runs" "${runtime_root}" "${models_root}" "${data_root}"
# mkdir without -p is intentional: do not overwrite an earlier run.
mkdir "${run_root}"
exec > >(tee -a "${run_root}/job.log") 2>&1

write_status() {
  "${bootstrap_python}" - "${run_root}" "${job_id}" "$1" "${stage}" "$2" "${started_at}" \
    "${source_project}" "${local_project}" "${models_root}" "${data_root}" "$$" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import json, os, socket, sys
folder, job, state, stage, code, started, source, project, models, data, pid = sys.argv[1:]
root = Path(folder)
status = {"job_id": job, "state": state, "stage": stage, "exit_code": int(code) if code else None,
          "started_at": started, "updated_at": datetime.now(timezone.utc).isoformat(),
          "pid": int(pid), "host": socket.gethostname(), "source_project": source,
          "local_project": project, "models_root": models, "data_root": data,
          "run_root": folder, "log_path": str(root / "job.log"),
          "release_policy": "script exits; provider must separately apply its configured stop/release policy"}
report = root / "baseline" / "evaluation" / "report.md"
if report.is_file():
    status["report"] = str(report)
temporary = root / "status.json.tmp"
temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, root / "status.json")
with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(status, ensure_ascii=False) + "\n")
print(json.dumps({k: status[k] for k in ("updated_at", "state", "stage", "exit_code")}), flush=True)
PY
}

finish_job() {
  local code="$1"
  trap - EXIT INT TERM
  set +e
  # A timeout signals the tee process too; final logging must not depend on a
  # pipe whose reader may already have exited.
  exec >>"${run_root}/job.log" 2>&1
  if [[ "${code}" -eq 0 ]]; then job_outcome="complete"; fi
  write_status "${job_outcome}" "${code}"
  if [[ "${lock_owned}" -eq 1 ]]; then
    "${bootstrap_python}" - "${lock_path}" "${job_id}" <<'PY'
from pathlib import Path
import json, sys
path, expected = Path(sys.argv[1]), sys.argv[2]
if path.is_file() and not path.is_symlink():
    if json.loads(path.read_text(encoding="utf-8")).get("job_id") == expected:
        path.unlink()
PY
  fi
  printf 'Job ended with exit=%s; status=%s/status.json\n' "${code}" "${run_root}"
  exit "${code}"
}

interrupt_job() {
  job_outcome="interrupted"
  local code="$1"
  if [[ -n "${AIV_TIMEOUT_DEADLINE:-}" ]] && [[ "$(date +%s)" -ge "${AIV_TIMEOUT_DEADLINE}" ]]; then
    job_outcome="timed_out"
    code=124
  fi
  if [[ -n "${active_pid}" ]]; then kill -TERM "${active_pid}" 2>/dev/null || true; fi
  exit "${code}"
}
trap 'finish_job "$?"' EXIT
trap 'interrupt_job 130' INT
trap 'interrupt_job 143' TERM

# O_EXCL avoids reliance on flock support or symlinks on the persistent mount.
stage="acquiring_lock"
"${bootstrap_python}" - "${lock_path}" "${job_id}" "$$" "${started_at}" <<'PY'
import json, os, socket, sys
path, job, pid, started = sys.argv[1:]
try:
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
except FileExistsError:
    raise SystemExit(f"Another job or a stale lock exists: {path}. Verify the old instance before removing it.")
with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
    json.dump({"job_id": job, "pid": int(pid), "host": socket.gethostname(), "started_at": started}, stream)
PY
lock_owned=1
write_status running ""

run_step() {
  stage="$1"; shift
  write_status running ""
  # Explicit stdin is essential: noninteractive Bash otherwise gives an async
  # command /dev/null, discarding callers' Python here-documents.
  "$@" <&0 &
  active_pid=$!
  local code=0
  wait "${active_pid}" || code=$?
  active_pid=""
  if [[ "${code}" -ne 0 ]]; then
    printf 'Stage %s failed with exit=%s\n' "${stage}" "${code}" >&2
    return "${code}"
  fi
}

retry_download() {
  local attempt code=1
  for attempt in 1 2 3; do
    if "$@"; then return 0; else code=$?; fi
    if [[ "${attempt}" -lt 3 ]]; then
      printf 'Download attempt %s failed (exit=%s); retrying. Completed files may be reused; partial-file recovery depends on the downloader version.\n' "${attempt}" "${code}" >&2
      sleep "$((attempt * 5))"
    fi
  done
  return "${code}"
}

export PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export PIP_CACHE_DIR="${runtime_root}/cache/pip"
export HF_HOME="${runtime_root}/cache/huggingface"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export UV_CACHE_DIR="${runtime_root}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${runtime_root}/python"
export DEFAKER_VENV="${runtime_root}/venvs/defakerone2"
export NATIVE_SCALE_VENV="${runtime_root}/venvs/native-scale"
mkdir -p "${runtime_root}/cache" "${runtime_root}/venvs" "${runtime_root}/projects"

run_step storage_and_source "${bootstrap_python}" - "${source_project}" "${local_project}" \
  "${persist_root}" "${runtime_root}" "${run_root}" \
  "${AIV_MIN_PERSIST_FREE_GB:-45}" "${AIV_MIN_LOCAL_FREE_GB:-25}" <<'PY'
from pathlib import Path
import hashlib, json, os, shutil, sys, tempfile
source, destination, persistent, runtime, result = map(Path, sys.argv[1:6])
for path, minimum in ((persistent, float(sys.argv[6])), (runtime, float(sys.argv[7]))):
    free = shutil.disk_usage(path).free / 1e9
    print(f"Free disk at {path}: {free:.1f} GB; minimum {minimum:g} GB", flush=True)
    if free < minimum:
        raise SystemExit(f"Insufficient free storage at {path}")
with tempfile.TemporaryDirectory(prefix="symlink-check-", dir=runtime) as check:
    check = Path(check)
    (check / "target").write_text("local runtime")
    (check / "link").symlink_to(check / "target")
    assert (check / "link").read_text() == "local runtime"
required = ("cloud_job.sh", "preflight.py", "setup_defakerone2.sh", "setup_native_scale.sh",
            "fetch_defaker_weights.py", "fetch_cv_weights.py", "prepare_datasets.py", "run_baselines.sh", "evaluate.py")
for name in required:
    if not (source / "scripts" / name).is_file():
        raise SystemExit(f"Uploaded source is incomplete: scripts/{name}")
if destination.exists():
    raise SystemExit(f"Refusing to reuse an existing local source snapshot: {destination}")
destination.mkdir()
ignored = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
for name in ("src", "scripts", "configs", "tests", "docs"):
    tree = source / name
    if tree.is_dir():
        if any(p.is_symlink() for p in tree.rglob("*")):
            raise SystemExit(f"Source contains symlinks: {tree}")
        shutil.copytree(tree, destination / name, ignore=ignored)
for name in ("README.md", "GOAL.md", "PLAN.md", "pyproject.toml", "requirements.txt"):
    if (source / name).is_file() and not (source / name).is_symlink():
        shutil.copy2(source / name, destination / name)
files = [{"path": str(p.relative_to(destination)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size_bytes": p.stat().st_size}
         for p in sorted(destination.rglob("*")) if p.is_file()]
(result / "source-manifest.json").write_text(json.dumps({"source": str(source), "snapshot": str(destination), "files": files}, indent=2) + "\n")
print(f"Copied {len(files)} source files to local storage; no raw media or model weights copied.")
PY
cd "${local_project}"
defaker_config="${AIV_DEFAKER_CONFIG:-configs/models/defakerone2.yaml}"
if [[ "${defaker_config}" != /* ]]; then defaker_config="${local_project}/${defaker_config}"; fi
model_hf_endpoint="${AIV_HF_MODEL_ENDPOINT:-${AIV_HF_ENDPOINT:-https://huggingface.co}}"
data_hf_endpoint="${AIV_HF_DATA_ENDPOINT:-${AIV_HF_ENDPOINT:-https://huggingface.co}}"
defaker_source_probe_failed=0
if [[ "${AIV_PROBE_DOWNLOAD_SOURCES:-0}" == 1 ]]; then
  probe_groups=(pypi)
  if [[ -z "${input_manifest}" ]]; then probe_groups+=(hf); fi
  if [[ "${model_selection}" != native_scale ]]; then probe_groups+=(hf_model); fi
  probe_options=(--groups "${probe_groups[@]}" --output "${run_root}/download-probe.json")
  if [[ -z "${input_manifest}" || "${model_selection}" != native_scale ]]; then
    probe_options+=(--include-hf-mirror)
  fi
  probe_code=0
  run_step probe_download_sources "${bootstrap_python}" scripts/probe_download_sources.py \
    "${probe_options[@]}" || probe_code=$?
  if [[ "${probe_code}" -ne 0 ]]; then
    printf 'Some download probes failed; common package/data routes must succeed, while a Defaker-specific route failure is accounted for per model.\n' >&2
  fi
  mapfile -t selected_channels < <("${bootstrap_python}" - "${run_root}/download-probe.json" \
    "${model_hf_endpoint}" "${data_hf_endpoint}" "${probe_groups[@]}" <<'PY'
import json, runpy, sys
definitions = runpy.run_path('scripts/probe_download_sources.py')
sources = {item['id']: item for item in definitions['SOURCES']}
report = json.load(open(sys.argv[1]))
chosen = {}
for group in sys.argv[4:]:
    winner = report['selected'].get(group)
    if not winner and group == 'hf_model':
        continue
    if not winner or winner['source_id'] not in sources:
        raise SystemExit('Missing reviewed source for ' + group)
    source = sources[winner['source_id']]
    if source['group'] != group or winner['download_url'] != source['url']:
        raise SystemExit('Source identity disagrees with reviewed configuration')
    if not any(row['source_id'] == source['id'] and row['success'] for row in report['results']):
        raise SystemExit('Selected source did not finish the bounded sample')
    chosen[group] = source
print(chosen['pypi']['index_url'])
print(chosen['pypi']['url'])
print(chosen.get('hf_model', chosen.get('hf', {'endpoint': sys.argv[2]}))['endpoint'])
print(chosen.get('hf', {'endpoint': sys.argv[3]})['endpoint'])
print('1' if 'hf_model' in chosen else '0')
PY
)
  if ((${#selected_channels[@]} != 5)); then
    printf '%s\n' 'Download source selection could not be validated.' >&2; exit 2
  fi
  export PIP_INDEX_URL="${selected_channels[0]}" PIP_EXTRA_INDEX_URL=""
  export AIV_UV_WHEEL_URL="${selected_channels[1]}"
  model_hf_endpoint="${selected_channels[2]}"
  data_hf_endpoint="${selected_channels[3]}"
  if [[ "${model_selection}" != native_scale && "${selected_channels[4]}" != 1 ]]; then
    defaker_source_probe_failed=1
  fi
  printf 'Selected package index: %s\nModel endpoint: %s\nDataset endpoint: %s\n' \
    "${PIP_INDEX_URL}" "${model_hf_endpoint}" "${data_hf_endpoint}"
  if [[ "${AIV_PROBE_ONLY:-0}" == 1 ]]; then
    stage="finished_download_probe"; exit "${probe_code}"
  fi
fi

# Prefer an existing supported interpreter. Only if needed, install a managed
# interpreter into local runtime; never replace /usr/bin/python or system libs.
stage="select_python"
write_status running ""
"${bootstrap_python}" - "${runtime_root}" "${run_root}/python-discovery.json" \
  "${AIV_PYTHON:-}" "${bootstrap_python}" <<'PY'
import glob, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
runtime, output, explicit, bootstrap = sys.argv[1:]
roots = ["/opt/conda", "/opt/miniconda3", "/opt/miniconda", "/opt/anaconda3",
         "/root/miniconda3", "/root/miniconda", "/root/anaconda3", "/root/miniforge3",
         "/usr/local/miniconda3", "/usr/local/anaconda3", "/usr/local/conda"]
candidates = [explicit] if explicit else ["python3.12", "python3.11", "python3.13", bootstrap]
if not explicit:
    for root in roots:
        candidates.append(root + "/bin/python")
        candidates.extend(sorted(glob.glob(root + "/envs/*/bin/python")))
    candidates.extend(sorted(glob.glob("/root/.conda/envs/*/bin/python")))
probe = """import importlib.util, importlib.metadata, json, sys
def version(name):
    try: return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: return None
print(json.dumps({'version':list(sys.version_info[:3]),
    'venv':importlib.util.find_spec('venv') is not None,
    'ensurepip':importlib.util.find_spec('ensurepip') is not None,
    'base_pip':importlib.util.find_spec('pip') is not None,
    'torch':version('torch'), 'torchvision':version('torchvision')}))
"""
reuse_requested = os.environ.get('AIV_REUSE_IMAGE_TORCH') == '1'
report = {"selected": None, "candidates": []}
seen = set()
for name in candidates:
    path = shutil.which(name)
    if not path or str(Path(path).resolve()) in seen:
        continue
    seen.add(str(Path(path).resolve()))
    row = {"path": path, "venv_ready": False}
    try:
        result = subprocess.run([path, "-c", probe], capture_output=True, text=True, timeout=20)
        if result.returncode:
            raise RuntimeError((result.stderr.strip() or "Python probe failed")[-500:])
        row.update(json.loads(result.stdout.splitlines()[-1]))
        if not (3, 11) <= tuple(row["version"][:2]) <= (3, 13):
            row["reason"] = "Python version is outside 3.11-3.13"
        elif not row["venv"] or not row["ensurepip"]:
            row["reason"] = "venv or ensurepip is unavailable"
        elif reuse_requested and (not (row.get('torch') or '').startswith('2.6.')
                                  or not (row.get('torchvision') or '').startswith('0.21.')):
            row["reason"] = "Requested image reuse requires preinstalled Torch 2.6.x and torchvision 0.21.x"
        else:
            # Test exactly what setup scripts need, including a usable venv pip.
            # These temporary files remain on local storage and need no network.
            with tempfile.TemporaryDirectory(prefix="python-probe-", dir=runtime) as temporary:
                env_path = Path(temporary) / "env"
                created = subprocess.run([path, "-m", "venv", str(env_path)], capture_output=True, text=True, timeout=90)
                if created.returncode:
                    raise RuntimeError((created.stderr.strip() or created.stdout.strip() or "venv creation failed")[-500:])
                checked = subprocess.run([str(env_path / "bin/python"), "-m", "pip", "--version"], capture_output=True, text=True, timeout=20)
                if checked.returncode:
                    raise RuntimeError((checked.stderr.strip() or "venv pip unavailable")[-500:])
                row["venv_ready"] = True
                report["selected"] = path
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        row["reason"] = str(error)
    report["candidates"].append(row)
    print(json.dumps({"python_candidate": row}, ensure_ascii=False), flush=True)
    if report["selected"]:
        break
Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
if explicit and not report["selected"]:
    raise SystemExit("Explicit AIV_PYTHON cannot create a supported environment; see python-discovery.json")
PY
model_python="$("${bootstrap_python}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"] or "")' "${run_root}/python-discovery.json")"
if [[ -z "${model_python}" ]]; then
  if [[ "${AIV_REUSE_IMAGE_TORCH:-0}" == 1 ]]; then
    printf '%s\n' 'No existing interpreter has the requested reusable Torch stack; inspect python-discovery.json and choose a compatible image.' >&2
    exit 2
  fi
  if [[ "${AIV_MANAGED_PYTHON:-1}" != 1 ]]; then
    printf '%s\n' 'Python 3.11-3.13 is required; set AIV_PYTHON or allow local managed Python.' >&2; exit 2
  fi
  # Bootstrap uv from its verified official wheel using only the standard
  # library. The image's /usr/bin/python3 may have neither pip nor ensurepip.
  run_step install_python_manager "${bootstrap_python}" - "${runtime_root}/bootstrap" <<'PY'
import hashlib, json, os, platform, shutil, sys, urllib.request, zipfile
from pathlib import Path
if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
    raise SystemExit("Pinned uv bootstrap requires Linux x86_64; specify an existing AIV_PYTHON on other architectures")
root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
relative = 'packages/fa/8a/235e90024d54aa62a5a4f0afe05ae2be3d039ecb90e3cc0048e50bb14b8d/uv-0.9.4-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl'
official_url = 'https://files.pythonhosted.org/' + relative
allowed_urls = {official_url, 'https://pypi.tuna.tsinghua.edu.cn/' + relative,
                'https://mirrors.ustc.edu.cn/pypi/' + relative}
url = os.environ.get('AIV_UV_WHEEL_URL') or official_url
if url not in allowed_urls:
    raise SystemExit('The uv wheel URL is not a reviewed source of the pinned artifact')
expected = "d89f88df09d571f6d06228b32a6a71100905eb64343247317d363bcd774ee870"
wheel = root / "uv-0.9.4.whl"
def verified(path):
    return path.is_file() and not path.is_symlink() and path.stat().st_size == 21308444 and hashlib.sha256(path.read_bytes()).hexdigest() == expected
if not verified(wheel):
    partial = root / "uv-0.9.4.whl.part"
    if partial.is_symlink() or wheel.is_symlink():
        raise SystemExit("Refusing a symlink in the bootstrap download location")
    request = urllib.request.Request(url, headers={"User-Agent": "ai-video-detection-lab/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output, 1024 * 1024)
    if not verified(partial):
        raise SystemExit("Official uv wheel failed pinned size/SHA256 verification")
    partial.replace(wheel)
binary = root / "bin" / "uv"
binary.parent.mkdir(parents=True, exist_ok=True)
temporary = binary.with_name("uv.tmp")
if binary.is_symlink() or temporary.is_symlink():
    raise SystemExit("Refusing a symlink at the bootstrap executable path")
with zipfile.ZipFile(wheel) as archive:
    matches = [name for name in archive.namelist() if name.endswith(".data/scripts/uv")]
    if len(matches) != 1:
        raise SystemExit("Pinned uv wheel has an unexpected executable layout")
    temporary.write_bytes(archive.read(matches[0]))
os.chmod(temporary, 0o755)
temporary.replace(binary)
print(json.dumps({"uv_bootstrap": str(binary), "version": "0.9.4", "sha256": expected, "pip_required": False}), flush=True)
PY
  run_step verify_python_manager "${runtime_root}/bootstrap/bin/uv" --version
  run_step install_python "${runtime_root}/bootstrap/bin/uv" python install 3.12
  model_python="$("${runtime_root}/bootstrap/bin/uv" python find --managed-python --no-project 3.12)"
fi
"${model_python}" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,13), "Python 3.11-3.13 required"'
export DEFAKER_PYTHON="${model_python}" NATIVE_SCALE_PYTHON="${model_python}" AIDETECT_PYTHON="${model_python}"

run_step preflight_before "${model_python}" scripts/preflight.py \
  --project-root "${local_project}" --models-root "${models_root}" --data-root "${data_root}" \
  --results-root "${run_root}" --output "${run_root}/preflight-before.json" --require-gpu
command -v nvidia-smi >/dev/null
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv

stage="select_torch_profile"
write_status running ""
driver_major="$("${model_python}" - "${run_root}/preflight-before.json" <<'PY'
import json, sys
from pathlib import Path
devices = json.loads(Path(sys.argv[1]).read_text())["gpus"].get("devices", [])
if not devices:
    raise SystemExit("Cannot select a Torch profile without a verified NVIDIA driver")
print(min(int(device["driver_version"].split(".")[0]) for device in devices))
PY
)"
if [[ "${AIV_REUSE_IMAGE_TORCH:-0}" == 1 ]]; then
  mapfile -t image_torch < <("${model_python}" - <<'PY'
import torch, torchvision
assert torch.cuda.is_available(), 'Preinstalled Torch cannot access the GPU'
assert torch.cuda.is_bf16_supported(), 'Preinstalled Torch cannot use BF16'
print(torch.__version__)
print(torchvision.__version__)
print(torch.version.cuda)
PY
)
  if ((${#image_torch[@]} != 3)); then
    printf '%s\n' 'Unable to inspect the requested preinstalled Torch runtime.' >&2; exit 2
  fi
  torch_profile="preinstalled_image_torch"
  default_torch="${image_torch[0]}"; default_torchvision="${image_torch[1]}"
  # Retained only as metadata/fallback configuration; the explicit reuse branch
  # in each setup script must skip downloading Torch and torchvision.
  default_torch_index="https://download.pytorch.org/whl/cu${image_torch[2]//./}"
elif ((driver_major < 570)); then
  torch_profile="cuda118_driver_compatibility"
  default_torch="2.6.0"; default_torchvision="0.21.0"
  default_torch_index="https://download.pytorch.org/whl/cu118"
else
  torch_profile="cuda128"
  default_torch="2.9.0"; default_torchvision="0.24.0"
  default_torch_index="https://download.pytorch.org/whl/cu128"
fi
export DEFAKER_TORCH_VERSION="${DEFAKER_TORCH_VERSION:-${default_torch}}"
export DEFAKER_TORCHVISION_VERSION="${DEFAKER_TORCHVISION_VERSION:-${default_torchvision}}"
export DEFAKER_TORCH_INDEX="${DEFAKER_TORCH_INDEX:-${default_torch_index}}"
export NATIVE_SCALE_TORCH_VERSION="${NATIVE_SCALE_TORCH_VERSION:-${default_torch}}"
export NATIVE_SCALE_TORCHVISION_VERSION="${NATIVE_SCALE_TORCHVISION_VERSION:-${default_torchvision}}"
export TORCH_INDEX_URL="${TORCH_INDEX_URL:-${default_torch_index}}"
export NATIVE_SCALE_TORCH_INDEX="${NATIVE_SCALE_TORCH_INDEX:-${TORCH_INDEX_URL}}"
"${model_python}" - "${run_root}/torch-profile.json" "${torch_profile}" "${driver_major}" <<'PY'
import json, os, sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
def clean_index(value):
    parsed = urlsplit(value)
    host = parsed.hostname or ""
    if parsed.port:
        host += ":" + str(parsed.port)
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))
profile = {"profile": sys.argv[2], "minimum_driver_major": int(sys.argv[3]),
           "reuse_image_torch": os.environ.get('AIV_REUSE_IMAGE_TORCH') == '1',
           "validation": "official package and interface compatibility checked; target GPU forward pass remains to be verified"}
for model, prefix in (("defakerone2", "DEFAKER"), ("native_scale", "NATIVE_SCALE")):
    profile[model] = {"torch": os.environ[prefix + "_TORCH_VERSION"],
                      "torchvision": os.environ[prefix + "_TORCHVISION_VERSION"],
                      "index": clean_index(os.environ[prefix + "_TORCH_INDEX"])}
Path(sys.argv[1]).write_text(json.dumps(profile, indent=2) + "\n")
print(json.dumps(profile), flush=True)
PY

# Shared data needs only the selected base Python and its standard library.
# A data failure is common to every model and remains a fatal job error.
if [[ -n "${input_manifest}" ]]; then
  data_source_kind="pre-staged"
else
  run_step prepare_datasets retry_download "${model_python}" scripts/prepare_datasets.py \
    --root "${data_root}" --mode "${data_mode}" --hf-endpoint "${data_hf_endpoint}"
  input_manifest="${data_root}/manifests/smoke.jsonl"
  data_source_kind="downloaded"
fi

baseline_root="${run_root}/baseline"
run_step lock_baseline_manifest "${model_python}" - "${input_manifest}" \
  "${baseline_root}" "${data_source_kind}" "${models[@]}" <<'PY'
from collections import Counter
from datetime import datetime, timezone
import hashlib, json
from pathlib import Path
import sys
sys.path.insert(0, 'scripts')
from evaluate import read_jsonl, validate_manifest
source, destination, source_kind, *models = sys.argv[1:]
source, destination = Path(source).resolve(), Path(destination)
rows = read_jsonl(source)
validate_manifest(rows)
for row in rows:
    path = Path(row['path']).expanduser()
    path = path.resolve() if path.is_absolute() else (source.parent / path).resolve()
    if row.get('available') is False or not path.is_file():
        raise SystemExit('Required dataset video is unavailable: ' + row['sample_id'])
    row['path'] = str(path)
destination.mkdir()
for name in ('model-runs', 'logs', 'preflight'):
    (destination / name).mkdir()
locked = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
(destination / 'manifest.jsonl').write_text(locked, encoding='utf-8')
(destination / 'preflight/manifest.jsonl').write_text(json.dumps(rows[0], ensure_ascii=False) + '\n', encoding='utf-8')
status = {'status': 'prepared', 'started_at': datetime.now(timezone.utc).isoformat(),
          'models': models, 'samples': len(rows), 'expected_predictions': len(models) * len(rows),
          'datasets': dict(Counter(row['dataset'] for row in rows)),
          'source_manifest': str(source), 'source_manifest_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
          'locked_manifest_sha256': hashlib.sha256(locked.encode()).hexdigest(),
          'preflight_sample_id': rows[0]['sample_id'], 'model_stages': []}
status['data_source'] = {'kind': source_kind, 'manifest': str(source),
                         'manifest_sha256': status['source_manifest_sha256'],
                         'dataset_downloads_skipped': source_kind == 'pre-staged',
                         'samples': len(rows), 'datasets': status['datasets']}
(destination.parent / 'data-source.json').write_text(json.dumps(status['data_source'], indent=2) + '\n')
(destination / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
print(json.dumps(status), flush=True)
PY

run_one_model() {
  local model="$1" model_out="${baseline_root}/model-runs/$1"
  if [[ "${model}" == defakerone2 ]]; then
    if [[ "${defaker_source_probe_failed}" -ne 0 ]]; then
      stage="defakerone2_source_probe"
      printf '%s\n' 'Defaker skipped: its weight source probe found no eligible route.' >&2
      return 1
    fi
    if [[ ! -f "${defaker_config}" ]]; then
      stage="defakerone2_config"
      printf 'Defaker configuration is missing: %s\n' "${defaker_config}" >&2
      return 2
    fi
    run_step setup_defakerone2 bash scripts/setup_defakerone2.sh || return "$?"
    run_step preflight_after_defakerone2 "${DEFAKER_VENV}/bin/python" scripts/preflight.py \
      --project-root "${local_project}" --models-root "${models_root}" --data-root "${data_root}" \
      --results-root "${run_root}" --output "${run_root}/preflight-after.json" \
      --check-runtime --require-gpu || return "$?"
    local -a download_args=(--dest "${models_root}/defakerone2" --hf-endpoint "${model_hf_endpoint}")
    if [[ -f configs/defakerone2-preview.catalog.json ]]; then
      download_args+=(--catalog-file configs/defakerone2-preview.catalog.json)
    fi
    run_step download_defakerone2 retry_download "${DEFAKER_VENV}/bin/python" \
      scripts/fetch_defaker_weights.py "${download_args[@]}" || return "$?"
    run_step defakerone2_baseline bash scripts/run_baselines.sh --models defakerone2 \
      --manifest "${baseline_root}/manifest.jsonl" --outdir "${model_out}" \
      --defaker-config "${defaker_config}" \
      --defaker-model "${models_root}/defakerone2/preview" || return "$?"
  else
    run_step setup_native_scale bash scripts/setup_native_scale.sh || return "$?"
    run_step native_gpu_check "${NATIVE_SCALE_VENV}/bin/python" - <<'PY' || return "$?"
import torch
assert torch.cuda.is_available(), "Native-Scale environment cannot access CUDA"
assert torch.cuda.is_bf16_supported(), "The selected GPU/runtime does not support BF16"
probe = torch.ones(1, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
print({"gpu": torch.cuda.get_device_name(0), "probe": probe.item(), "torch": torch.__version__}, flush=True)
PY
    run_step download_native_scale retry_download "${NATIVE_SCALE_VENV}/bin/python" scripts/fetch_cv_weights.py \
      --variant 720p --output-dir "${models_root}/native_scale" \
      --base-output-dir "${models_root}/Qwen2.5-VL-3B-Instruct" --hf-endpoint "${model_hf_endpoint}" || return "$?"
    run_step native_scale_baseline bash scripts/run_baselines.sh --models native_scale \
      --manifest "${baseline_root}/manifest.jsonl" --outdir "${model_out}" \
      --native-checkpoint "${models_root}/native_scale/Qwen2.5ViT-720p.pth" \
      --native-base "${models_root}/Qwen2.5-VL-3B-Instruct" \
      --native-source "${local_project}/third_party/native_scale" || return "$?"
  fi
}

baseline_code=0
prediction_args=()
for model in "${models[@]}"; do
  model_code=0
  run_one_model "${model}" || model_code=$?
  if [[ "${model_code}" -ne 0 ]]; then baseline_code=1; fi
  # Preserve partial predictions, or an empty file when setup/download failed.
  # The evaluator counts every missing row; no fabricated predictions are made.
  "${model_python}" - "${baseline_root}" "${model}" "${model_code}" "${stage}" <<'PY'
from datetime import datetime, timezone
import json, shutil, sys
from pathlib import Path
root, model, code, stage = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
child = root / 'model-runs' / model
predictions = child / (model + '.jsonl')
target = root / (model + '.jsonl')
if predictions.is_file():
    shutil.copy2(predictions, target)
else:
    target.write_text('', encoding='utf-8')
preflight = child / 'preflight' / (model + '.jsonl')
if preflight.is_file():
    shutil.copy2(preflight, root / 'preflight' / preflight.name)
for path in (child / 'logs').glob('*.log'):
    name = path.name if path.name.startswith(model) else model + '_' + path.name
    shutil.copy2(path, root / 'logs' / name)
record = {'model': model, 'status': 'complete' if code == 0 else 'failed',
          'exit_code': code, 'last_stage': stage, 'model_outdir': str(child),
          'finished_at': datetime.now(timezone.utc).isoformat()}
with (root / 'model-stages.jsonl').open('a', encoding='utf-8') as handle:
    handle.write(json.dumps(record) + '\n')
status_path = root / 'status.json'
status = json.loads(status_path.read_text())
status.update(status='running')
status['model_stages'].append(record)
status_path.write_text(json.dumps(status, indent=2) + '\n')
print(json.dumps(record), flush=True)
PY
  prediction_args+=("${model}=${baseline_root}/${model}.jsonl")
done

evaluation_code=0
run_step baseline_and_report "${model_python}" scripts/evaluate.py \
  --manifest "${baseline_root}/manifest.jsonl" --predictions "${prediction_args[@]}" \
  --outdir "${baseline_root}/evaluation" || evaluation_code=$?
if [[ "${evaluation_code}" -ne 0 ]]; then baseline_code=1; fi
"${model_python}" - "${baseline_root}" "${baseline_code}" <<'PY'
from datetime import datetime, timezone
import json, sys
from pathlib import Path
root, code = Path(sys.argv[1]), int(sys.argv[2])
path = root / 'status.json'
status = json.loads(path.read_text())
status.update(status='complete' if code == 0 else 'partial_with_errors', exit_code=code,
              finished_at=datetime.now(timezone.utc).isoformat())
report = root / 'evaluation/results.json'
if report.is_file():
    results = json.loads(report.read_text())
    status.update(n_valid_predictions=results['n_valid_predictions'], n_errors=results['n_errors'],
                  report=str(root / 'evaluation/report.md'))
path.write_text(json.dumps(status, indent=2) + '\n')
print(json.dumps(status), flush=True)
PY
if [[ "${baseline_code}" -eq 0 ]]; then
  job_outcome="complete"
else
  job_outcome="partial_with_errors"
fi
stage="finished"
exit "${baseline_code}"
