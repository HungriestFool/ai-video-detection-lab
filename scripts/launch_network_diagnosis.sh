#!/usr/bin/env bash
# Independent, bounded network diagnosis; no package installation or tunnels.
set -euo pipefail
set +x
root="${1:-/mnt/AI_Video_Lab_20261209}"
case "$root" in /mnt/*) ;; *) echo 'Expected the existing task directory under /mnt' >&2; exit 2 ;; esac
run="$root/network-diagnosis-20261209-01"
# Reserve once so a provider restart cannot repeat downloads.
if ! mkdir "$run" 2>/dev/null; then
  echo 'Diagnostic reservation already exists; no repeated execution.'
  exit 0
fi
exec > >(tee -a "$run/diagnosis.log") 2>&1
trap 'rc=$?; printf "{\"exit_code\":%s,\"ended_at_utc\":\"%s\"}\n" "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$run/launcher-result.json"' EXIT
date -u +%Y-%m-%dT%H:%M:%SZ
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$run/gpu.txt" 2>&1 || true
python3 - "$run/environment.json" <<'PY'
from pathlib import Path
import glob, json, shutil, subprocess, sys
candidates = [shutil.which(v) for v in ('python3', 'python3.11', 'python3.12')]
for base in ('/root/miniconda3', '/opt/conda', '/root/anaconda3', '/usr/local/anaconda3'):
    candidates.append(base + '/bin/python')
    candidates.extend(glob.glob(base + '/envs/*/bin/python'))
records, seen = [], set()
code = '''import sys,json,importlib.metadata as m
def version(name):
 try: return m.version(name)
 except m.PackageNotFoundError: return None
print(json.dumps(dict(python=sys.version.split()[0], executable=sys.executable, torch=version("torch"), torchvision=version("torchvision"), pip=version("pip"))))
'''
for candidate in candidates:
    if not candidate or not Path(candidate).is_file():
        continue
    resolved = str(Path(candidate).resolve())
    if resolved in seen:
        continue
    seen.add(resolved)
    try:
        result = subprocess.run([candidate, '-c', code], capture_output=True, text=True, timeout=6)
        records.append(json.loads(result.stdout) if result.returncode == 0 else {'path': candidate, 'exit_code': result.returncode})
    except Exception as error:
        records.append({'path': candidate, 'error_type': type(error).__name__})
Path(sys.argv[1]).write_text(json.dumps(records, indent=2) + '\n')
print(json.dumps({'python_environments': records}), flush=True)
PY
network_code=0
timeout --signal=TERM --kill-after=5s 110s python3 "$root/diagnose_download_network.py" --output "$run/network.json" || network_code=$?
probe_code=0
timeout --signal=TERM --kill-after=5s 110s python3 "$root/project/scripts/probe_download_sources.py" --groups pypi hf hf_model --include-hf-mirror --output "$run/download-probe.json" --label matpool-region1-a4000 || probe_code=$?
printf '{"network_exit_code":%s,"probe_exit_code":%s}\n' "$network_code" "$probe_code" > "$run/probe-exits.json"
echo 'Bounded diagnosis finished. See network.json, download-probe.json, environment.json and probe-exits.json.'
