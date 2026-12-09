#!/bin/bash
set -euo pipefail
set +x
TASK_STORAGE=/mnt/AI_Video_Lab_20261209
exec >> "$TASK_STORAGE/fastdata-launch-20261209-01.log" 2>&1
TASK_PYTHON=$(command -v python3)
if [[ -x /root/miniconda3/envs/myconda/bin/python ]]; then TASK_PYTHON=/root/miniconda3/envs/myconda/bin/python; fi
"$TASK_PYTHON" - <<'VERIFY'
from pathlib import Path
import zipfile,hashlib,stat
source=Path('/mnt/AI_Video_Lab_20261209/fastdata-20261209-01.zip')
expected='52e4b5a89a4e46a49a24bc3ef4542a9f5b6abcc39541e9408863593966b2e8fc'
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected,'Source package SHA mismatch'
destination=Path('/root/ai-video-fastdata-runtime-20261209-01')
destination.mkdir(exist_ok=True)
with zipfile.ZipFile(source) as archive:
 names=archive.namelist()
 assert len(names)==len(set(names))==5
 assert sum(x.file_size for x in archive.infolist())<2000000
 for info in archive.infolist():
  p=Path(info.filename)
  assert not p.is_absolute() and '..' not in p.parts and p.parts[0] in ('scripts','configs')
  assert not info.is_dir() and not stat.S_ISLNK(info.external_attr>>16)
  target=destination/p
  assert target.resolve()==target
  target.parent.mkdir(parents=True,exist_ok=True)
  target.write_bytes(archive.read(info))
print('Verified CPU staging package',expected,flush=True)
VERIFY
exec timeout --signal=TERM --kill-after=20s 1200s "$TASK_PYTHON" /root/ai-video-fastdata-runtime-20261209-01/scripts/run_fast_data_sidecar.py --storage "$TASK_STORAGE"
