#!/bin/bash
set -euo pipefail
set +x
TASK_STORAGE=/mnt/AI_Video_Lab_20261209
exec >> "$TASK_STORAGE/resume-r2-launch.log" 2>&1
TASK_PYTHON=$(command -v python3)
if [[ -x /root/miniconda3/envs/myconda/bin/python ]]; then TASK_PYTHON=/root/miniconda3/envs/myconda/bin/python; fi
"$TASK_PYTHON" - <<'VERIFY'
from pathlib import Path
import zipfile,hashlib,stat
source=Path('/mnt/AI_Video_Lab_20261209/expanded-resume-r2-source.zip')
expected='c58ebf823e91a86b89f2a918c4b9a7d9760e081d5988a79ae6a7dc9d79a8157a'
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected,'Source package SHA mismatch'
destination=Path('/root/ai-video-resume-r2-source')
assert destination.resolve()==destination
assert not destination.exists(),'Source directory already reserved; not executing twice'
destination.mkdir()
with zipfile.ZipFile(source) as archive:
 names=archive.namelist()
 assert len(names)==len(set(names))==55
 assert sum(x.file_size for x in archive.infolist())<5000000
 for info in archive.infolist():
  p=Path(info.filename)
  assert not p.is_absolute() and '..' not in p.parts and p.parts[0] in ('scripts','src','configs')
  assert not info.is_dir() and not stat.S_ISLNK(info.external_attr>>16)
  target=destination/p
  assert target.resolve()==target
  target.parent.mkdir(parents=True,exist_ok=True)
  target.write_bytes(archive.read(info))
print('Verified r2 source bundle',expected,flush=True)
VERIFY
exec timeout --signal=TERM --kill-after=30s 18000s "$TASK_PYTHON" /root/ai-video-resume-r2-source/scripts/bootstrap_expanded_resume.py --storage "$TASK_STORAGE" --submission 20261209-ms-03 --run-id r2
