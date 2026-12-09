#!/bin/bash
set -euo pipefail
set +x
TASK_STORAGE=/mnt/AI_Video_Lab_20261209
exec >> "$TASK_STORAGE/fastfilm-launch-20261209-01.log" 2>&1
TASK_PYTHON=$(command -v python3)
if [[ -x /root/miniconda3/envs/myconda/bin/python ]]; then TASK_PYTHON=/root/miniconda3/envs/myconda/bin/python; fi
"$TASK_PYTHON" - <<'VERIFY'
from pathlib import Path
import zipfile,hashlib,stat
source=Path('/mnt/AI_Video_Lab_20261209/fastfilm-20261209-01.zip')
expected='4f07b98b63bd79d35a5d9d28aa54c1e1f55172440c2a42cc700529b27d4ab387'
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected,'Source package SHA mismatch'
destination=Path('/root/ai-video-fastfilm-runtime-20261209-01')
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
print('Verified Film staging package',expected,flush=True)
VERIFY
exec timeout --signal=TERM --kill-after=20s 960s "$TASK_PYTHON" /root/ai-video-fastfilm-runtime-20261209-01/scripts/stage_filmbench_fast.py --root "$TASK_STORAGE/artifacts/data" --catalog /root/ai-video-fastfilm-runtime-20261209-01/configs/expanded300.catalog.json --catalog-sha256 e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af --outdir "$TASK_STORAGE/20261209-fastfilm-01" --scratch-root /tmp/ai-video-film-stage --workers 12 --max-seconds 900
