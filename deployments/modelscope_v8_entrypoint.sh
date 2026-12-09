#!/bin/bash
set -euo pipefail
set +x
AIV_MS_BASE=/mnt/AI_Video_Lab_20261209
exec > >(tee -a "$AIV_MS_BASE/modelscope-third-launch.log") 2>&1
python3 - <<'CHECK_SOURCE'
from pathlib import Path
import hashlib,zipfile
archive=Path('/mnt/AI_Video_Lab_20261209/ai_video_detection_lab_modelscope_v8.zip')
expected='434e33488da620f01c227b42fb04d78f10e1b0baa32d75736478964ed9f5f911'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected, 'Source bundle checksum mismatch'
target=Path('/root/ai-video-modelscope-v8-source')
target.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(archive) as package:
 assert len(package.namelist())==len(set(package.namelist()))
 for info in package.infolist():
  path=Path(info.filename)
  assert not path.is_absolute() and '..' not in path.parts
  assert path.parts[0] in {'scripts','src','configs'}
  assert not info.is_dir() and ((info.external_attr >> 16)&0o170000)!=0o120000
  output=target/path
  assert output.resolve()==output, 'Symlink destination'
  output.parent.mkdir(parents=True,exist_ok=True)
  data=package.read(info)
  if output.exists(): assert output.read_bytes()==data, 'Existing source differs'
  else: output.write_bytes(data)
print('Verified ModelScope v8 deployment source:', expected, flush=True)
CHECK_SOURCE
exec python3 /root/ai-video-modelscope-v8-source/scripts/modelscope_session.py \
 --source /root/ai-video-modelscope-v8-source \
 --storage "$AIV_MS_BASE" --submission 20261209-ms-03 --repair-wait-seconds 2700
