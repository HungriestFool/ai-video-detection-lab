#!/bin/bash
set -euo pipefail
AIV_MS_BASE=/mnt/AI_Video_Lab_20261209
exec > >(tee -a "$AIV_MS_BASE/modelscope-first-launch.log") 2>&1
python3 - <<'CHECK_SOURCE'
from pathlib import Path
import hashlib, zipfile
archive=Path('/mnt/AI_Video_Lab_20261209/ai_video_detection_lab_modelscope_v6.zip')
expected='babc9dccf8242adb0c2e329e64c6b91bf8f56f773a41b4e7cca970becf36d470'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected, 'Source bundle checksum mismatch'
target=Path('/root/ai-video-modelscope-source')
target.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(archive) as package:
 for info in package.infolist():
  path=Path(info.filename)
  assert not path.is_absolute() and '..' not in path.parts
  assert ((info.external_attr >> 16) & 0o170000) != 0o120000
  output=target/path
  assert output.resolve()==output, 'Symlink destination'
  output.parent.mkdir(parents=True,exist_ok=True)
  data=package.read(info)
  if output.exists(): assert output.read_bytes()==data, 'Existing source differs'
  else: output.write_bytes(data)
print('Verified ModelScope deployment source:', expected, flush=True)
CHECK_SOURCE
export AIV_MS_SUBMISSION_ID=20261209-ms-01
export AIV_MS_PYTHON=/root/miniconda3/envs/myconda/bin/python
bash /root/ai-video-modelscope-source/scripts/run_modelscope_baseline.sh "$AIV_MS_BASE"
