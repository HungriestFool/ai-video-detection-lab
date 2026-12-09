#!/bin/bash
set -euo pipefail
AIV_MS_BASE=/mnt/AI_Video_Lab_20261209
exec > >(tee -a "$AIV_MS_BASE/modelscope-second-launch.log") 2>&1
python3 - <<'CHECK_SOURCE'
from pathlib import Path
import hashlib, zipfile
archive=Path('/mnt/AI_Video_Lab_20261209/ai_video_detection_lab_modelscope_v7.zip')
expected='8b4a6ca693344424641769926259431128366555c61941428481b1add6a6b065'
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
export AIV_MS_SUBMISSION_ID=20261209-ms-02
export AIV_MS_PYTHON=/root/miniconda3/envs/myconda/bin/python
bash /root/ai-video-modelscope-source/scripts/run_modelscope_baseline.sh "$AIV_MS_BASE"

if [[ -f "$AIV_MS_BASE/comparison_v1.ready.json" && -f "$AIV_MS_BASE/ai_video_comparison_v1.zip" ]]; then
  python3 - <<'VERIFY_CONTINUATION'
from pathlib import Path
import hashlib,json,zipfile
root=Path('/mnt/AI_Video_Lab_20261209')
ready=json.loads((root/'comparison_v1.ready.json').read_text())
assert ready['file']=='ai_video_comparison_v1.zip'
archive=root/ready['file']
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ready['sha256'], 'Continuation checksum mismatch'
target=Path('/root/ai-video-modelscope-runtime/20261209-ms-02/project')
allowed={'scripts/continue_comparison.sh','scripts/stage_data_for_comparison.py'}
with zipfile.ZipFile(archive) as package:
 assert set(package.namelist())==allowed and len(package.namelist())==len(allowed)
 for info in package.infolist():
  assert ((info.external_attr>>16)&0o170000)!=0o120000
  out=target/info.filename
  assert out.resolve()==out
  out.write_bytes(package.read(info))
print('Verified comparison continuation:',ready['sha256'],flush=True)
VERIFY_CONTINUATION
  bash /root/ai-video-modelscope-runtime/20261209-ms-02/project/scripts/continue_comparison.sh "$AIV_MS_BASE" "$AIV_MS_SUBMISSION_ID"
else
  echo 'Comparison continuation was not staged; first-model results are preserved.'
fi
