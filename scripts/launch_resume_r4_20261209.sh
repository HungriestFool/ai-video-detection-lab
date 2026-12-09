#!/bin/bash
set -euo pipefail
set +x
TASK_STORAGE=/mnt/AI_Video_Lab_20261209
# A normal platform restart may invoke this entry more than once. Preserve the
# first attempt and idle for a bounded time instead of rewriting its evidence.
if ! mkdir "$TASK_STORAGE/resume-r4-launch.started" 2>/dev/null; then
  sleep 3600
  exit 0
fi
exec >> "$TASK_STORAGE/resume-r4-launch.log" 2>&1
TASK_PYTHON=$(command -v python3)
if [[ -x /root/miniconda3/envs/myconda/bin/python ]]; then TASK_PYTHON=/root/miniconda3/envs/myconda/bin/python; fi
set +e
"$TASK_PYTHON" - <<'VERIFY'
from pathlib import Path
import fcntl, hashlib, json, os, re, stat, subprocess, sys, zipfile

storage = Path('/mnt/AI_Video_Lab_20261209')
source = storage / 'expanded-resume-r4-source.zip'
expected = '1d74d31134157b58e1149ea5e570b9ac24d6e59f2ce9dce29290e014bf8d7d7d'
assert re.fullmatch(r'[0-9a-f]{64}', expected), 'Source package SHA has not been pinned'
assert source.is_file() and not source.is_symlink() and source.stat().st_size < 10000000
assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, 'Source package SHA mismatch'
destination = Path('/root/ai-video-resume-r4-source')
assert destination.resolve() == destination and not os.path.lexists(destination), 'Source directory already reserved'
with zipfile.ZipFile(source) as archive:
    entries = archive.infolist()
    assert 20 <= len(entries) <= 1000 and len({x.filename for x in entries}) == len(entries)
    assert sum(x.file_size for x in entries) < 10000000
    for info in entries:
        parts = info.filename.split('/')
        assert not info.is_dir() and not any(x in ('', '.', '..') for x in parts)
        assert not ('\\' in info.filename or '\x00' in info.filename)
        assert parts[0] in ('scripts', 'src', 'configs')
        assert stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG)
    destination.mkdir()
    for info in entries:
        target = destination / info.filename
        assert target.resolve() == target
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as output:
            output.write(archive.read(info))
print('Verified r4 source bundle', expected, flush=True)

# Only the recorded, failed import-probe attempt may be retired. Never remove
# models, an evaluation directory, a running bootstrap, or another backup.
old = storage / 'resume-bootstrap-r3'
assert old.is_dir() and not old.is_symlink()
with (old / 'bootstrap.lock').open('a+') as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    record = json.loads((old / 'status.json').read_text())
    assert record.get('state') == 'failed' and record.get('run_id') == 'r3'
    assert record.get('submission') == '20261209-ms-03'
    assert record.get('stage') == 'select_python'
    assert record.get('error', '').startswith('No compatible image Python/Torch2.6 CUDA BF16 stack')
    failures = json.loads((old / 'python-probe-failures.json').read_text())
    assert any((item.get('probe') or {}).get('stage') == 'torchvision_import' and
               (item.get('probe') or {}).get('torch') == '2.6.0+cu124' and
               '_distutils_hack' in item.get('diagnostic_tail', '') and
               'AssertionError' in item.get('diagnostic_tail', '') and
               'distutils/core.py' in item.get('diagnostic_tail', '') for item in failures)
    assert not os.path.lexists(storage / 'expanded-20261209-ms-03-r3'), 'r3 evaluation output exists'
    runtime = Path('/root/ai-video-modelscope-runtime/20261209-ms-03')
    project, backup = runtime / 'project', runtime / 'project.failed-r3'
    assert runtime.resolve() == runtime
    assert not os.path.lexists(backup), 'Refusing to replace a previous project backup'
    if os.path.lexists(project):
        assert project.is_dir() and not project.is_symlink()
        assert not os.path.lexists(project / 'third_party/native_scale')
        project.rename(backup)
        print('Preserved failed r3 source at', str(backup), flush=True)
    else:
        print('Previous local source absent after restart; restoring from verified bundle', flush=True)
    result = subprocess.run([
        'timeout', '--signal=TERM', '--kill-after=30s', '18000s', sys.executable,
        str(destination / 'scripts/bootstrap_expanded_resume.py'),
        '--storage', str(storage), '--submission', '20261209-ms-03', '--run-id', 'r4',
    ], pass_fds=(lock.fileno(),))
    raise SystemExit(result.returncode)
VERIFY
TASK_EXIT=$?
"$TASK_PYTHON" - "$TASK_STORAGE/resume-r4-launch-result.json" "$TASK_EXIT" <<'RESULT'
from datetime import datetime, timezone
from pathlib import Path
import json, sys
path = Path(sys.argv[1])
path.write_text(json.dumps({'exit_code': int(sys.argv[2]), 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
                            'bounded_idle_seconds': 3600, 'platform_exit_code': 0}, indent=2) + '\n')
print('r4 task exited:', sys.argv[2], '; evidence retained; bounded idle follows', flush=True)
RESULT
sleep 3600
exit 0
