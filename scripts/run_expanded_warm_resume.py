#!/usr/bin/env python3
"""Start an independent r2 evaluation from the saved, already installed runtime.

Place this file beside the frozen run_expanded_evaluation.py in a separate
resume-code directory. The model project, adapters, settings and r1 outputs are
not rewritten. No pip, model download, or additional repair listener is used.
After a bounded wait for the CPU data sidecar, the original pinned downloader may
finish missing selected videos and its own partial files; it never fetches full
ZIP archives or selects replacement samples.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback


CATALOG_SHA = 'e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af'
NATIVE_INDEX_SHA = '38d6f3551eeef47b3ef16756b62d6051f7d107f7d79e7386fc3e59c8a03c6d08'
NATIVE_SOURCE_SHA = '1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d'
CPU_TERMINAL_STATES = {'complete', 'partial', 'failed', 'source_rejected', 'interrupted', 'timeout'}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def parse_utc(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('CPU fallback time must have an explicit timezone')
    return result.astimezone(timezone.utc)


def cpu_is_finished(path):
    if path is None or not path.is_file():
        return False
    if path.is_symlink() or path.stat().st_size > 1024 * 1024:
        raise ValueError('Invalid CPU status file')
    value = json.loads(path.read_text())
    return value.get('state') in CPU_TERMINAL_STATES


def install_class(base, args):
    class WarmRun(base.ExpandedRun):
        def __init__(self):
            # Do not invoke the original constructor: it intentionally owns r1.
            self.storage, self.submission = args.storage, args.submission
            self.runtime = Path('/root/ai-video-modelscope-runtime') / self.submission
            self.project = self.runtime / 'project'
            self.folder = self.storage / f'expanded-{self.submission}-{args.run_id}'
            self.folder.mkdir(exist_ok=False)
            (self.folder / 'logs').mkdir()
            self.image_python = args.image_python
            self.defaker_python = self.runtime / 'venvs/defakerone2/bin/python'
            self.native_python = self.runtime / 'venvs/native-scale-comparison/bin/python'
            self.data = self.storage / 'artifacts/data'
            self.manifest = self.folder / 'manifest.jsonl'
            self.codes, self.child = {}, None
            self.native_index_sha256 = None
            self.native_shard_attempted = True  # Never consume a transfer ready file.
            self.started = time.monotonic()
            self.deadline = self.started + args.max_seconds
            self.cleanup_deadline = self.deadline + 60
            self.stage_name = 'initializing_warm_continuation'
            self.env = os.environ.copy()
            self.env.update(PYTHONUNBUFFERED='1', HF_HUB_DISABLE_TELEMETRY='1')
            for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
                self.env.pop(name, None)
            self.status('running', plan={
                'run_id': args.run_id, 'runtime_submission': self.submission,
                'unique_videos': 300, 'baseline_predictions': 600,
                'finetuning': False, 'environment_installation': False,
                'model_network_downloads': False, 'rechecks_separate_from_baseline': True,
                'data_stage_budget_s': args.data_seconds,
                'missing_selected_video_downloads_not_before_utc': args.data_fallback_after.isoformat(),
                'overall_work_budget_s': args.max_seconds,
                'baseline_stage_budget_s': 3000, 'recheck_stage_budget_s': 5400,
                'recheck_protocol': 'unchanged_overlapping_original_frame_windows',
            })
            files = [Path(__file__).resolve(), Path(base.__file__).resolve(),
                     self.project / 'src/aidetect/models/defakerone2.py',
                     self.project / 'src/aidetect/models/native_scale.py',
                     self.project / 'configs/models/defakerone2_16gb.yaml',
                     self.project / 'configs/models/native_scale.yaml']
            base.atomic_json(self.folder / 'continuation-source.json', {
                'created_at_utc': base.utc(), 'original_run_unchanged': str(self.storage / f'expanded-{self.submission}-r1'),
                'files': [{'name': path.name, 'path': str(path), 'sha256': digest(path)} for path in files],
                'data_catalog_sha256': CATALOG_SHA,
            })

        def native_weights_verified(self, checkpoint):
            if checkpoint is None:
                raise RuntimeError('Verified existing Native checkpoint is required; no download fallback')
            if self.native_index_sha256:
                if digest(checkpoint) != NATIVE_INDEX_SHA:
                    raise ValueError('Native index SHA mismatch')
                index = json.loads(checkpoint.read_text())
                metadata = index['metadata']
                if metadata['source_checkpoint_sha256'] != NATIVE_SOURCE_SHA:
                    raise ValueError('Native source checkpoint identity mismatch')
                files = metadata['shard_files']
                if set(index['weight_map'].values()) != set(files):
                    raise ValueError('Native shard coverage mismatch')
                for name, spec in files.items():
                    path = checkpoint.parent / name
                    if (Path(name).name != name or path.is_symlink() or not path.is_file()
                            or path.resolve().parent != checkpoint.parent.resolve()
                            or path.stat().st_size != spec['size_bytes'] or digest(path) != spec['sha256']):
                        raise ValueError('Native shard full-file verification failed')
                base.atomic_json(self.folder / 'native-warm-verified.json', {
                    'format': 'safetensors_sharded', 'index_sha256': NATIVE_INDEX_SHA,
                    'source_checkpoint_sha256': NATIVE_SOURCE_SHA, 'shard_files': files,
                    'verified_at_utc': base.utc(), 'network_downloads': False,
                })
            return checkpoint

        def try_native(self, include_old=False, allow_transfer=False):
            # Fixed, existing NAS/SSD artifacts only. No signed transfer or Drive.
            return self.native_weights_verified(super().try_native(include_old=False, allow_transfer=False))

        def guarded_data_stage(self, name, command):
            import prepare_expanded300 as dataset
            catalog, _ = dataset.load_catalog(self.project / 'configs/expanded300.catalog.json', CATALOG_SHA)
            deadline = min(self.deadline, time.monotonic() + args.data_seconds)
            last_status = 0.0
            while True:
                present = 0
                for row in catalog['rows']:
                    path = dataset.d.safe_target(self.data / 'datasets' / row['dataset'], row['archive_member'])
                    if path.is_file() and path.stat().st_size == row['size_bytes']:
                        present += 1
                cpu_finished = cpu_is_finished(args.cpu_status)
                fallback_allowed = datetime.now(timezone.utc) >= args.data_fallback_after
                if present == 300 or cpu_finished or fallback_allowed:
                    self.stage_name = 'checking_existing_data_before_original_prepare'
                    self.status('running', data_final_names_present=present,
                                cpu_sidecar_terminal=cpu_finished,
                                missing_selected_video_resume_allowed=cpu_finished or fallback_allowed,
                                detail='Original fixed preparer reuses verified finals and may finish only missing selected videos; no full archive mode')
                    remaining = max(0, int(deadline - time.monotonic()))
                    if not remaining:
                        break
                    return super().run_stage(name, command, remaining)
                if time.monotonic() >= deadline:
                    break
                if time.monotonic() - last_status >= 30:
                    self.stage_name = 'awaiting_cpu_selected_video_completion'
                    self.status('running', data_final_names_present=present,
                                required_final_names=300, remaining_data_budget_s=round(deadline - time.monotonic(), 1))
                    last_status = time.monotonic()
                time.sleep(min(5, max(0, deadline - time.monotonic())))
            self.codes[name] = 124
            self.status('running', detail='Bounded data budget exhausted; no incomplete manifest substituted')
            return 124

        def run_stage(self, name, command, timeout):
            if name == 'prepare_expanded300':
                return self.guarded_data_stage(name, command)
            if name in ('defaker300', 'native300'):
                timeout = 3000
            elif name in ('defaker_fullcoverage', 'native_fullcoverage'):
                timeout = 5400
            if name == 'evaluation' and time.monotonic() >= self.deadline:
                saved = self.deadline
                try:
                    self.deadline = self.cleanup_deadline
                    return super().run_stage(name, command, min(timeout, 60))
                finally:
                    self.deadline = saved
            return super().run_stage(name, command, timeout)

        def execute(self):
            for label, python, expected_transformers in (
                ('defaker', self.defaker_python, '5.2.0'),
                ('native', self.native_python, '5.27.0'),
            ):
                if not python.is_file():
                    raise RuntimeError('Saved model environment is missing: ' + label)
                command = [python, '-c',
                    "import json,sys,torch,transformers;"
                    "assert transformers.__version__==sys.argv[1];"
                    "assert torch.cuda.is_available();assert torch.cuda.is_bf16_supported();"
                    "x=torch.ones((16,16),device='cuda',dtype=torch.bfloat16);"
                    "assert (x@x).float().sum().item()==4096;"
                    "print(json.dumps({'torch':torch.__version__,'transformers':transformers.__version__,"
                    "'cuda_runtime':torch.version.cuda,'bf16_cuda_probe_passed':True}));",
                    expected_transformers]
                if self.run_stage('warm_' + label + '_cuda_preflight', command, 120):
                    raise RuntimeError('Warm CUDA preflight failed: ' + label)
            return super().execute()

    return WarmRun


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', required=True, type=Path)
    parser.add_argument('--submission', required=True)
    parser.add_argument('--run-id', default='r2')
    parser.add_argument('--image-python', type=Path,
                        default=Path(os.environ.get('AIV_MS_PYTHON') or os.environ.get('AIV_IMAGE_PYTHON')
                                     or '/root/miniconda3/envs/myconda/bin/python'))
    parser.add_argument('--data-seconds', type=int, default=900)
    parser.add_argument('--max-seconds', type=int, default=14280,
                        help='Work budget; reserve 120s within the external 14400s launcher deadline')
    parser.add_argument('--cpu-status', type=Path,
                        help='Optional exact Film CPU sidecar status.json under the same private storage')
    parser.add_argument('--data-fallback-after', type=parse_utc, default=parse_utc('2026-12-09T13:34:50Z'))
    args = parser.parse_args()
    args.storage = args.storage.resolve(strict=True)
    if not args.image_python.is_absolute() or not args.image_python.is_file():
        parser.error('A verified absolute image Python path is required')
    if not str(args.storage).startswith('/mnt/'):
        parser.error('Use the existing /mnt project storage')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,99}', args.submission):
        parser.error('Invalid existing runtime submission')
    if not re.fullmatch(r'r[1-9][0-9]*', args.run_id) or args.run_id == 'r1':
        parser.error('Choose a fresh run ID r2 or later; r1 is immutable')
    if not 1 <= args.data_seconds <= 900 or not 60 <= args.max_seconds <= 14280:
        parser.error('Data budget must be <=900s; work budget must be <=14280s')
    if args.cpu_status is not None:
        args.cpu_status = args.cpu_status.absolute()
        if not args.cpu_status.is_relative_to(args.storage) or args.cpu_status.resolve() != args.cpu_status:
            parser.error('CPU status must be an exact non-symlink path within this storage')
    runtime = Path('/root/ai-video-modelscope-runtime') / args.submission
    project = runtime / 'project'
    if not project.is_dir() or project.resolve() != project:
        parser.error('Saved original model project is absent or redirected; no environment creation fallback')
    original_status = args.storage / f'expanded-{args.submission}-r1/status.json'
    if not original_status.is_file():
        parser.error('Original r1 status is required before continuation')
    prior = json.loads(original_status.read_text())
    if prior.get('state') not in ('partial_or_failed', 'failed'):
        parser.error('Original r1 must have finished unsuccessfully; do not interrupt or duplicate a live/successful run')
    if any(item.get('rows', 0) for item in prior.get('prediction_progress', {}).values()):
        parser.error('This minimal r2 expects zero r1 baseline rows; preserve partial predictions with a dedicated continuation instead')
    sys.path.insert(0, str(project / 'scripts'))
    base_path = Path(__file__).resolve().with_name('run_expanded_evaluation.py')
    if not base_path.is_file():
        parser.error('Bundle must include the frozen run_expanded_evaluation.py beside this wrapper')
    spec = importlib.util.spec_from_file_location('frozen_expanded_runner', base_path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    lock = (args.storage / f'.warm-continuation-{args.submission}.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    run = None
    def terminate(_signum, _frame):
        raise KeyboardInterrupt('Warm continuation interrupted')
    signal.signal(signal.SIGTERM, terminate)
    try:
        run = install_class(base, args)()
        return run.execute()
    except BaseException as error:
        if run is not None:
            run.stop_child()
            traceback.print_exc()
            try:
                run.evaluate()
            except BaseException:
                traceback.print_exc()
            run.stage_name = 'failed'
            run.status('partial_or_failed', error={'type': type(error).__name__, 'message': str(error)})
        else:
            traceback.print_exc()
        return 1
    finally:
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
