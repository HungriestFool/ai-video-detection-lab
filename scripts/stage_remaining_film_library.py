#!/usr/bin/env python3
"""Optional authorized delivery of five fixed FilmBench files; never a fetch fallback.

Private transfer objects are supplied separately in film-tail-library.ready.json.
Only the unchanged Library helper consumes them. No signed URL or token is logged.
An outer supervisor bounds the worker process group, including helper downloads.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import stage_selected_data_fast as fast

CATALOG_SHA = 'e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af'
TAIL_IDS = {
    'filmbench:2ac85b2cc0af2b33d57e', 'filmbench:f8627c25d67893186f67',
    'filmbench:0327daf07e05d9d38066', 'filmbench:603adab02a44b31f13e4',
    'filmbench:0d8c9743d43de449d01f',
}
HELPER_HASHES = {
    'library_file_transfer.py': '3442adec7c5aca50c6517509ad8e0a044cf569bb2bb26e2015c1f9e9dc7bc2d9',
    'library_hosted_apps.py': '9a24999b0b9b782d438c99fa4a7ac5b8e921c4cb9927482edad7b86f8f0acd69',
}


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def verify_identity(path, transfer):
    attrs = {item['name']: item['value'] for item in transfer.get('xattrs', [])}
    attrs['user.library-file-id'] = transfer['library_file_id']
    for name, value in attrs.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise ValueError('Unexpected Library identity attribute type')
        if name not in os.listxattr(path) or os.getxattr(path, name) != value.encode():
            raise ValueError('Library helper did not install expected identity metadata')


def load_jobs(args):
    project = args.runtime / 'project'
    catalog, _ = fast.expanded.load_catalog(project / 'configs/expanded300.catalog.json', CATALOG_SHA)
    rows = {row['sample_id']: row for row in catalog['rows'] if row['sample_id'] in TAIL_IDS}
    if set(rows) != TAIL_IDS or any(row['dataset'] != 'filmbench' for row in rows.values()):
        raise ValueError('Fixed FilmBench tail selection mismatch')
    ready_path = args.storage / 'film-tail-library.ready.json'
    if ready_path.is_symlink() or ready_path.stat().st_size > 1024 * 1024:
        raise ValueError('Invalid private delivery receipt')
    ready = json.loads(ready_path.read_text())
    if ready.get('format') != 'film-tail-library-delivery-v1' or ready.get('catalog_sha256') != CATALOG_SHA:
        raise ValueError('Delivery receipt format/catalog mismatch')
    jobs = ready.get('jobs', [])
    if len(jobs) != 5:
        raise ValueError('Exactly the five fixed delivery objects are required')
    selected = {}
    for job in jobs:
        identity = job.get('sample_id')
        if identity not in rows or identity in selected:
            raise ValueError('Unknown or duplicate delivery sample')
        row, transfer = rows[identity], job.get('transfer')
        name = job.get('file_name')
        if not isinstance(name, str) or not name or Path(name).name != name or '\\' in name or '\x00' in name:
            raise ValueError('Invalid Library source filename')
        if (job.get('sha256') != row['sha256'] or job.get('size_bytes') != row['size_bytes']
                or not isinstance(transfer, dict) or transfer.get('file_name') != name
                or not transfer.get('library_file_id') or not transfer.get('download_url')
                or transfer.get('workspace_path')):
            raise ValueError('Delivery metadata differs from fixed official video')
        selected[identity] = (row, transfer)
    return selected


def stage_one(row, transfer, args, scratch, helper, deadline):
    started = time.monotonic()
    destination = fast.expanded.d.safe_target(args.storage / 'artifacts/data/datasets/filmbench', row['archive_member'])
    common = {'sample_id': row['sample_id'], 'sha256': row['sha256'], 'size_bytes': row['size_bytes'],
              'archive_member': row['archive_member'], 'library_file_id': transfer['library_file_id'],
              'file_id': transfer.get('file_id'), 'current_version_number': transfer.get('current_version_number')}
    if destination.exists():
        fast.expanded.verify_video(destination, row)
        return {**common, 'state': 'existing_verified', 'materialized_from_library': False,
                'elapsed_s': time.monotonic() - started}
    remaining = int(deadline - time.monotonic())
    if remaining <= 0:
        raise TimeoutError('Delivery time budget exhausted')
    local = scratch / (row['sha256'] + '.mp4')
    # No new process session: supervisor can stop the entire worker/helper group.
    outcome = subprocess.run([sys.executable, str(helper), 'materialize', str(local),
                              '--expected-sha256', row['sha256']],
        input=json.dumps(transfer), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=remaining, check=False)
    if outcome.returncode:
        raise RuntimeError('Original Library materialize helper failed; exit=' + str(outcome.returncode))
    fast.expanded.verify_video(local, row)
    verify_identity(local, transfer)
    if time.monotonic() >= deadline:
        raise TimeoutError('Delivery budget exhausted before NAS publication')
    state = fast.publish_verified(local, destination, row, row['sha256'])
    return {**common, 'state': state, 'materialized_from_library': True,
            'elapsed_s': time.monotonic() - started}


def worker(args):
    started = time.monotonic()
    receipt = args.storage / 'film-tail-library.verified.json'
    completed, errors = [], []
    def status(state):
        data = {'format': 'film-tail-library-result-v1', 'state': state,
                'updated_at_utc': datetime.now(timezone.utc).isoformat(),
                'catalog_sha256': CATALOG_SHA, 'n_expected': 5, 'n_verified': len(completed),
                'n_errors': len(errors), 'results': completed, 'errors': errors,
                'elapsed_s': time.monotonic() - started, 'network_fallback': False}
        fast.expanded.atomic_json(receipt, data)
        print(json.dumps({k: data[k] for k in ('state', 'n_expected', 'n_verified', 'n_errors', 'elapsed_s')}), flush=True)
    status('validating')
    jobs = load_jobs(args)
    helper_root = args.runtime / 'project/scripts/library_transfer_helper'
    for name, expected_sha in HELPER_HASHES.items():
        path = helper_root / name
        if not path.is_file() or path.is_symlink() or sha256(path) != expected_sha:
            raise ValueError('Original Library helper missing or modified')
    scratch_parent = args.runtime / 'film-tail-transfer'
    if scratch_parent.resolve() != scratch_parent.absolute():
        raise ValueError('Runtime scratch path contains a symlink')
    scratch_parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    deadline = started + args.max_seconds - 15
    with tempfile.TemporaryDirectory(prefix='delivery-', dir=scratch_parent) as name:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(stage_one, row, transfer, args, Path(name),
                                   helper_root / 'library_file_transfer.py', deadline): identity
                       for identity, (row, transfer) in jobs.items()}
            for future in as_completed(futures):
                identity = futures[future]
                try:
                    completed.append(future.result())
                except Exception as error:
                    # Never forward helper stderr, network exceptions or transfer objects.
                    errors.append({'sample_id': identity, 'error_type': type(error).__name__,
                                   'detail': 'Authorized delivery did not complete; original pinned preparer may continue'})
                status('transferring')
    status('complete' if len(completed) == 5 and not errors else 'partial')
    return int(bool(errors) or len(completed) != 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', required=True, type=Path)
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--max-seconds', '--timeout-seconds', dest='max_seconds', type=int, default=600)
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.storage.is_absolute() or not args.runtime.is_absolute():
        parser.error('Storage and runtime must be absolute')
    if args.storage.resolve() != args.storage or args.runtime.resolve() != args.runtime:
        parser.error('Storage/runtime paths must not contain symlinks')
    if not str(args.storage).startswith('/mnt/') or not str(args.runtime).startswith('/root/ai-video-modelscope-runtime/'):
        parser.error('Use the existing private MatPool storage/runtime')
    if not 30 <= args.max_seconds <= 600:
        parser.error('Delivery deadline must be between 30 and 600 seconds')
    ready_path = args.storage / 'film-tail-library.ready.json'
    if not ready_path.is_file():
        print(json.dumps({'state': 'not_requested', 'ready_file': ready_path.name}), flush=True)
        return 3
    if args._worker:
        return worker(args)
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--_worker'],
                             start_new_session=True)
    def terminate(_signum, _frame):
        raise KeyboardInterrupt('Delivery supervisor interrupted')
    signal.signal(signal.SIGTERM, terminate)
    try:
        return child.wait(timeout=args.max_seconds - 10)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=5)
        path = args.storage / 'film-tail-library.verified.json'
        prior = json.loads(path.read_text()) if path.is_file() else {'format': 'film-tail-library-result-v1', 'results': []}
        prior.update(state='timeout', hard_timeout_seconds=args.max_seconds,
                     updated_at_utc=datetime.now(timezone.utc).isoformat())
        fast.expanded.atomic_json(path, prior)
        print(json.dumps({'state': 'timeout', 'n_verified': len(prior['results'])}), flush=True)
        return 124
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=5)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        # Keep the private ready file and helper errors out of visible logs.
        print(json.dumps({'state': 'failed', 'error_type': type(error).__name__,
                          'detail': 'Fixed FilmBench delivery did not complete'}), file=sys.stderr, flush=True)
        raise SystemExit(1)
