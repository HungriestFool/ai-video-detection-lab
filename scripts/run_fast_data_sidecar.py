#!/usr/bin/env python3
"""Compare public data routes and atomically pre-stage the fixed ZIP selections.

Runs as an ordinary, separate MatPool CPU batch with the same private NAS.
The original GPU process, configuration and result files are not modified.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import stage_selected_data_fast as fast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', type=Path, required=True)
    parser.add_argument('--run-id', default='20261209-fastdata-01')
    args = parser.parse_args()
    if args.run_id != '20261209-fastdata-01':
        parser.error('This reviewed batch uses its fixed run identity')
    storage = args.storage.resolve(strict=True)
    if storage != Path('/mnt/AI_Video_Lab_20261209'):
        parser.error('Use the existing task storage')
    folder = storage / args.run_id
    try:
        folder.mkdir()
    except FileExistsError:
        print('Batch reservation already exists; not executing twice', flush=True)
        return 0
    project = Path(__file__).resolve().parents[1]
    catalog_path = project / 'configs/expanded300.catalog.json'
    catalog_sha = 'e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af'
    catalog, _ = fast.expanded.load_catalog(catalog_path, catalog_sha)
    datasets = ('genbuster-mini', 'vif-cot')
    endpoints = ('https://hf-mirror.com', 'https://huggingface.co')
    children, logs, probes, selected = {}, {}, [], {}
    started = time.monotonic()
    def status(stage, **extra):
        value = {'run_id': args.run_id, 'stage': stage,
                 'updated_at_utc': datetime.now(timezone.utc).isoformat(),
                 'elapsed_s': round(time.monotonic() - started, 2),
                 'catalog_sha256': catalog_sha, **extra}
        fast.expanded.atomic_json(folder / 'status.json', value)
        print(json.dumps(value), flush=True)
    def stop(_signum=None, _frame=None):
        for process in children.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in children.values():
            if process.poll() is None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        if _signum is not None:
            status('interrupted')
            raise SystemExit(128 + _signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    status('benchmarking_public_routes')
    def probe(dataset, endpoint):
        row = next(r for r in reversed(catalog['rows']) if r['dataset'] == dataset)
        before = time.monotonic()
        value = {'dataset': dataset, 'endpoint': endpoint, 'sample_id': row['sample_id']}
        try:
            data, sha, network, attempts = fast.fetch_member(row, endpoint, 12, before + 38)
            value.update(success=True, verified_video_bytes=len(data), network_bytes=network,
                         sha256=sha, attempts=attempts)
        except Exception as error:
            value.update(success=False, error_type=type(error).__name__)
        value['elapsed_s'] = time.monotonic() - before
        return value
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(probe, name, endpoint) for name in datasets for endpoint in endpoints]
            for future in as_completed(futures):
                probes.append(future.result())
                fast.expanded.atomic_json(folder / 'route-benchmarks.json', probes)
        for dataset in datasets:
            viable = [p for p in probes if p['dataset'] == dataset and p['success']]
            if not viable:
                continue
            selected[dataset] = min(viable, key=lambda p: p['elapsed_s'])['endpoint']
            command = [sys.executable, str(project / 'scripts/stage_selected_data_fast.py'),
                       '--root', str(storage / 'artifacts/data'), '--catalog', str(catalog_path),
                       '--catalog-sha256', catalog_sha, '--datasets', dataset,
                       '--hf-endpoint', selected[dataset], '--workers', '4', '--timeout', '25',
                       '--max-seconds', '900', '--scratch-root', '/root/ai-video-fast-data-scratch',
                       '--receipt', str(folder / (dataset + '.receipt.json'))]
            logs[dataset] = (folder / (dataset + '.log')).open('w')
            children[dataset] = subprocess.Popen(command, cwd=project,
                stdout=logs[dataset], stderr=subprocess.STDOUT, start_new_session=True,
                env=dict(os.environ, PYTHONUNBUFFERED='1'))
        deadline = started + 1100
        while any(p.poll() is None for p in children.values()):
            progress = {}
            for dataset in datasets:
                path = folder / (dataset + '.receipt.json')
                if path.is_file():
                    receipt = json.loads(path.read_text())
                    progress[dataset] = {key: receipt.get(key) for key in
                        ('state', 'n_verified', 'n_errors', 'successful_response_bytes', 'state_counts')}
            status('staging_selected_videos', selected_endpoints=selected, progress=progress)
            if time.monotonic() >= deadline:
                stop()
                break
            time.sleep(15)
        codes = {name: process.wait() for name, process in children.items()}
        success = len(codes) == 2 and all(code == 0 for code in codes.values())
        status('complete' if success else 'partial_or_failed', selected_endpoints=selected,
               exit_codes=codes, expected_videos=200,
               note='Sidecar file staging only; original GPU preparer owns the 300-video manifest and inference')
        return 0 if success else 1
    except BaseException as error:
        stop()
        if not isinstance(error, SystemExit):
            status('failed', error_type=type(error).__name__)
        raise
    finally:
        for handle in logs.values():
            handle.close()


if __name__ == '__main__':
    raise SystemExit(main())
