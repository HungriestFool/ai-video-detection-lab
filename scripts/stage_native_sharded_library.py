#!/usr/bin/env python3
"""Receive owner-prepared Library transfer objects using the unchanged helper.

The private ready JSON is delivered separately; never commit it or log it.
All artifact hashes below bind a lossless conversion of the verified official
Native-Scale checkpoint. Network downloading is exclusively the Library helper.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ORIGINAL_SHA = '1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d'
INDEX_SHA = '38d6f3551eeef47b3ef16756b62d6051f7d107f7d79e7386fc3e59c8a03c6d08'
EXPECTED = {
    'model.safetensors.index.json': (31688, INDEX_SHA),
    'model-00001-of-00004.safetensors': (410190896, 'efd20d94b6c6747601face0295a1443fcec27757164049a9530b9dc6b302405a'),
    'model-00002-of-00004.safetensors': (411581680, '793cf3a9d28da1d45f52630aba70ab95fe3675ff657e841f47bd6fb4a1509b40'),
    'model-00003-of-00004.safetensors': (415938336, '09d4f72c39be9432531729b249ddcdae0f1e02737ecdc3645a96088952877823'),
    'model-00004-of-00004.safetensors': (99704586, '2489a003aac4e65ade38df5c28db5a023cd30bd36fce78b7d3752fb45e4cdc48'),
    'conversion-proof.json': (106819, '9c21617ed2894e22223ce35e49c5087ffb8c3c1a23eef3cececef9028c1c3aed'),
}
HELPER_HASHES = {
    'library_file_transfer.py': '3442adec7c5aca50c6517509ad8e0a044cf569bb2bb26e2015c1f9e9dc7bc2d9',
    'library_hosted_apps.py': '9a24999b0b9b782d438c99fa4a7ac5b8e921c4cb9927482edad7b86f8f0acd69',
}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verified(path, spec):
    return (path.is_file() and not path.is_symlink()
            and path.stat().st_size == spec[0] and digest(path) == spec[1])

def copy_verified(source, target, spec):
    if target.exists():
        if verified(target, spec):
            return
        raise ValueError('Existing destination has unexpected bytes: ' + target.name)
    temporary = target.with_name(target.name + '.staging')
    if temporary.exists() or temporary.is_symlink():
        raise ValueError('Existing unfinished copy requires inspection: ' + temporary.name)
    with source.open('rb') as read, temporary.open('xb') as write:
        shutil.copyfileobj(read, write, 8 * 1024 * 1024)
        write.flush()
        os.fsync(write.fileno())
    if not verified(temporary, spec):
        raise ValueError('Copy checksum mismatch: ' + target.name)
    temporary.replace(target)

def safe_directory(path):
    # Do not let uploaded paths redirect a model install through symlinks.
    for parent in [path, *path.parents]:
        if parent.is_symlink():
            raise ValueError('Symlink directory is not allowed')
    path.mkdir(parents=True, exist_ok=True)

def verify_identity(path, transfer, install=False):
    attributes = {item['name']: item['value'] for item in transfer.get('xattrs', [])}
    attributes['user.library-file-id'] = transfer['library_file_id']
    for key, value in attributes.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError('Unexpected Library attribute type')
        expected = value.encode('utf-8')
        present = key in os.listxattr(path)
        if present and os.getxattr(path, key) != expected:
            raise ValueError('Conflicting Library identity on verified file')
        if install and not present:
            os.setxattr(path, key, expected)
        if key not in os.listxattr(path) or os.getxattr(path, key) != expected:
            raise ValueError('Library identity attribute not installed')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', required=True, type=Path)
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--timeout-seconds', type=int, default=1400)
    args = parser.parse_args()
    if not args.storage.is_absolute() or not args.runtime.is_absolute():
        raise ValueError('Storage and runtime must be absolute paths')
    if not 30 <= args.timeout_seconds <= 3600:
        raise ValueError('Timeout must be between 30 and 3600 seconds')
    ready_path = args.storage / 'native-sharded-library.ready.json'
    if not ready_path.is_file():
        print(json.dumps({'status': 'pending', 'ready_file': ready_path.name}), flush=True)
        return 3
    if ready_path.is_symlink() or ready_path.stat().st_size > 1024 * 1024:
        raise ValueError('Invalid private ready file')
    ready = json.loads(ready_path.read_text())
    if ready.get('format') != 'native-sharded-library-delivery-v1':
        raise ValueError('Unexpected ready format')
    if ready.get('index_sha256') != INDEX_SHA or ready.get('original_checkpoint_sha256') != ORIGINAL_SHA:
        raise ValueError('Ready file does not identify the approved model artifact')
    jobs = ready.get('jobs', [])
    if len(jobs) != len(EXPECTED):
        raise ValueError('Transfer set incomplete')
    by_name = {}
    for job in jobs:
        name = job.get('file_name')
        if name not in EXPECTED or name in by_name:
            raise ValueError('Unknown or duplicate transfer artifact')
        size, sha = EXPECTED[name]
        transfer = job.get('transfer')
        if (job.get('sha256') != sha or job.get('size_bytes') != size
                or not isinstance(transfer, dict) or transfer.get('file_name') != name
                or not transfer.get('library_file_id')):
            raise ValueError('Transfer metadata does not match approved artifact')
        if not transfer.get('download_url') or transfer.get('workspace_path'):
            raise ValueError('Transfer is not an authorized signed remote materialization object')
        by_name[name] = job
    helper_root = Path(__file__).resolve().parent / 'library_transfer_helper'
    for name, sha in HELPER_HASHES.items():
        path = helper_root / name
        if not path.is_file() or path.is_symlink() or digest(path) != sha:
            raise ValueError('Original Library helper not present or modified')
    local = args.runtime / 'models' / 'native_scale_sharded'
    persistent = args.storage / 'artifacts' / 'models' / 'native_scale_sharded'
    safe_directory(local)
    safe_directory(persistent)
    deadline = time.monotonic() + args.timeout_seconds
    for name, spec in EXPECTED.items():
        destination = local / name
        helper_materialized = False
        if destination.exists() and not verified(destination, spec):
            raise ValueError('Existing local artifact has unexpected bytes: ' + name)
        if not destination.exists():
            if verified(persistent / name, spec):
                copy_verified(persistent / name, destination, spec)
                # Full Library identity is retained in the verified receipt below;
                # the persistent FUSE filesystem need not support Linux xattrs.
            else:
                remaining = int(deadline - time.monotonic())
                if remaining < 1:
                    raise TimeoutError('Transfer deadline reached')
                print(json.dumps({'event': 'materializing', 'file_name': name,
                                  'size_bytes': spec[0]}), flush=True)
                completed = subprocess.run(
                    [sys.executable, str(helper_root / 'library_file_transfer.py'),
                     'materialize', str(destination), '--expected-sha256', spec[1]],
                    input=json.dumps(by_name[name]['transfer']), text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    timeout=min(900, remaining), check=False)
                # Helper diagnostics may contain short-lived URLs. Never forward them.
                if completed.returncode != 0:
                    raise RuntimeError('Library helper failed for ' + name +
                                       '; exit=' + str(completed.returncode))
                helper_materialized = True
        if not verified(destination, spec):
            raise ValueError('Materialized file checksum mismatch: ' + name)
        # materialize itself installs and verifies identity for signed transfers.
        # A byte-verified copy restored from FUSE needs its returned OS metadata
        # restored locally; never manufacture workspace_path in the transfer.
        verify_identity(destination, by_name[name]['transfer'], install=not helper_materialized)
        copy_verified(destination, persistent / name, spec)
        print(json.dumps({'event': 'file_verified_and_persisted', 'file_name': name,
                          'size_bytes': spec[0], 'sha256': spec[1]}), flush=True)
    index = json.loads((local / 'model.safetensors.index.json').read_text())
    proof = json.loads((local / 'conversion-proof.json').read_text())
    if (index['metadata']['source_checkpoint_sha256'] != ORIGINAL_SHA
            or index['metadata']['source_checkpoint_size_bytes'] != 1337515374
            or not proof.get('all_tensors_bitwise_equal')
            or proof.get('index_sha256') != INDEX_SHA):
        raise ValueError('Conversion proof mismatch')
    shard_names = {name for name in EXPECTED if name.endswith('.safetensors')}
    if set(index['weight_map'].values()) != shard_names or set(index['metadata']['shard_files']) != shard_names:
        raise ValueError('Index shard coverage mismatch')
    for name in shard_names:
        item = index['metadata']['shard_files'][name]
        if (item['size_bytes'], item['sha256']) != EXPECTED[name]:
            raise ValueError('Index shard identity mismatch')
    receipt = {'status': 'complete', 'format': 'safetensors_sharded',
        'index_path': str(local / 'model.safetensors.index.json'), 'index_sha256': INDEX_SHA,
        'persistent_index_path': str(persistent / 'model.safetensors.index.json'),
        'original_checkpoint_sha256': ORIGINAL_SHA, 'original_checkpoint_size_bytes': 1337515374,
        'fingerprint_kind': 'local_record_of_official_download_not_author_signature',
        'tensor_count': 392, 'conversion_bitwise_verified': True,
        'gpu_inference_verified': False,
        'files': [{ 'file_name': name, 'size_bytes': spec[0], 'sha256': spec[1],
                   'library_file_id': by_name[name]['transfer']['library_file_id'],
                   'file_id': by_name[name]['transfer'].get('file_id'),
                   'current_version_number': by_name[name]['transfer'].get('current_version_number')}
                  for name, spec in EXPECTED.items()]}
    for destination in (local / 'native-sharded.verified.json',
                        persistent / 'native-sharded.verified.json',
                        args.storage / 'native-sharded.verified.json'):
        temporary = destination.with_suffix(destination.suffix + '.tmp')
        temporary.write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
        temporary.replace(destination)
    print(json.dumps(receipt), flush=True)
    return 0

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        # Error messages here are generated locally, not copied from helper/network output.
        print(json.dumps({'status': 'failed', 'error_type': type(error).__name__,
                          'error': str(error) if isinstance(error, (ValueError, RuntimeError)) else 'Transfer did not complete'}),
              file=sys.stderr, flush=True)
        raise SystemExit(1)
