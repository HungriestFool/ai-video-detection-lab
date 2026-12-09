#!/usr/bin/env python3
"""Losslessly convert the pinned official Native-Scale 720p checkpoint.

Example (a CPU-only PyTorch environment is sufficient)::

    python scripts/convert_native_safetensors.py \
        --source Qwen2.5ViT-720p.pth --output-dir native-scale-720p-shards

Validated with torch==2.6.0+cpu, safetensors==0.8.0 and numpy==2.3.5.
The output is a standard safetensors weight_map index plus whole-tensor shards,
with no quantization, key renaming or model changes. The index/proof bind the
locally recorded SHA256 of an official download; this is not an author signature.
Each saved tensor is checked for identical keys, shape, dtype and uint8 bytes.

Container byte hashes are recorded for the actual run. Tensor equivalence is the
reproducibility guarantee; serialization metadata ordering may change hashes
between dependency versions or runs. Always use that run's exact index hash in
Native's checkpoint.index_sha256, and retain the generated conversion-proof.json.
Existing output directories are never overwritten.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
import safetensors
from safetensors import safe_open
from safetensors.torch import save_file

SOURCE_SHA = '1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d'
SOURCE_SIZE = 1337515374

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def tensor_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', required=True, type=Path,
                        help='Official Qwen2.5ViT-720p.pth, checked against the pinned SHA256 and size')
    parser.add_argument('--output-dir', required=True, type=Path,
                        help='New directory for shards, index and conversion proof')
    parser.add_argument('--max-shard-mib', default=400, type=int,
                        help='Maximum serialized file size in MiB (2..400; default 400)')
    args = parser.parse_args()
    if not 2 <= args.max_shard_mib <= 400:
        parser.error('--max-shard-mib must be between 2 and 400')
    source, dest = args.source, args.output_dir
    max_bytes = args.max_shard_mib * 1024 * 1024
    tensor_budget = max_bytes - 1024 * 1024  # Reserve space for the serialization header.
    if not source.is_file() or source.is_symlink():
        raise ValueError('Source must be a regular file, not a symbolic link')
    if source.stat().st_size != SOURCE_SIZE or sha(source) != SOURCE_SHA:
        raise ValueError('Official source checkpoint size/SHA256 mismatch')
    print(json.dumps({'event': 'source_verified', 'size_bytes': SOURCE_SIZE}), flush=True)
    if dest.exists() or dest.is_symlink():
        raise SystemExit('Refusing to overwrite existing conversion directory')
    dest.mkdir(parents=True, mode=0o700)
    payload = torch.load(source, map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(payload, dict):
        raise TypeError('Checkpoint payload is not a state mapping')
    state = payload.get('model_state_dict', payload)
    if not isinstance(state, dict) or not state:
        raise TypeError('Empty or invalid model state')
    groups, current, nbytes = [], [], 0
    total = 0
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError('Model state contains a non-tensor entry')
        if value.layout != torch.strided or value.is_quantized:
            raise TypeError('Unsupported tensor layout/quantization')
        size = value.numel() * value.element_size()
        if size > tensor_budget:
            raise ValueError('One tensor exceeds the file-size target; no tensor splitting allowed')
        if current and nbytes + size > tensor_budget:
            groups.append(current)
            current, nbytes = [], 0
        current.append(key)
        nbytes += size
        total += size
    if current:
        groups.append(current)
    proof = {'format': 'native-scale-lossless-safetensors-conversion-v1',
             'source_checkpoint_name': source.name,
             'source_checkpoint_sha256': SOURCE_SHA,
             'source_checkpoint_size_bytes': SOURCE_SIZE,
             'source_fingerprint_kind': 'local_record_of_official_download_not_author_signature',
             'torch_version': torch.__version__, 'safetensors_version': safetensors.__version__,
             'quantization': False, 'key_renaming': False,
             'comparison': 'exact dtype, shape, keys and torch.uint8 bitwise equality',
             'tensors': {}, 'shard_files': {}}
    weight_map = {}
    for i, keys in enumerate(groups, 1):
        name = f'model-{i:05d}-of-{len(groups):05d}.safetensors'
        path = dest / name
        selected = {k: state[k].detach().cpu().contiguous().clone() for k in keys}
        save_file(selected, str(path), metadata={'format': 'pt', 'source_checkpoint_sha256': SOURCE_SHA})
        del selected
        gc.collect()
        if path.stat().st_size > max_bytes:
            raise ValueError('Serialized shard exceeded maximum file size')
        with safe_open(path, framework='pt', device='cpu') as handle:
            if set(handle.keys()) != set(keys):
                raise ValueError('Serialized shard keys mismatch')
            for key in keys:
                original = state[key]
                restored = handle.get_tensor(key)
                if original.dtype != restored.dtype or tuple(original.shape) != tuple(restored.shape):
                    raise ValueError(f'Tensor metadata mismatch: {key}')
                left, right = tensor_bytes(original), tensor_bytes(restored)
                if not torch.equal(left, right):
                    raise ValueError(f'Tensor bit pattern mismatch: {key}')
                proof['tensors'][key] = {'dtype': str(original.dtype), 'shape': list(original.shape),
                    'size_bytes': left.numel(), 'sha256': hashlib.sha256(memoryview(right.numpy())).hexdigest(),
                    'bitwise_equal': True}
                weight_map[key] = name
        receipt = {'size_bytes': path.stat().st_size, 'sha256': sha(path)}
        proof['shard_files'][name] = receipt
        print(json.dumps({'event': 'shard_verified', 'file': name, **receipt}), flush=True)
    if set(weight_map) != set(state):
        raise ValueError('Full model key coverage mismatch')
    index = {'metadata': {'total_size': total, 'source_checkpoint_sha256': SOURCE_SHA,
              'source_checkpoint_size_bytes': SOURCE_SIZE, 'shard_files': proof['shard_files']},
             'weight_map': weight_map}
    index_path = dest / 'model.safetensors.index.json'
    index_path.write_text(json.dumps(index, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    proof.update({'index_file': index_path.name, 'index_sha256': sha(index_path),
                  'tensor_count': len(state), 'total_tensor_size_bytes': total,
                  'all_tensors_bitwise_equal': True, 'all_original_keys_preserved': True})
    (dest / 'conversion-proof.json').write_text(json.dumps(proof, sort_keys=True, indent=2) + '\n')
    print(json.dumps({'event': 'conversion_complete', 'directory': str(dest),
        'index_sha256': proof['index_sha256'], 'tensor_count': len(state), 'shard_count': len(groups),
        'all_tensors_bitwise_equal': True}), flush=True)

if __name__ == '__main__':
    main()
