#!/usr/bin/env python3
"""Verify and stage the three frozen ten-video bundles without network access."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

REMOTE_ROOT = Path('/mnt/AI_Video_Lab_20261209/artifacts/data')
PACKAGES = (
    ('genbuster-mini', 'genbuster-smoke10-verified.zip',
     '13021f8f614465449838aabcdb5248777342895f684df499a137aa9d8d04e35f',
     'manifests/prestaged-genbuster10.jsonl', '58af00f022d8272f42de3be912e9a905bf6087d2', 5),
    ('vif-cot', 'vif-cot-smoke10-verified.zip',
     '12a8b01bd12e8c4737ba168dc2e400096a9ad9ff505b38a8af1b548f1118a0da',
     'manifests/prestaged-vif-cot10.jsonl', 'c9e9b30e47e216f72c50664c43750674a79c0ded', 5),
    ('filmbench', 'filmbench-smoke10-verified.zip',
     'a20b1b389fc6ac544a02cfb06e128bdbfd2f489901305cf6a5a8807e82eca75f',
     'manifests/prestaged-filmbench10.jsonl', '1ac4811a5553935c8c4ac56a55ecb2e3c9ee99b8', 0),
)
PARTS_SHA = '5061005eb7942d041a147d94798d9157362061530c62e60a5c800efba577c6bd'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def safe_target(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe destination')
    target = root / relative
    if target.resolve() != target:
        raise ValueError('Symlink destination is not allowed')
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def assemble_filmbench(folder):
    final = folder / PACKAGES[2][1]
    if final.exists():
        return
    catalog_path = folder / 'filmbench-smoke10-verified.parts.json'
    if digest(catalog_path) != PARTS_SHA:
        raise ValueError('FilmBench parts catalog checksum mismatch')
    catalog = json.loads(catalog_path.read_text())
    # Validate every uploaded part before publishing an assembled ZIP.
    for part in catalog['parts']:
        path = safe_target(folder, part['path'])
        if path.stat().st_size != part['size_bytes'] or digest(path) != part['sha256']:
            raise ValueError('Incomplete or corrupt upload: ' + part['path'])
    temporary = final.with_name(final.name + '.assembling')
    with temporary.open('wb') as output:
        for part in catalog['parts']:
            with (folder / part['path']).open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    output.write(block)
    if temporary.stat().st_size != catalog['size_bytes'] or digest(temporary) != PACKAGES[2][2]:
        raise ValueError('Assembled FilmBench ZIP checksum mismatch')
    temporary.replace(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-dir', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=REMOTE_ROOT)
    args = parser.parse_args()
    folder, root = args.bundle_dir.absolute(), args.data_root.absolute()
    if folder.resolve() != folder or root.resolve() != root:
        raise ValueError('Root paths must not contain symlinks')
    root.mkdir(parents=True, exist_ok=True)
    assemble_filmbench(folder)
    all_rows = []
    for dataset, filename, expected_sha, member, revision, real_count in PACKAGES:
        package = folder / filename
        if digest(package) != expected_sha:
            raise ValueError('Bundle checksum mismatch: ' + filename)
        with zipfile.ZipFile(package) as archive:
            rows = [json.loads(line) for line in archive.read(member).decode().splitlines() if line]
            if len(rows) != 10 or len({row['sample_id'] for row in rows}) != 10:
                raise ValueError('Expected ten unique samples per dataset')
            if sorted(row['label'] for row in rows) != [0] * real_count + [1] * (10-real_count):
                raise ValueError('Unexpected labels')
            expected_members = {member}
            for row in rows:
                if row['dataset'] != dataset or row['source_revision'] != revision:
                    raise ValueError('Unexpected sample provenance')
                relative = Path(row['path']).relative_to(REMOTE_ROOT)
                if not relative.as_posix().startswith('datasets/' + dataset + '/'):
                    raise ValueError('Unexpected dataset path')
                expected_members.add(relative.as_posix())
            if set(archive.namelist()) != expected_members or len(archive.namelist()) != len(expected_members):
                raise ValueError('Unexpected archive members')
            for row in rows:
                relative = Path(row['path']).relative_to(REMOTE_ROOT)
                raw = archive.read(relative.as_posix())  # Includes ZIP CRC verification.
                if len(raw) != row['size_bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
                    raise ValueError('Video checksum mismatch: ' + row['sample_id'])
                target = safe_target(root, relative)
                if target.exists():
                    if target.stat().st_size != len(raw) or digest(target) != row['sha256']:
                        raise ValueError('Existing different video preserved: ' + str(target))
                else:
                    temporary = target.with_name(target.name + '.staging')
                    temporary.write_bytes(raw)
                    temporary.replace(target)
                row['path'] = str(target)
            output = safe_target(root, member)
            output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
            all_rows.extend(rows)
            print(json.dumps({'dataset': dataset, 'verified_videos': 10, 'real': real_count,
                              'ai': 10-real_count, 'bundle_sha256': expected_sha}), flush=True)
    if len({row['sample_id'] for row in all_rows}) != 30:
        raise ValueError('Combined sample identifiers are not unique')
    output = safe_target(root, 'manifests/prestaged-all30.jsonl')
    output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in all_rows))
    print(json.dumps({'verified_videos': 30, 'manifest': str(output),
                      'manifest_sha256': digest(output), 'real': 10, 'ai': 20}), flush=True)


if __name__ == '__main__':
    main()
