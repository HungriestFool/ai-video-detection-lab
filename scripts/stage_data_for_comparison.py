#!/usr/bin/env python3
"""Stage the pinned ViF bundle, or lock and verify the pinned 30-video manifest."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import stat
import zipfile

from stage_smoke30 import PACKAGES, REMOTE_ROOT, digest, safe_target

MANIFEST_SHA256 = "eeebbb584f202d419948616339aaa7c190701bcce00415242c3a94eafab06320"


def stage_vif(folder, root):
    dataset, filename, checksum, member, revision, real_count = PACKAGES[1]
    package = folder / filename
    if digest(package) != checksum:
        raise ValueError("ViF bundle SHA-256 mismatch")
    with zipfile.ZipFile(package) as archive:
        rows = [json.loads(line) for line in archive.read(member).decode().splitlines() if line]
        if len(rows) != 10 or len({row["sample_id"] for row in rows}) != 10:
            raise ValueError("ViF must contain ten unique samples")
        if sorted(row["label"] for row in rows) != [0] * real_count + [1] * (10 - real_count):
            raise ValueError("ViF labels must be five real and five AI")
        expected = {member}
        for row in rows:
            if row["dataset"] != dataset or row["source_revision"] != revision:
                raise ValueError("Unexpected ViF provenance")
            relative = Path(row["path"]).relative_to(REMOTE_ROOT)
            if not relative.as_posix().startswith("datasets/vif-cot/"):
                raise ValueError("Unexpected ViF path")
            expected.add(relative.as_posix())
        if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
            raise ValueError("Unexpected or duplicate ZIP members")
        for info in archive.infolist():
            mode = info.external_attr >> 16
            if info.is_dir() or (stat.S_IFMT(mode) not in (0, stat.S_IFREG)):
                raise ValueError("ZIP links or special files are forbidden")
        for row in rows:
            relative = Path(row["path"]).relative_to(REMOTE_ROOT)
            raw = archive.read(relative.as_posix())
            if len(raw) != row["size_bytes"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("ViF video size/SHA-256 mismatch")
            target = safe_target(root, relative)
            if target.exists():
                if target.stat().st_size != len(raw) or digest(target) != row["sha256"]:
                    raise ValueError("Existing different video preserved")
            else:
                with target.open("xb") as stream:
                    stream.write(raw)
            row["path"] = str(target)
    print(json.dumps({"stage": "vif_bundle", "verified_videos": 10, "bundle_sha256": checksum}), flush=True)


def lock_manifest(source, root, output):
    if digest(source) != MANIFEST_SHA256:
        raise ValueError("Uploaded all30 manifest SHA-256 mismatch")
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if len(rows) != 30 or len({row["sample_id"] for row in rows}) != 30:
        raise ValueError("Expected 30 unique samples")
    expected_counts = Counter({("genbuster-mini", 0): 5, ("genbuster-mini", 1): 5,
                               ("vif-cot", 0): 5, ("vif-cot", 1): 5, ("filmbench", 1): 10})
    if Counter((row["dataset"], row["label"]) for row in rows) != expected_counts:
        raise ValueError("Unexpected dataset/label distribution")
    for row in rows:
        relative = Path(row["path"]).relative_to(REMOTE_ROOT)
        target = safe_target(root, relative)
        if not target.is_file() or target.stat().st_size != row["size_bytes"] or digest(target) != row["sha256"]:
            raise ValueError("Video missing or size/SHA-256 mismatch: " + row["sample_id"])
        row["path"], row["available"] = str(target), True
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    receipt = {"verified_videos": 30, "real": 10, "ai": 20,
               "source_manifest_sha256": MANIFEST_SHA256, "locked_manifest_sha256": digest(output)}
    output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage-vif", "lock"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.data_root.absolute()
    if root.resolve() != root:
        raise ValueError("Data root must not contain symlinks")
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "stage-vif":
        if args.bundle_dir is None:
            parser.error("stage-vif requires --bundle-dir")
        stage_vif(args.bundle_dir, root)
    else:
        if args.manifest is None or args.output is None:
            parser.error("lock requires --manifest and --output")
        lock_manifest(args.manifest, root, args.output)


if __name__ == "__main__":
    main()
