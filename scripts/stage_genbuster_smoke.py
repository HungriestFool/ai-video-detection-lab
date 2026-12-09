#!/usr/bin/env python3
"""Stage the ten already verified GenBuster clips without network requests."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

BUNDLE_SHA256 = "13021f8f614465449838aabcdb5248777342895f684df499a137aa9d8d04e35f"
MANIFEST = "manifests/prestaged-genbuster10.jsonl"
REMOTE_ROOT = Path("/mnt/AI_Video_Lab_20261209/artifacts/data")
REVISION = "58af00f022d8272f42de3be912e9a905bf6087d2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=REMOTE_ROOT)
    args = parser.parse_args()
    payload = args.bundle.read_bytes()
    if hashlib.sha256(payload).hexdigest() != BUNDLE_SHA256:
        raise ValueError("Pre-staged data ZIP checksum mismatch")
    root = args.data_root.absolute()
    root.mkdir(parents=True, exist_ok=True)
    if root.resolve() != root:
        raise ValueError("Data root must not contain symlinks")
    with zipfile.ZipFile(args.bundle) as archive:
        rows = [json.loads(line) for line in archive.read(MANIFEST).decode("utf-8").splitlines() if line]
        if len(rows) != 10 or len({row["sample_id"] for row in rows}) != 10:
            raise ValueError("Expected ten unique samples")
        if sorted(row["label"] for row in rows) != [0] * 5 + [1] * 5:
            raise ValueError("Expected five real and five AI videos")
        expected = {MANIFEST}
        for row in rows:
            if row["dataset"] != "genbuster-mini" or row["source_revision"] != REVISION:
                raise ValueError("Unexpected dataset provenance")
            relative = Path(row["path"]).relative_to(REMOTE_ROOT)
            if ".." in relative.parts or not relative.as_posix().startswith("datasets/genbuster-mini/"):
                raise ValueError("Unexpected archive destination")
            expected.add(relative.as_posix())
            raw = archive.read(relative.as_posix())
            if len(raw) != row["size_bytes"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("Video checksum mismatch: " + row["sample_id"])
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.resolve() != target:
                raise ValueError("Video destination must not contain symlinks")
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError("Existing video differs; preserved: " + str(target))
            else:
                temporary = target.with_name(target.name + ".staging")
                temporary.write_bytes(raw)
                temporary.replace(target)
            row["path"] = str(target)
        if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
            raise ValueError("Unexpected ZIP members")
    output = root / MANIFEST
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"verified_videos": len(rows), "real": 5, "ai": 5,
                      "manifest": str(output), "bundle_sha256": BUNDLE_SHA256}), flush=True)


if __name__ == "__main__":
    main()
