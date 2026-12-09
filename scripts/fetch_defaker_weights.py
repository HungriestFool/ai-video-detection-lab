#!/usr/bin/env python3
"""Fetch only the pinned public DefakerOne2 preview checkpoint, with verification."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import time
import urllib.error
import urllib.request


REPO_ID = "qcf568/DefakerOne2"
REVISION = "00111bb17f534a42fa66ccd07bb82390a0019174"
SUBFOLDER = "preview"
MANIFEST_NAME = "download_manifest.json"
METADATA_URL = f"https://huggingface.co/api/models/{REPO_ID}/revision/{REVISION}?blobs=true"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checked_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or not path.parts:
        raise ValueError(f"unsafe repository path: {value!r}")
    return str(path)


def fetch_catalog() -> dict:
    request = urllib.request.Request(METADATA_URL, headers={"User-Agent": "ai-video-detection-lab/1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = json.load(response)
            break
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    if data.get("sha") != REVISION or data.get("private") or data.get("gated"):
        raise ValueError("expected pinned public, ungated checkpoint metadata")
    selected = []
    root_documents = {"README.md", "LICENSE", "LICENSE.md", "LICENSE.txt"}
    for sibling in data.get("siblings", []):
        relative = checked_relative_path(sibling["rfilename"])
        if not (relative.startswith(SUBFOLDER + "/") or relative in root_documents):
            continue
        size = sibling.get("size")
        if type(size) is not int or size < 0:
            raise ValueError(f"missing or invalid remote file size: {relative}")
        lfs = sibling.get("lfs") or {}
        selected.append({"path": relative, "size_bytes": size,
                         "expected_sha256": lfs.get("sha256"),
                         "expected_git_blob_sha1": sibling.get("blobId") if not lfs else None})
    filenames = {item["path"] for item in selected}
    required = {f"{SUBFOLDER}/{name}" for name in
                ("config.json", "model.safetensors", "processor_config.json", "tokenizer.json", "tokenizer_config.json")}
    if not required <= filenames:
        raise ValueError(f"checkpoint is incomplete: missing {sorted(required - filenames)}")
    if not all(item["expected_sha256"] or item["expected_git_blob_sha1"] for item in selected):
        raise ValueError("server did not supply a cryptographic checksum for every selected file")
    return {"schema_version": 1, "repo_id": REPO_ID, "revision": REVISION,
            "subfolder": SUBFOLDER, "metadata_url": METADATA_URL, "metadata_fetched_at_utc": now_utc(),
            "total_size_bytes": sum(item["size_bytes"] for item in selected),
            "files": sorted(selected, key=lambda item: item["path"])}


def regular_destination_file(destination: Path, relative: str) -> Path:
    relative = checked_relative_path(relative)
    path = destination / relative
    for candidate in (path, *path.parents):
        if candidate == destination.parent:
            break
        if candidate.is_symlink():
            raise ValueError(f"symlink not allowed in model local_dir: {candidate}")
    return path


def file_hashes(path: Path, size: int) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1()
    git_blob.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha256.update(block)
            git_blob.update(block)
    return sha256.hexdigest(), git_blob.hexdigest()


def verify_files(destination: Path, catalog: dict) -> list[dict]:
    results = []
    for entry in catalog["files"]:
        path = regular_destination_file(destination, entry["path"])
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint file missing: {entry['path']}")
        actual_size = path.stat().st_size
        if actual_size != entry["size_bytes"]:
            raise ValueError(f"size mismatch: {entry['path']}, expected {entry['size_bytes']}, got {actual_size}")
        actual_sha256, actual_git_blob = file_hashes(path, actual_size)
        if entry.get("expected_sha256") and actual_sha256 != entry["expected_sha256"]:
            raise ValueError(f"SHA-256 mismatch: {entry['path']}; rerun with --force-redownload")
        if entry.get("expected_git_blob_sha1") and actual_git_blob != entry["expected_git_blob_sha1"]:
            raise ValueError(f"Git blob SHA-1 mismatch: {entry['path']}; rerun with --force-redownload")
        results.append({**entry, "actual_sha256": actual_sha256,
                        "actual_git_blob_sha1": actual_git_blob, "verified": True})
        print(json.dumps({"verified_file": entry["path"], "size_bytes": actual_size,
                          "sha256": actual_sha256}), file=sys.stderr, flush=True)
    return results


def nearest_existing(path: Path) -> Path:
    while not path.exists():
        if path.parent == path:
            raise FileNotFoundError(str(path))
        path = path.parent
    return path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--dest", type=Path, default=Path("/mnt/models/defakerone2"))
    result.add_argument("--workers", type=int, default=2)
    result.add_argument("--reserve-gib", type=float, default=1.0, help="additional free-space margin")
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="read remote metadata; do not create files or download weights")
    mode.add_argument("--verify-only", action="store_true", help="offline verification using saved download_manifest.json")
    result.add_argument("--force-redownload", action="store_true", help="replace selected files from the same pinned revision")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.workers < 1 or args.reserve_gib < 0:
        raise ValueError("workers must be positive and reserve-gib nonnegative")
    destination = args.dest.expanduser().absolute()
    manifest_path = destination / MANIFEST_NAME
    if args.verify_only:
        catalog = json.loads(manifest_path.read_text(encoding="utf-8"))
        if catalog.get("repo_id") != REPO_ID or catalog.get("revision") != REVISION or catalog.get("subfolder") != SUBFOLDER:
            raise ValueError("saved manifest does not describe the expected pinned preview checkpoint")
        catalog["files"] = verify_files(destination, catalog)
        catalog.update(state="verified", verified_at_utc=now_utc())
        atomic_json(manifest_path, catalog)
        print(json.dumps({"verified": True, "files": len(catalog["files"]), "manifest": str(manifest_path)}))
        return 0
    catalog = fetch_catalog()
    remaining = 0
    for entry in catalog["files"]:
        path = regular_destination_file(destination, entry["path"])
        existing_complete = path.is_file() and path.stat().st_size == entry["size_bytes"]
        if args.force_redownload or not existing_complete:
            remaining += entry["size_bytes"]
    disk = shutil.disk_usage(nearest_existing(destination))
    plan = {"repo_id": REPO_ID, "revision": REVISION, "subfolder": SUBFOLDER,
            "destination": str(destination), "file_count": len(catalog["files"]),
            "total_size_bytes": catalog["total_size_bytes"], "additional_bytes_upper_bound": remaining,
            "free_bytes": disk.free, "files": catalog["files"]}
    if args.dry_run:
        print(json.dumps({"dry_run": True, **plan}, ensure_ascii=False, indent=2))
        return 0
    required = remaining + int(args.reserve_gib * 1024 ** 3)
    if disk.free < required:
        raise OSError(f"insufficient free space: need approximately {required} bytes, have {disk.free}")
    from huggingface_hub import snapshot_download

    catalog.update(state="downloading", started_at_utc=now_utc(),
                   downloader="huggingface_hub.snapshot_download",
                   downloader_version=importlib.metadata.version("huggingface_hub"))
    atomic_json(manifest_path, catalog)
    try:
        # Modern local_dir downloads are regular files. Its .cache metadata and
        # incomplete downloads are retained for automatic continuation on rerun.
        # No obsolete resume_download/local_dir_use_symlinks arguments are used.
        snapshot_download(repo_id=REPO_ID, revision=REVISION, repo_type="model",
                          allow_patterns=[entry["path"] for entry in catalog["files"]],
                          local_dir=str(destination), max_workers=args.workers,
                          token=False, force_download=args.force_redownload, etag_timeout=45)
        catalog["files"] = verify_files(destination, catalog)
    except Exception as error:
        catalog.update(state="failed", failure_type=type(error).__name__, failed_at_utc=now_utc())
        atomic_json(manifest_path, catalog)
        raise
    catalog.update(state="verified", verified_at_utc=now_utc())
    atomic_json(manifest_path, catalog)
    print(json.dumps({"verified": True, "model_path": str(destination / SUBFOLDER),
                      "files": len(catalog["files"]), "bytes": catalog["total_size_bytes"],
                      "manifest": str(manifest_path)}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
