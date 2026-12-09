#!/usr/bin/env python3
"""Fetch only the pinned public DefakerOne2 preview checkpoint, with verification."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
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
ALLOWED_ENDPOINTS = {"https://huggingface.co", "https://hf-mirror.com"}
ROOT_DOCUMENTS = {"README.md", "LICENSE", "LICENSE.md", "LICENSE.txt"}
REQUIRED_FILES = {f"{SUBFOLDER}/{name}" for name in (
    "config.json", "model.safetensors", "processor_config.json", "tokenizer.json",
    "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "generation_config.json",
)}


def checked_endpoint(value: str) -> str:
    endpoint = value.strip().rstrip("/")
    if endpoint not in ALLOWED_ENDPOINTS:
        raise ValueError("hf-endpoint must be https://huggingface.co or https://hf-mirror.com")
    return endpoint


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


def validate_catalog(data: dict) -> dict:
    """Validate a pinned official-metadata snapshot, not a mirror's file list.

    A local snapshot is an operator-provided trust input; its byte-level SHA-256
    is recorded by load_catalog_file so the exact reference remains auditable.
    """
    if not isinstance(data, dict):
        raise ValueError("catalog must be a JSON object")
    expected = {"repo_id": REPO_ID, "revision": REVISION,
                "subfolder": SUBFOLDER, "metadata_url": METADATA_URL}
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("unsupported catalog schema_version")
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"catalog {key} does not match the pinned official reference")
    entries = data.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("catalog files must be a nonempty list")
    checked, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("catalog file requires a string path")
        relative = checked_relative_path(entry["path"])
        if relative != entry["path"] or relative in seen:
            raise ValueError(f"duplicate or noncanonical catalog path: {entry['path']}")
        if not (relative.startswith(SUBFOLDER + "/") or relative in ROOT_DOCUMENTS):
            raise ValueError(f"catalog contains a file outside preview/documents: {relative}")
        size = entry.get("size_bytes")
        if type(size) is not int or size < 0 or (relative in REQUIRED_FILES and size == 0):
            raise ValueError(f"invalid catalog file size: {relative}")
        hashes = {}
        for key, length in (("expected_sha256", 64), ("expected_git_blob_sha1", 40)):
            value = entry.get(key)
            if value is not None:
                if not isinstance(value, str) or re.fullmatch(rf"[0-9a-fA-F]{{{length}}}", value) is None:
                    raise ValueError(f"invalid {key}: {relative}")
                value = value.lower()
            hashes[key] = value
        if not any(hashes.values()):
            raise ValueError(f"catalog file has no checksum: {relative}")
        if relative in {f"{SUBFOLDER}/model.safetensors", f"{SUBFOLDER}/tokenizer.json"} and not hashes["expected_sha256"]:
            raise ValueError(f"this pinned LFS file requires a SHA-256 checksum: {relative}")
        checked.append({"path": relative, "size_bytes": size, **hashes})
        seen.add(relative)
    if not REQUIRED_FILES <= seen:
        raise ValueError(f"catalog is incomplete: missing {sorted(REQUIRED_FILES - seen)}")
    total = sum(entry["size_bytes"] for entry in checked)
    if type(data.get("total_size_bytes")) is not int or data["total_size_bytes"] != total:
        raise ValueError("catalog total_size_bytes does not match its files")
    result = {"schema_version": 1, **expected, "total_size_bytes": total,
              "files": sorted(checked, key=lambda entry: entry["path"])}
    if isinstance(data.get("metadata_fetched_at_utc"), str):
        result["metadata_fetched_at_utc"] = data["metadata_fetched_at_utc"]
    return result


def load_catalog_file(path: Path) -> dict:
    path = path.expanduser().resolve()
    raw = path.read_bytes()
    catalog = validate_catalog(json.loads(raw))
    catalog["catalog_source"] = {"kind": "local_snapshot", "path": str(path),
                                 "sha256": hashlib.sha256(raw).hexdigest(),
                                 "declared_official_metadata_url": METADATA_URL}
    return catalog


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
    for sibling in data.get("siblings", []):
        relative = checked_relative_path(sibling["rfilename"])
        if not (relative.startswith(SUBFOLDER + "/") or relative in ROOT_DOCUMENTS):
            continue
        size = sibling.get("size")
        if type(size) is not int or size < 0:
            raise ValueError(f"missing or invalid remote file size: {relative}")
        lfs = sibling.get("lfs") or {}
        selected.append({"path": relative, "size_bytes": size,
                         "expected_sha256": lfs.get("sha256"),
                         "expected_git_blob_sha1": sibling.get("blobId") if not lfs else None})
    catalog = validate_catalog({"schema_version": 1, "repo_id": REPO_ID, "revision": REVISION,
                                "subfolder": SUBFOLDER, "metadata_url": METADATA_URL,
                                "metadata_fetched_at_utc": now_utc(),
                                "total_size_bytes": sum(item["size_bytes"] for item in selected),
                                "files": selected})
    catalog["catalog_source"] = {"kind": "official_api", "url": METADATA_URL}
    return catalog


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
    result.add_argument("--hf-endpoint", default=os.environ.get("AIV_HF_ENDPOINT") or "https://huggingface.co",
                        help="weight-download endpoint; checksums come from the official API or an explicit local snapshot")
    result.add_argument("--catalog-file", type=Path,
                        help="offline official metadata snapshot; validate pinned identity, sizes and checksums without an API request")
    result.add_argument("--reserve-gib", type=float, default=1.0, help="additional free-space margin")
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="read the selected metadata source; do not create files or download weights")
    mode.add_argument("--verify-only", action="store_true", help="offline verification using saved download_manifest.json")
    result.add_argument("--force-redownload", action="store_true", help="replace selected files from the same pinned revision")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    download_endpoint = checked_endpoint(args.hf_endpoint)
    if args.workers < 1 or args.reserve_gib < 0:
        raise ValueError("workers must be positive and reserve-gib nonnegative")
    destination = args.dest.expanduser().absolute()
    manifest_path = destination / MANIFEST_NAME
    if args.verify_only:
        if args.catalog_file is not None:
            raise ValueError("--verify-only uses its saved receipt; do not combine it with --catalog-file")
        catalog = json.loads(manifest_path.read_text(encoding="utf-8"))
        validated = validate_catalog(catalog)
        catalog["files"] = verify_files(destination, validated)
        catalog.update(state="verified", verified_at_utc=now_utc())
        atomic_json(manifest_path, catalog)
        print(json.dumps({"verified": True, "files": len(catalog["files"]), "manifest": str(manifest_path)}))
        return 0
    catalog = load_catalog_file(args.catalog_file) if args.catalog_file is not None else fetch_catalog()
    remaining = 0
    for entry in catalog["files"]:
        path = regular_destination_file(destination, entry["path"])
        existing_complete = path.is_file() and path.stat().st_size == entry["size_bytes"]
        if args.force_redownload or not existing_complete:
            remaining += entry["size_bytes"]
    disk = shutil.disk_usage(nearest_existing(destination))
    plan = {"repo_id": REPO_ID, "revision": REVISION, "subfolder": SUBFOLDER,
            "download_endpoint": download_endpoint,
            "catalog_source": catalog["catalog_source"],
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
                   download_endpoint=download_endpoint,
                   downloader="huggingface_hub.snapshot_download",
                   downloader_version=importlib.metadata.version("huggingface_hub"))
    atomic_json(manifest_path, catalog)
    try:
        # Modern local_dir downloads are regular files. Completed files and
        # metadata may be reused, but partial-file recovery depends on the Hub
        # version. Hub 1.33.0 uses unique temporary files and removes them on
        # normal failure; a new process must not be assumed to resume them.
        # No obsolete resume_download/local_dir_use_symlinks arguments are used.
        snapshot_download(repo_id=REPO_ID, revision=REVISION, repo_type="model",
                          allow_patterns=[entry["path"] for entry in catalog["files"]],
                          local_dir=str(destination), max_workers=args.workers,
                          token=False, endpoint=download_endpoint,
                          force_download=args.force_redownload, etag_timeout=45)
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
