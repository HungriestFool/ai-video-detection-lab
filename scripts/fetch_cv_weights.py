#!/usr/bin/env python3
"""Fetch official Native-Scale detector weights and pinned processor configs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile


VARIANTS = {
    "448p": {"id": "155ywOZpTu69tm6khb54gYNcOnHQlhyBi", "size": 1337515773},
    "720p": {"id": "1XKOlVLgFK--dlTNC71O0pHcuhwmx0_Z6", "size": 1337515374},
}
BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
BASE_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_checkpoint(variant: str, directory: Path) -> dict:
    spec = VARIANTS[variant]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"Qwen2.5ViT-{variant}.pth"
    part = target.with_suffix(".pth.part")
    url = f"https://drive.usercontent.google.com/download?id={spec['id']}&export=download&confirm=t"
    if target.exists():
        if target.stat().st_size != spec["size"] or not zipfile.is_zipfile(target):
            raise RuntimeError(f"Existing checkpoint is incomplete or invalid: {target}")
    else:
        offset = part.stat().st_size if part.exists() else 0
        if offset > spec["size"]:
            raise RuntimeError(f"Partial file exceeds expected size: {part}")
        if offset < spec["size"]:
            headers = {"User-Agent": "ai-video-detection-lab"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
                if offset and response.status == 206:
                    expected_range = f"bytes {offset}-"
                    if not response.headers.get("Content-Range", "").startswith(expected_range):
                        raise RuntimeError("Server returned an unexpected resume range")
                    mode = "ab"
                else:
                    # The server ignored Range; start again, never append a full response.
                    mode = "wb"
                if "text/html" in response.headers.get("Content-Type", ""):
                    raise RuntimeError("Drive returned an HTML page instead of weights; do not treat it as a checkpoint")
                with part.open(mode) as stream:
                    for chunk in iter(lambda: response.read(8 * 1024 * 1024), b""):
                        stream.write(chunk)
        if part.stat().st_size != spec["size"] or not zipfile.is_zipfile(part):
            raise RuntimeError(f"Download size/ZIP validation failed: {part}")
        part.rename(target)
    receipt = {
        "path": str(target.resolve()), "variant": variant,
        "source_page": f"https://drive.google.com/file/d/{spec['id']}/view",
        "size_bytes": target.stat().st_size, "sha256": file_hash(target),
        "sha256_origin": "computed_locally_no_author_checksum_published",
    }
    target.with_suffix(".download.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="720p")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models/native_scale"))
    parser.add_argument("--base-output-dir", type=Path, default=Path("artifacts/models/Qwen2.5-VL-3B-Instruct"))
    parser.add_argument("--skip-checkpoint", action="store_true")
    parser.add_argument("--skip-base", action="store_true")
    args = parser.parse_args()
    receipts = {}
    if not args.skip_checkpoint:
        receipts["checkpoint"] = download_checkpoint(args.variant, args.output_dir)
    if not args.skip_base:
        from huggingface_hub import snapshot_download

        # The detector checkpoint already includes every vision parameter.
        # Only architecture/processor files are needed from the base model.
        snapshot_download(
            repo_id=BASE_MODEL, revision=BASE_REVISION,
            local_dir=args.base_output_dir,
            allow_patterns=["*.json", "*.txt", "*.jinja", "LICENSE", "README.md"],
        )
        receipts["base"] = {
            "repo_id": BASE_MODEL, "revision": BASE_REVISION,
            "directory": str(args.base_output_dir.resolve()),
            "contains_language_model_weights": False,
        }
    print(json.dumps(receipts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
