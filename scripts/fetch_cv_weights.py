#!/usr/bin/env python3
"""Fetch official Native-Scale detector weights and pinned processor configs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.request
import zipfile


VARIANTS = {
    "448p": {"id": "155ywOZpTu69tm6khb54gYNcOnHQlhyBi", "size": 1337515773},
    "720p": {
        "id": "1XKOlVLgFK--dlTNC71O0pHcuhwmx0_Z6",
        "size": 1337515374,
        # Fingerprint of our complete official Drive download, not an author signature.
        "reference_sha256": "1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d",
    },
}
BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
BASE_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
OFFICIAL_HF_ENDPOINT = "https://huggingface.co"
ALLOWED_HF_ENDPOINTS = (OFFICIAL_HF_ENDPOINT, "https://hf-mirror.com")


class _DownloadProgress:
    """Report received bytes every 10 seconds, including a stalled connection."""

    def __init__(self, variant: str, offset: int, total: int):
        self.variant, self.file_bytes, self.total = variant, offset, total
        self.downloaded_bytes = 0
        self.phase = "connecting"
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._periodic, daemon=True)

    def _report(self):
        with self.lock:
            elapsed = time.monotonic() - self.started
            record = {
                "event": "native_scale_download_progress", "variant": self.variant,
                "phase": self.phase, "downloaded_bytes": self.downloaded_bytes,
                "file_bytes": self.file_bytes, "expected_file_bytes": self.total,
                "elapsed_s": round(elapsed, 2),
                "average_download_bytes_per_s": round(self.downloaded_bytes / max(elapsed, 0.001), 1),
            }
        print(json.dumps(record), file=sys.stderr, flush=True)

    def _periodic(self):
        while not self.stop.wait(10):
            self._report()

    def receiving_at(self, offset: int):
        with self.lock:
            self.file_bytes = offset
            self.phase = "receiving"

    def record(self, count: int):
        with self.lock:
            self.downloaded_bytes += count
            self.file_bytes += count

    def __enter__(self):
        self._report()
        self.worker.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop.set()
        self.worker.join()
        self.phase = "download_error" if exc_type else "body_received_pending_validation"
        self._report()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(path: Path, spec: dict) -> str:
    """Validate complete bytes before accepting an existing file or a download."""
    if path.stat().st_size != spec["size"] or not zipfile.is_zipfile(path):
        raise RuntimeError(f"Checkpoint size/ZIP validation failed: {path}")
    digest = file_hash(path)
    reference = spec.get("reference_sha256")
    if reference is not None and digest != reference:
        raise RuntimeError(f"Checkpoint SHA-256 differs from the recorded official-download copy: {path}")
    return digest


def parse_hf_endpoint(value: str) -> str:
    endpoint = value.strip().rstrip("/")
    if endpoint not in ALLOWED_HF_ENDPOINTS:
        raise argparse.ArgumentTypeError(
            "HF endpoint must be https://huggingface.co or https://hf-mirror.com; "
            "credentials, extra paths and other hosts are not allowed"
        )
    return endpoint


def download_checkpoint(variant: str, directory: Path) -> dict:
    spec = VARIANTS[variant]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"Qwen2.5ViT-{variant}.pth"
    part = target.with_suffix(".pth.part")
    url = f"https://drive.usercontent.google.com/download?id={spec['id']}&export=download&confirm=t"
    if target.exists():
        digest = verify_checkpoint(target, spec)
    else:
        offset = part.stat().st_size if part.exists() else 0
        if offset > spec["size"]:
            raise RuntimeError(f"Partial file exceeds expected size: {part}")
        if offset < spec["size"]:
            headers = {"User-Agent": "ai-video-detection-lab"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with _DownloadProgress(variant, offset, spec["size"]) as progress:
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
                        progress.receiving_at(stream.tell())
                        # read1 returns currently available body bytes so slow
                        # links do not hide progress behind an 8 MiB read.
                        read_chunk = getattr(response, "read1", response.read)
                        for chunk in iter(lambda: read_chunk(1024 * 1024), b""):
                            stream.write(chunk)
                            progress.record(len(chunk))
        digest = verify_checkpoint(part, spec)
        part.rename(target)
    receipt = {
        "path": str(target.resolve()), "variant": variant,
        "source_page": f"https://drive.google.com/file/d/{spec['id']}/view",
        "size_bytes": target.stat().st_size, "sha256": digest,
        "sha256_origin": "computed_locally_no_author_checksum_published",
    }
    if "reference_sha256" in spec:
        receipt.update(
            reference_sha256=spec["reference_sha256"],
            reference_sha256_verified=True,
            reference_sha256_origin=(
                "locally_recorded_fingerprint_of_complete_official_google_drive_download; "
                "not_an_author_published_checksum_or_signature"
            ),
        )
    target.with_suffix(".download.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="720p")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models/native_scale"))
    parser.add_argument("--base-output-dir", type=Path, default=Path("artifacts/models/Qwen2.5-VL-3B-Instruct"))
    parser.add_argument("--skip-checkpoint", action="store_true")
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument(
        "--hf-endpoint", type=parse_hf_endpoint,
        default=os.environ.get("AIV_HF_ENDPOINT", OFFICIAL_HF_ENDPOINT),
        help="Base configuration source only: official Hugging Face (default) or third-party hf-mirror.com; also AIV_HF_ENDPOINT",
    )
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
            endpoint=args.hf_endpoint, token=False,
        )
        receipts["base"] = {
            "repo_id": BASE_MODEL, "revision": BASE_REVISION,
            "directory": str(args.base_output_dir.resolve()),
            "endpoint": args.hf_endpoint,
            "endpoint_kind": "official" if args.hf_endpoint == OFFICIAL_HF_ENDPOINT else "third_party_mirror",
            "authentication_token_used": False,
            "cache_reuse_possible": True,
            "contains_language_model_weights": False,
        }
        (args.base_output_dir / "download_receipt.json").write_text(
            json.dumps(receipts["base"], indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(receipts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
