#!/usr/bin/env python3
"""Download and verify the two OpenCV Zoo weights used in the web demo."""

import argparse
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
REVISION = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
BASE_URL = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{REVISION}/models"
ASSETS = {
    "face_detection_yunet_2023mar.onnx": (
        "face_detection_yunet", 232589,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec.onnx": (
        "face_recognition_sface", 38696353,
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def verify(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected file size for {path.name}")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA256 verification failed for {path.name}")


def download(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    for name, (folder, size, digest) in ASSETS.items():
        dest = outdir / name
        if dest.exists():
            verify(dest, size, digest)
            print(f"Verified {dest}")
            continue
        request = Request(f"{BASE_URL}/{folder}/{name}", headers={"User-Agent": "ai-video-detection-lab"})
        with NamedTemporaryFile(dir=outdir, suffix=".part", delete=False) as output:
            temp = Path(output.name)
            try:
                with urlopen(request, timeout=90) as response:
                    remaining = size
                    while block := response.read(min(1024 * 1024, remaining + 1)):
                        if len(block) > remaining:
                            raise ValueError(f"Download exceeds pinned size for {name}")
                        output.write(block)
                        remaining -= len(block)
                output.close()
                verify(temp, size, digest)
                temp.replace(dest)
            finally:
                output.close()
                temp.unlink(missing_ok=True)
        print(f"Verified {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=ROOT / "artifacts/models/target-face")
    download(parser.parse_args().outdir)
