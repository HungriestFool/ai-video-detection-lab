#!/usr/bin/env python3
"""Run the face-crop classifier with a verified face-box sidecar."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from annotate_target_video import load_defaker, write_jsonl
from render_apt_face_demo import FaceWindowScorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "faces", "outdir", "defaker-model", "defaker-config"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.dtype = "bfloat16"
    cv2.setNumThreads(2)
    rows = [json.loads(line) for line in args.faces.read_text().splitlines()]
    capture = cv2.VideoCapture(str(args.video))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not rows or len(rows) != int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or fps <= 0:
            raise ValueError("Face sidecar must cover exactly the source frames")
        model, metadata = load_defaker(args)
        scorer = FaceWindowScorer(model, args.video.resolve(), fps, cv2, np, metadata)
        args.outdir.mkdir(parents=True, exist_ok=False)
        windows = []
        with (args.outdir / "scores.jsonl").open("x") as output:
            for index, row in enumerate(rows):
                ok, frame = capture.read()
                match = row["target"]
                if not ok or row["frame_index"] != index or (match and match["identity"] != "Sam Altman"):
                    raise ValueError(f"Invalid Sam face input at frame {index}")
                window = scorer.observe(index, frame, index + 1 == len(rows), match=match)
                if window:
                    write_jsonl(output, window)
                    output.flush()
                    windows.append(window)
                    print(f"Scored window through source frame {index}", flush=True)
            if capture.read()[0]:
                raise ValueError("Source contains extra frames")
        if not windows or any(row["error"] for row in windows):
            raise RuntimeError("A face-crop window failed or no windows were produced")
        if model.device.type == "cuda" and any((row["peak_allocated_gpu_gib"] or 0) <= 0 for row in windows):
            raise RuntimeError("GPU inference evidence was missing for a window")
        print(json.dumps({
            "windows": len(windows), "device": str(model.device), "model_id": model.settings.model_id,
            "peak_allocated_gpu_gib": max(row["peak_allocated_gpu_gib"] or 0 for row in windows),
        }))
    finally:
        capture.release()


if __name__ == "__main__":
    main()
