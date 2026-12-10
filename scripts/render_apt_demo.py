#!/usr/bin/env python3
"""Render two reference identities and the DefakerOne2 score on the supplied video."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from annotate_target_video import FaceMatcher, render


COLORS = {"Sam Altman": (181, 235, 83), "Dario Amodei": (100, 185, 255)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read reference image {path.name}")
    return image


class TwoFaces(FaceMatcher):
    def __init__(self, cv, yunet, sface, sam, dario):
        super().__init__(cv, yunet, sface, sam, max_side=1024, detection_threshold=0.65)
        faces = self.detect(dario)
        if len(faces) != 1:
            raise ValueError(f"Dario's reference contains {len(faces)} detected faces, expected one")
        self.templates = {
            "Sam Altman": self.reference,
            "Dario Amodei": self.feature(dario, faces[0]),
        }

    def candidates(self, frame):
        result = []
        for box in self.detect(frame):
            feature = self.feature(frame, box)
            scores = {
                name: float(self.recognizer.compare_cosine(reference, feature))
                for name, reference in self.templates.items()
            }
            if all(math.isfinite(score) for score in scores.values()):
                result.append((box, scores))
        return result

    def match(self, frame, threshold, margin):
        by_person = {name: [] for name in self.templates}
        for box, candidate_scores in self.candidates(frame):
            ranked = sorted(((score, name) for name, score in candidate_scores.items()), reverse=True)
            score, name = ranked[0]
            if score >= threshold and score - ranked[1][0] >= margin:
                by_person[name].append((score, box))
        height, width = frame.shape[:2]
        result = []
        for name, candidates in by_person.items():
            candidates.sort(key=lambda item: item[0], reverse=True)
            if not candidates:
                continue
            score, box = candidates[0]
            if len(candidates) > 1 and score - candidates[1][0] < margin:
                continue
            x, y, w, h = (float(v) for v in box[:4])
            x1, y1 = max(0, round(x)), max(0, round(y))
            x2, y2 = min(width, round(x + w)), min(height, round(y + h))
            if x2 > x1 and y2 > y1:
                result.append({"identity": name, "bbox_xywh": [x1, y1, x2 - x1, y2 - y1],
                               "identity_similarity": score, "face_detection_score": float(box[14])})
        return result or None


def draw(cv, frame, matches, score, scoring_enabled):
    for match in matches or ():
        color = COLORS[match["identity"]]
        x, y, width, height = match["bbox_xywh"]
        cv.rectangle(frame, (x, y), (x + width - 1, y + height - 1), color, 2, cv.LINE_AA)
        label = f"{match['identity']}  |  Match {match['identity_similarity']:.2f}"
        (size, high), low = cv.getTextSize(label, FONT, .55, 1)
        top = max(0, y - high - low - 10)
        if x < 311 and top < 104:
            top = min(frame.shape[0] - high - low - 10, y + height + 3)
        left = min(x, max(0, frame.shape[1] - size - 12))
        cv.rectangle(frame, (left, top), (left + size + 11, top + high + low + 9), (18, 20, 25), -1)
        cv.putText(frame, label, (left + 5, top + high + 3), FONT, .55, color, 1, cv.LINE_AA)

    if not scoring_enabled:
        return
    hud = frame[14:100, 14:309]
    dark = np.full_like(hud, (20, 14, 24))
    cv.addWeighted(hud, .13, dark, .87, 0, dst=hud)
    cv.line(frame, (14, 14), (14, 99), (219, 159, 237), 2)
    cv.putText(frame, "DEFAKERONE2  /  AI VIDEO SCORE", (27, 36), FONT, .46, (235, 225, 236), 1, cv.LINE_AA)
    if score is None:
        value, detail = "--", "Collecting the first window"
    elif score["error"]:
        value, detail = "--", "Window unavailable"
    else:
        value = f"{score['score_fake']:.3f} / 1"
        detail = f"Video window {score['window_start_s']:.1f} - {score['window_end_s']:.1f} s"
    cv.putText(frame, value, (26, 67), FONT, .84, (249, 243, 251), 2, cv.LINE_AA)
    cv.putText(frame, detail, (27, 87), FONT, .46, (215, 202, 215), 1, cv.LINE_AA)


def scan(video, matcher, threshold, margin, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    samples, thumbnails, n = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % max(1, round(fps / 3)) == 0:
            matches = matcher.match(frame, threshold, margin)
            raw = [{name: round(value, 4) for name, value in scores.items()}
                   for _, scores in matcher.candidates(frame)]
            t = n / fps
            samples.append({"time": t, "matches": matches, "raw": raw})
            if n % max(1, round(fps * 2)) == 0:
                draw(cv2, frame, matches, None, False)
                thumb = cv2.resize(frame, (319, 180), interpolation=cv2.INTER_AREA)
                cv2.putText(thumb, f"{t:.1f}s", (9, 21), FONT, .56, (30, 30, 30), 3, cv2.LINE_AA)
                cv2.putText(thumb, f"{t:.1f}s", (9, 21), FONT, .56, (255, 255, 255), 1, cv2.LINE_AA)
                thumbnails.append(thumb)
        n += 1
    cap.release()
    if not samples:
        raise ValueError("No frames decoded during identity check")
    m = Counter(row["identity"] for sample in samples for row in sample["matches"] or [])
    both = sum(len(sample["matches"] or []) == 2 for sample in samples)
    print(json.dumps({"sampled": len(samples), "identity_match_frames": m, "simultaneous": both}), flush=True)
    (outdir / "sampled_matches.json").write_text(json.dumps(samples, indent=2))
    if thumbnails:
        while len(thumbnails) % 3:
            thumbnails.append(np.zeros_like(thumbnails[0]))
        cv2.imwrite(str(outdir / "contact.jpg"),
                    cv2.vconcat([cv2.hconcat(thumbnails[i:i+3]) for i in range(0, len(thumbnails), 3)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "sam", "dario", "assets", "outdir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--defaker-model", type=Path)
    parser.add_argument("--defaker-config", type=Path)
    parser.add_argument("--threshold", type=float, default=.29)
    parser.add_argument("--margin", type=float, default=.065)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--faces-only", action="store_true")
    cli = parser.parse_args()
    if not -1 <= cli.threshold <= 1 or not 0 <= cli.margin <= 2:
        parser.error("Expected threshold in [-1, 1] and margin in [0, 2]")
    cv2.setNumThreads(2)
    dario = read_image(cli.dario)
    yunet = cli.assets / "face_detection_yunet_2023mar.onnx"
    sface = cli.assets / "face_recognition_sface_2021dec.onnx"

    def matcher(cv, yu, sf, sam):
        return TwoFaces(cv, yu, sf, sam, dario)

    if cli.scan:
        scan(cli.video, matcher(cv2, yunet, sface, read_image(cli.sam)), cli.threshold, cli.margin, cli.outdir)
        return
    if not cli.faces_only and not (cli.defaker_model and cli.defaker_config):
        parser.error("scoring requires --defaker-model and --defaker-config")
    args = SimpleNamespace(
        video=cli.video, reference=cli.sam, outdir=cli.outdir, yunet=yunet, sface=sface,
        faces_only=cli.faces_only, defaker_config=cli.defaker_config, defaker_model=cli.defaker_model,
        device=cli.device, dtype="bfloat16", threshold=cli.threshold, margin=cli.margin,
    )
    error = render(
        args, matcher_factory=matcher, overlay=draw,
        on_progress=lambda done, total: print(f"Rendered {done}/{total} frames", flush=True),
    )
    identities, both = Counter(), 0
    with (args.outdir / "faces.jsonl").open() as stream:
        for line in stream:
            detections = json.loads(line)["target"] or []
            both += len(detections) == 2
            identities.update(match["identity"] for match in detections)
    summary = json.loads((args.outdir / "summary.json").read_text())
    summary.update(identity_match_frames=dict(identities), simultaneous_match_frames=both)
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("APT_DEMO_RESULT", json.dumps(summary), flush=True)
    if error or (not cli.faces_only and not summary["successful_score_windows"]):
        raise RuntimeError("Some scoring windows did not return a valid result")


if __name__ == "__main__":
    main()
