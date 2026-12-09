"""Reproducible, video-only DefakerOne2 inference; no ms-swift dependency.

This adapter is a first-token Real/Fake classifier, not the paper's complete
entropy-routing pipeline. Heavy dependencies are imported only during inference.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any


ADAPTER_VERSION = "defakerone2-video-only-v2"
SCORE_METHOD = "full_vocab_exact_label_variants_v1"
PROMPT = "Is this video real or fake? Answer only Real or Fake"
DEFAULT_REVISION = "00111bb17f534a42fa66ccd07bb82390a0019174"


@dataclasses.dataclass(frozen=True)
class Settings:
    model_id: str = "defakerone2-preview-video-only"
    hf_repo: str = "qcf568/DefakerOne2"
    revision: str = DEFAULT_REVISION
    subfolder: str = "preview"
    dtype: str = "bfloat16"
    device: str = "cuda:0"
    attn_implementation: str = "sdpa"
    fps: float = 2.0
    min_frames: int = 4
    max_frames: int = 32
    num_frames: int | None = None
    min_video_pixels: int = 4096
    max_video_pixels: int = 25165824
    threshold: float = 0.5
    minimum_label_mass: float = 0.01
    strict_output: bool = False
    seed: int = 20261209

    def validate(self) -> None:
        if not self.model_id or not self.revision or not self.hf_repo:
            raise ValueError("model_id, hf_repo and revision must be nonempty")
        if self.subfolder not in {"preview", "release"}:
            raise ValueError("subfolder must be preview or release")
        if self.dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("dtype must be bfloat16, float16 or float32")
        if self.attn_implementation not in {"sdpa", "eager", "flash_attention_2"}:
            raise ValueError("unsupported attention implementation")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be positive and finite")
        if not 1 <= self.min_frames <= self.max_frames:
            raise ValueError("require 1 <= min_frames <= max_frames")
        if self.num_frames is not None and not 1 <= self.num_frames <= self.max_frames:
            raise ValueError("num_frames must be between 1 and max_frames")
        if not 1024 <= self.min_video_pixels <= self.max_video_pixels:
            raise ValueError("invalid total video pixel budget")
        if not 0 < self.threshold < 1 or not 0 <= self.minimum_label_mass <= 1:
            raise ValueError("invalid classification threshold or minimum_label_mass")
        if self.device != "cpu" and not self.device.startswith("cuda"):
            raise ValueError("device must be cpu or cuda[:index]")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_settings(path: Path | None, overrides: dict[str, Any]) -> Settings:
    values: dict[str, Any] = {}
    if path is not None:
        import yaml

        values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(values, dict):
            raise ValueError("model config must contain a mapping")
        unknown = set(values) - {field.name for field in dataclasses.fields(Settings)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
    values.update({key: value for key, value in overrides.items() if value is not None})
    if overrides.get("fps") is not None:
        values["num_frames"] = None
    if values.get("subfolder") == "release" and "model_id" not in overrides:
        values["model_id"] = "defakerone2-release-video-only"
    settings = Settings(**values)
    settings.validate()
    return settings


def read_manifest(path: Path, data_root: Path | None = None) -> list[dict[str, Any]]:
    rows, seen = [], set()
    base = data_root.resolve() if data_root else path.resolve().parent
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not all(key in row for key in ("sample_id", "path", "dataset")):
            raise ValueError(f"manifest line {line_number}: sample_id, path, dataset required")
        if not isinstance(row["sample_id"], str) or not row["sample_id"]:
            raise ValueError(f"manifest line {line_number}: sample_id must be a nonempty string")
        if row["sample_id"] in seen:
            raise ValueError(f"duplicate sample_id: {row['sample_id']}")
        if "label" in row and row["label"] is not None:
            if type(row["label"]) is not int or row["label"] not in (0, 1):
                raise ValueError(f"manifest line {line_number}: label must be 0 real or 1 fake")
        if not isinstance(row["dataset"], str) or not row["dataset"]:
            raise ValueError(f"manifest line {line_number}: dataset must be a nonempty string")
        if not isinstance(row["path"], str) or not row["path"]:
            raise ValueError(f"manifest line {line_number}: path must be a nonempty string")
        video_path = Path(row["path"]).expanduser()
        row["path"] = str((base / video_path).resolve() if not video_path.is_absolute() else video_path.resolve())
        seen.add(row["sample_id"])
        rows.append(row)
    if not rows:
        raise ValueError("manifest is empty")
    return rows


def exact_label_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    """Collect only single tokens whose decoded text is exactly Real or Fake.

    Substring matching would incorrectly include tokens such as 'faker'. The
    normalization sums disjoint token sets, including optional leading spaces.
    """
    found: dict[str, list[int]] = {}
    for name in ("real", "fake"):
        token_ids = set()
        for form in (name, name.capitalize(), name.upper()):
            for prefix in ("", " ", "\n"):
                encoded = tokenizer.encode(prefix + form, add_special_tokens=False)
                if len(encoded) != 1:
                    continue
                decoded = tokenizer.decode(encoded, skip_special_tokens=False)
                if decoded.strip().casefold() == name:
                    token_ids.add(int(encoded[0]))
        if not token_ids:
            raise ValueError(f"tokenizer has no exact single-token {name} label")
        found[name] = sorted(token_ids)
    if set(found["real"]) & set(found["fake"]):
        raise ValueError("Real and Fake token sets overlap")
    return found


def logsumexp(values: list[float]) -> float:
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("class logits must be nonempty and finite")
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def conditional_fake_score(real_logits: list[float], fake_logits: list[float]) -> float:
    """Return P(Fake | next token belongs to an exact Real/Fake label set)."""
    real, fake = logsumexp(real_logits), logsumexp(fake_logits)
    delta = real - fake
    if delta >= 0:
        ratio = math.exp(-delta)
        return ratio / (1.0 + ratio)
    return 1.0 / (1.0 + math.exp(delta))


def sample_indices(total_frames: int, source_fps: float, settings: Settings) -> list[int]:
    """Uniform whole-video sampling matching the processor's FPS/count rule.

    The max_frames cap is explicitly smaller than the checkpoint's 768 default.
    Unlike the complete paper pipeline, there is no entropy routing or cropping.
    """
    if total_frames < 1 or source_fps <= 0 or not math.isfinite(source_fps):
        raise ValueError("video has no frames or valid FPS metadata")
    if settings.num_frames is None:
        count = min(max(int(total_frames / source_fps * settings.fps), settings.min_frames),
                    settings.max_frames, total_frames)
    else:
        count = min(settings.num_frames, total_frames)
    if count == 1:
        return [0]
    return [round(index * (total_frames - 1) / (count - 1)) for index in range(count)]


def decode_video(path: Path, settings: Settings) -> tuple[Any, Any]:
    """Decode RGB with PyAV, preserving original FPS and selected frame indices.

    Some MP4/WebM containers omit their frame count. Count frames in a separate
    pass in that case, without retaining the entire uncompressed video in RAM.
    """
    import av
    import numpy as np
    from transformers.video_utils import VideoMetadata

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("file has no video stream")
        stream = container.streams.video[0]
        total_frames = stream.frames
        source_fps = float(stream.average_rate or stream.guessed_rate or 0)
        if total_frames <= 0:
            total_frames = sum(1 for _ in container.decode(video=0))
    indices = sample_indices(total_frames, source_fps, settings)
    wanted = set(indices)
    frames, actual_indices = [], []
    with av.open(str(path)) as container:
        for frame_index, frame in enumerate(container.decode(video=0)):
            if frame_index in wanted:
                frames.append(frame.to_ndarray(format="rgb24"))
                actual_indices.append(frame_index)
            if frame_index >= indices[-1]:
                break
    if actual_indices != indices:
        raise ValueError("decoded frame count differs from container metadata; repair/remux the video")
    video = np.stack(frames)
    metadata = VideoMetadata(total_num_frames=total_frames, fps=source_fps,
                             width=video.shape[2], height=video.shape[1],
                             duration=total_frames / source_fps, video_backend="pyav",
                             frames_indices=actual_indices)
    return video, metadata


class DefakerOne2:
    """One video per forward pass; model weights stay loaded between samples."""

    def __init__(self, settings: Settings, model_path: Path | None = None):
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        settings.validate()
        self.settings, self.torch = settings, torch
        self.device = torch.device(settings.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; choose a GPU environment or explicitly use --device cpu --dtype float32")
        if self.device.type == "cuda" and settings.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("this GPU does not support bfloat16; select --dtype float16")
        random.seed(settings.seed)
        torch.manual_seed(settings.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(settings.seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        local_path = model_path.expanduser().resolve() if model_path else None
        if local_path and not (local_path / "config.json").is_file():
            variant_path = local_path / settings.subfolder
            if (variant_path / "config.json").is_file():
                local_path = variant_path
            else:
                raise FileNotFoundError("model-path must contain config.json, or a preview/release subdirectory")
        source = str(local_path) if local_path else settings.hf_repo
        load_kwargs = {"local_files_only": True} if local_path else {
            "revision": settings.revision, "subfolder": settings.subfolder}
        self.processor = AutoProcessor.from_pretrained(source, trust_remote_code=False, **load_kwargs)
        self.label_ids = exact_label_token_ids(self.processor.tokenizer)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            source, dtype=getattr(torch, settings.dtype), device_map={"": str(self.device)},
            attn_implementation=settings.attn_implementation, trust_remote_code=False, **load_kwargs)
        self.model.eval()
        if self.model.config.model_type != "qwen3_5":
            raise ValueError("expected a Qwen3.5 DefakerOne2 checkpoint")
        processor_class = type(self.processor).__name__
        if processor_class not in {"Qwen3VLProcessor", "Qwen3_5Processor"}:
            raise ValueError(f"unexpected processor: {processor_class}")
        self.provenance = {
            "adapter_version": ADAPTER_VERSION, "score_method": SCORE_METHOD,
            "protocol": "video_only_uniform_whole_video_no_entropy_routing",
            "requested_hf_repo": settings.hf_repo, "requested_revision": settings.revision,
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "local_weights": bool(local_path), "local_revision_verified": False if local_path else None,
            "variant": settings.subfolder, "settings": dataclasses.asdict(settings),
            "label_token_ids": self.label_ids, "prompt": PROMPT,
            "processor_class": processor_class,
            "chat_template_sha256": hashlib.sha256(str(self.processor.chat_template).encode()).hexdigest(),
            "packages": {name: importlib.metadata.version(name)
                         for name in ("torch", "torchvision", "transformers", "accelerate", "av", "numpy")},
            "device_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu",
            "local_config_sha256": sha256_file(local_path / "config.json") if local_path else None,
        }

    def predict(self, path: Path) -> dict[str, Any]:
        torch, settings = self.torch, self.settings
        self.failure_context = {"stage": "validate_input"}
        if not path.is_file():
            raise FileNotFoundError(str(path))
        self.failure_context["stage"] = "device_preparation"
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        self.failure_context["stage"] = "decode_video"
        video, metadata = decode_video(path, settings)
        return self._predict_decoded(path, video, metadata, start)

    def predict_frames(self, video: Any, metadata: Any, *, source_path: Path,
                       frame_indices: list[int], timestamps_s: list[float]) -> dict[str, Any]:
        """Score one already-decoded RGB window with the same baseline classifier.

        This entry point never decodes, samples or re-encodes the source video.
        The caller supplies metadata whose frame positions encode the intended
        presentation timestamps; integer source indices remain separate below.
        """
        self.failure_context = {"stage": "validate_rgb_window"}
        shape = getattr(video, "shape", ())
        if len(shape) != 4 or shape[-1] != 3 or not 1 <= shape[0] <= self.settings.max_frames:
            raise ValueError("RGB window must have shape T,H,W,3 within max_frames")
        if str(getattr(video, "dtype", "")) != "uint8":
            raise ValueError("RGB window must contain original uint8 decoder pixels")
        if len(frame_indices) != shape[0] or len(timestamps_s) != shape[0]:
            raise ValueError("Frame indices and presentation timestamps must match the RGB window")
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
            self.torch.cuda.reset_peak_memory_stats(self.device)
        result = self._predict_decoded(source_path, video, metadata, time.perf_counter())
        result["diagnostics"].update(
            sampled_frame_indices=list(frame_indices), sampled_timestamps_s=list(timestamps_s),
            timestamp_source="decoded_frame_pts_relative_to_first_frame",
            processor_frame_positions=list(metadata.frames_indices), input_frame_count=int(shape[0]),
        )
        return result

    def _predict_decoded(self, path: Path, video: Any, metadata: Any, start: float) -> dict[str, Any]:
        # Shared original processor/forward/scoring body. The baseline predict()
        # keeps its original decoder, sampling, prompt, settings and timer start.
        torch, settings = self.torch, self.settings
        self.failure_context.update(stage="chat_template", decoded_video_type=type(video).__name__,
                                    decoded_video_shape=list(getattr(video, "shape", ())),
                                    video_metadata_type=type(metadata).__name__)
        messages = [{"role": "user", "content": [
            {"type": "video", "video": str(path)}, {"type": "text", "text": PROMPT}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        self.failure_context["stage"] = "processor"
        # Transformers 5.2 ignores flat return_tensors for a modality when that
        # modality also has a nested kwargs dictionary. Set it in both branches.
        # Metadata is supplied to the video processor for timestamps, then the
        # outer Qwen processor removes it before returning model input tensors.
        inputs = self.processor(
            text=[text], videos=[video],
            videos_kwargs={"video_metadata": [metadata], "do_sample_frames": False,
                           "return_tensors": "pt", "return_metadata": True,
                           "size": {"shortest_edge": settings.min_video_pixels,
                                    "longest_edge": settings.max_video_pixels}},
            text_kwargs={"add_special_tokens": False, "return_tensors": "pt"})
        inputs.pop("video_metadata", None)
        self.failure_context.update(stage="processor_tensor_contract",
                                    processor_output_types={key: type(value).__name__
                                                            for key, value in inputs.items()})
        for key in ("input_ids", "pixel_values_videos", "video_grid_thw"):
            if key not in inputs or not torch.is_tensor(inputs[key]):
                raise TypeError(f"processor must return {key} as a torch.Tensor; got "
                                f"{type(inputs.get(key)).__name__}")
        grid = inputs.get("video_grid_thw")
        grid_list = grid.tolist() if grid is not None else None
        input_tokens = int(inputs["input_ids"].shape[-1])
        self.failure_context["stage"] = "move_inputs_to_device"
        inputs = {key: value.to(self.device) if torch.is_tensor(value) else value
                  for key, value in inputs.items()}
        self.failure_context["stage"] = "model_forward"
        with torch.inference_mode():
            output = self.model(**inputs, logits_to_keep=1, use_cache=False)
            self.failure_context["stage"] = "score_labels"
            logits = output.logits[0, -1].float()
            real_values = logits[self.label_ids["real"]].tolist()
            fake_values = logits[self.label_ids["fake"]].tolist()
            score = conditional_fake_score(real_values, fake_values)
            all_label_ids = self.label_ids["real"] + self.label_ids["fake"]
            label_mass = float(torch.exp(torch.logsumexp(logits[all_label_ids], dim=0)
                                         - torch.logsumexp(logits, dim=0)).item())
            top_id = int(logits.argmax().item())
            top_token = self.processor.tokenizer.decode([top_id], skip_special_tokens=False)
        if not math.isfinite(label_mass):
            raise ValueError("nonfinite probability mass from model logits")
        warnings = []
        if top_id not in all_label_ids:
            warnings.append("greedy_next_token_is_not_an_exact_real_fake_label")
        if label_mass < settings.minimum_label_mass:
            warnings.append("low_real_fake_token_probability_mass")
        if warnings and settings.strict_output:
            raise ValueError("unexpected classification output: " + ", ".join(warnings))
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        predicted_label = int(score >= settings.threshold)
        return {
            "score_fake": score, "label": predicted_label, "pred_label": predicted_label,
            "latency_s": time.perf_counter() - start, "error": None,
            "diagnostics": {"label_probability_mass": label_mass, "greedy_next_token": top_token,
                            "warnings": warnings, "source_fps": metadata.fps,
                            "source_total_frames": metadata.total_num_frames,
                            "sampled_frame_indices": metadata.frames_indices,
                            "sampled_timestamps_s": [index / metadata.fps for index in metadata.frames_indices],
                            "video_grid_thw": grid_list, "input_tokens": input_tokens,
                            "peak_allocated_gpu_gib": (torch.cuda.max_memory_allocated(self.device) / 1024**3
                                                       if self.device.type == "cuda" else None)},
        }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-path", type=Path, help="local checkpoint directory; otherwise pinned HF download")
    parser.add_argument("--data-root", type=Path, help="base for relative video paths; default manifest directory")
    parser.add_argument("--revision")
    parser.add_argument("--variant", dest="subfolder", choices=["preview", "release"])
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager", "flash_attention_2"])
    parser.add_argument("--max-frames", type=int)
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument("--fps", type=float)
    sample_group.add_argument("--num-frames", type=int)
    parser.add_argument("--max-video-pixels", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--strict-output", action="store_true", default=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true", help="validate config and file existence without model imports")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="resume identical manifest/settings, retaining failed rows")
    mode.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    override_names = {field.name for field in dataclasses.fields(Settings)}
    overrides = {key: value for key, value in vars(args).items() if key in override_names and value is not None}
    settings = load_settings(args.config, overrides)
    rows = read_manifest(args.manifest, args.data_root)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("limit must be positive")
        rows = rows[:args.limit]
    manifest_hash = sha256_file(args.manifest)
    adapter_hash = sha256_file(Path(__file__))
    run_key = json_hash({"adapter": ADAPTER_VERSION, "adapter_file_sha256": adapter_hash,
                         "settings": dataclasses.asdict(settings),
                         "manifest_sha256": manifest_hash, "rows": rows,
                         "model_path": str(args.model_path.resolve()) if args.model_path else None})
    if args.dry_run:
        missing = [row["sample_id"] for row in rows if not Path(row["path"]).is_file()]
        print(json.dumps({"dry_run": True, "samples": len(rows), "missing_sample_ids": missing,
                          "settings": dataclasses.asdict(settings), "run_key": run_key}, ensure_ascii=False))
        return 1 if missing else 0
    completed, failed = set(), 0
    if args.output.exists() and not (args.resume or args.overwrite):
        raise FileExistsError("output exists; use --resume or --overwrite explicitly")
    if args.resume and args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            previous = json.loads(line)
            if previous.get("provenance", {}).get("run_key") != run_key:
                raise ValueError("cannot resume: manifest, parameters or model path changed")
            if previous["sample_id"] in completed:
                raise ValueError("duplicate sample in existing predictions")
            completed.add(previous["sample_id"])
            failed += int(previous.get("error") is not None)
    pending = [row for row in rows if row["sample_id"] not in completed]
    if not pending:
        print(json.dumps({"completed": len(completed), "failed": failed, "nothing_to_run": True}))
        return 1 if failed else 0
    detector = DefakerOne2(settings, args.model_path)
    provenance = {**detector.provenance, "run_key": run_key, "manifest_sha256": manifest_hash,
                  "adapter_file_sha256": adapter_hash}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a" if args.resume else "w", encoding="utf-8") as output:
        for row in pending:
            start = time.perf_counter()
            record = {"sample_id": row["sample_id"], "dataset": row["dataset"], "path": row["path"],
                      "model_id": settings.model_id, "true_label": row.get("label"), "provenance": provenance}
            try:
                record.update(detector.predict(Path(row["path"])))
            except Exception as error:
                failed += 1
                context = getattr(detector, "failure_context", {})
                print(json.dumps({"event": "prediction_failed", "sample_id": row["sample_id"],
                                  "context": context}, ensure_ascii=False), file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
                record.update(score_fake=None, label=None, pred_label=None,
                              latency_s=time.perf_counter() - start,
                              error={"type": type(error).__name__, "message": str(error),
                                     "stage": context.get("stage")},
                              diagnostics={"failure_context": context})
                if detector.device.type == "cuda":
                    detector.torch.cuda.empty_cache()
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            print(json.dumps({key: record[key] for key in ("sample_id", "score_fake", "label", "latency_s", "error")},
                             ensure_ascii=False), file=sys.stderr, flush=True)
    print(json.dumps({"output": str(args.output), "samples": len(rows), "failed": failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError, ImportError) as error:
        traceback.print_exc(file=sys.stderr)
        raise SystemExit(2)
