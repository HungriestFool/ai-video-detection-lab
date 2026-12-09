"""Batch MP4 adapter for the pinned Native-Scale visual classifier.

Only this integration is stored in our project. The upstream model and loader
are imported from an independently downloaded checkout. No language decoder is
constructed, and failed video decoding is never replaced by black frames.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


SOURCE_720P_SHA256 = "1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d"
SOURCE_720P_SIZE = 1337515374


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint-index JSON key: {key}")
        result[key] = value
    return result


def _plain_shard_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("Shard filename must be a nonempty relative string")
    path = PurePosixPath(relative)
    if (path.is_absolute() or ".." in path.parts or "\\" in relative or
        str(path) != relative or path.suffix != ".safetensors"):
        raise ValueError("Unsafe or noncanonical checkpoint shard filename")
    target = root.joinpath(*path.parts)
    if target.resolve() != target or not target.is_file():
        raise ValueError("Checkpoint shards must be ordinary files without symlink components")
    return target


def load_sharded_checkpoint(checkpoint: Path, expected_index_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify a pinned standard safetensors index and return its CPU state dict.

    Source-PTH SHA identifies the converted logical checkpoint; it is never
    presented as the SHA of the index or shards. No original PTH is reconstructed.
    """
    if not isinstance(expected_index_sha256, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected_index_sha256) is None:
        raise ValueError("Sharded checkpoints require checkpoint.index_sha256 from the verified conversion")
    checkpoint = checkpoint.expanduser().absolute()
    if checkpoint.resolve() != checkpoint:
        raise ValueError("Checkpoint index/directory must not contain symlink components")
    if checkpoint.is_dir():
        indices = sorted(checkpoint.glob("*.safetensors.index.json"))
        if len(indices) != 1:
            raise ValueError("Checkpoint directory must contain exactly one *.safetensors.index.json")
        checkpoint = indices[0]
    if (not checkpoint.name.endswith(".safetensors.index.json") or
        checkpoint.resolve() != checkpoint or not checkpoint.is_file()):
        raise ValueError("Expected an ordinary *.safetensors.index.json file")
    actual_index_sha256 = sha256_file(checkpoint)
    if actual_index_sha256 != expected_index_sha256.lower():
        raise RuntimeError("Checkpoint index SHA-256 mismatch")
    index = json.loads(checkpoint.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
    metadata, weight_map = index.get("metadata"), index.get("weight_map")
    if not isinstance(metadata, dict) or not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Safetensors index requires metadata and a nonempty weight_map")
    if (metadata.get("source_checkpoint_sha256") != SOURCE_720P_SHA256 or
        type(metadata.get("source_checkpoint_size_bytes")) is not int or
        metadata["source_checkpoint_size_bytes"] != SOURCE_720P_SIZE):
        raise ValueError("Sharded index does not identify the verified official 720p source checkpoint")
    if type(metadata.get("total_size")) is not int or metadata["total_size"] <= 0:
        raise ValueError("Index metadata.total_size must be positive tensor bytes")
    if any(not isinstance(key, str) or not key or not isinstance(value, str)
           for key, value in weight_map.items()):
        raise ValueError("weight_map must map nonempty tensor names to shard filenames")
    shard_files = metadata.get("shard_files")
    if not isinstance(shard_files, dict) or set(shard_files) != set(weight_map.values()):
        raise ValueError("shard_files must exactly describe all weight_map shards")
    verified_shards = {}
    for filename in sorted(shard_files):
        path = _plain_shard_path(checkpoint.parent, filename)
        entry = shard_files[filename]
        if not isinstance(entry, dict) or type(entry.get("size_bytes")) is not int or entry["size_bytes"] <= 0:
            raise ValueError("Every shard requires a positive size_bytes")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            raise ValueError("Every shard requires a SHA-256 digest")
        if path.stat().st_size != entry["size_bytes"] or sha256_file(path) != digest.lower():
            raise RuntimeError(f"Checkpoint shard size/SHA-256 mismatch: {filename}")
        verified_shards[filename] = {"size_bytes": entry["size_bytes"], "sha256": digest.lower()}

    # Import only after all file hashes are verified. This helper can be tested
    # with CPU Torch and does not construct a model or initialize CUDA.
    from safetensors import safe_open

    state, tensor_bytes = {}, 0
    for filename in sorted(shard_files):
        expected_keys = {key for key, owner in weight_map.items() if owner == filename}
        with safe_open(str(checkpoint.parent / filename), framework="pt", device="cpu") as shard:
            keys = list(shard.keys())
            if len(keys) != len(set(keys)) or set(keys) != expected_keys:
                raise RuntimeError(f"Shard tensor keys disagree with weight_map: {filename}")
            for key in keys:
                if key in state:
                    raise RuntimeError(f"Duplicate tensor across checkpoint shards: {key}")
                tensor = shard.get_tensor(key)
                state[key] = tensor
                tensor_bytes += tensor.numel() * tensor.element_size()
    if set(state) != set(weight_map) or tensor_bytes != metadata["total_size"]:
        raise RuntimeError("Checkpoint tensors do not exactly match index coverage/total_size")
    info = {"checkpoint_format": "safetensors_sharded", "checkpoint_sha256": SOURCE_720P_SHA256,
            "checkpoint_sha256_kind": "logical_source_pth_sha256_from_verified_index",
            "source_pth_sha256": SOURCE_720P_SHA256, "source_pth_size_bytes": SOURCE_720P_SIZE,
            "checkpoint_index_path": str(checkpoint), "index_sha256": actual_index_sha256,
            "shard_files": verified_shards, "tensor_count": len(state), "tensor_total_size_bytes": tensor_bytes}
    return state, info


def read_manifest(path: Path, data_root: Path | None = None) -> list[dict[str, Any]]:
    """Resolve paths and validate supervision before allocating a GPU model."""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    root = data_root or path.parent
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            for key in ("sample_id", "path", "label", "dataset"):
                if key not in item:
                    raise ValueError(f"{path}:{number}: missing {key}")
            sample_id = str(item["sample_id"])
            if not sample_id or sample_id in seen:
                raise ValueError(f"{path}:{number}: empty or duplicate sample_id")
            if item["label"] not in (0, 1):
                raise ValueError(f"{path}:{number}: label must be 0 (real) or 1 (AI)")
            video = Path(item["path"]).expanduser()
            if not video.is_absolute():
                video = root / video
            item = dict(item, sample_id=sample_id, path=str(video.resolve()))
            records.append(item)
            seen.add(sample_id)
    if not records:
        raise ValueError(f"Empty manifest: {path}")
    return records


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import upstream file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _verify_checkout(directory: Path, revision: str) -> str:
    head = subprocess.check_output(
        ["git", "-C", str(directory), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != revision:
        raise RuntimeError(f"Upstream revision mismatch: expected {revision}, got {head}")
    changes = subprocess.check_output(
        ["git", "-C", str(directory), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if changes:
        raise RuntimeError("Upstream tracked files have local changes; use a clean pinned checkout")
    return head


class NativeScaleDetector:
    """Load a complete detector checkpoint once, then predict many videos."""

    def __init__(self, config: dict[str, Any], project_root: Path):
        import torch
        import pandas as pd
        from transformers import AutoConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VisionTransformerPretrainedModel,
        )

        started = time.perf_counter()
        self.torch = torch
        self.config = config
        self.model_id = config["model_id"]
        self.device = torch.device(config["runtime"].get("device", "cuda:0"))
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Native-Scale inference requires an available CUDA GPU")
        torch.cuda.set_device(self.device)
        self.threshold = float(config["runtime"].get("threshold", 0.5))
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        seed = int(config["runtime"].get("seed", 20261209))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        upstream = _resolve(project_root, config["upstream"]["directory"])
        revision = _verify_checkout(upstream, config["upstream"]["revision"])
        checkpoint_arg = Path(config["checkpoint"]["path"]).expanduser()
        checkpoint_arg = checkpoint_arg if checkpoint_arg.is_absolute() else project_root / checkpoint_arg
        sharded = checkpoint_arg.is_dir() or checkpoint_arg.name.endswith(".safetensors.index.json")
        checkpoint = checkpoint_arg.absolute() if sharded else _resolve(project_root, config["checkpoint"]["path"])
        base = _resolve(project_root, config["base_model"]["directory"])
        if (not checkpoint.exists()) or not (base / "config.json").is_file():
            raise FileNotFoundError("Download the detector checkpoint and base configuration first")
        expected_size = config["checkpoint"].get("size_bytes")

        # The official release contains the whole vision backbone plus the head.
        # Check all keys strictly; do not silently run an untrained backbone.
        payload = None
        if sharded:
            state, checkpoint_info = load_sharded_checkpoint(checkpoint, config["checkpoint"].get("index_sha256"))
            if expected_size is not None and int(expected_size) != checkpoint_info["source_pth_size_bytes"]:
                raise RuntimeError("Sharded source checkpoint size disagrees with selected release")
        else:
            if not checkpoint.is_file() or (expected_size is not None and checkpoint.stat().st_size != int(expected_size)):
                raise RuntimeError("Checkpoint size does not match the selected official release")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            state = payload.get("model_state_dict", payload)
            checkpoint_info = {"checkpoint_format": "pytorch_pth", "checkpoint_sha256": sha256_file(checkpoint)}
        source_key_count = len(state)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        if sharded and len(state) != source_key_count:
            raise RuntimeError("Duplicate tensor names after removing module. prefix")
        for required in ("backbone.patch_embed.proj.weight", "head.weight", "head.bias"):
            if required not in state:
                raise RuntimeError(f"Incomplete detector checkpoint: missing {required}")
        if state["head.weight"].shape[0] != 1:
            raise RuntimeError("This adapter expects the official one-logit binary classifier")

        model_module = _load_module(
            "_aidetect_native_scale_model", upstream / "models/Qwen2_5VL_ViT/model.py"
        )
        loader_module = _load_module(
            "_aidetect_native_scale_loader", upstream / "dataset/qwen2_5vl_loader.py"
        )
        cfg = dict(config["detector"])
        cfg["model_source"] = str(base)
        cfg["attn_implementation"] = config["runtime"].get("attn_implementation", "sdpa")
        self.use_bf16 = bool(cfg.get("use_bf16", True))

        # Reuse the authors' model class, replacing only its redundant base-weight
        # initialization. Full detector weights are then loaded with strict=True.
        # This avoids downloading unrelated language-model weight shards.
        original_loader = model_module._load_visual_backbone

        def architecture_only(model_source: str, dtype: Any, attention: str) -> Any:
            base_config = AutoConfig.from_pretrained(model_source, local_files_only=True)
            return Qwen2_5_VisionTransformerPretrainedModel._from_config(
                base_config.vision_config, dtype=dtype, attn_implementation=attention
            )

        model_module._load_visual_backbone = architecture_only
        try:
            self.model = model_module.Qwen2_5_ViT(**cfg)
        finally:
            model_module._load_visual_backbone = original_loader
        self.model.load_state_dict(state, strict=True)
        del payload, state
        self.model.to(self.device).eval()
        self.dataset = loader_module.Dataset_Qwen25ViT(
            cfg, df=pd.DataFrame(columns=["content_path", "label"]), phase="test"
        )
        # Sampling is done below using the upstream indices; never sample twice.
        self.dataset.processor.do_sample_frames = False
        torch.cuda.synchronize(self.device)
        versions = {}
        for package in ("torch", "torchvision", "transformers", "peft", "decord"):
            versions[package] = importlib.metadata.version(package)
        self.provenance = {
            "upstream_repository": config["upstream"]["repository"],
            "upstream_revision": revision,
            "checkpoint_path": str(checkpoint),
            **checkpoint_info,
            "base_model": config["base_model"]["repo_id"],
            "base_revision": config["base_model"]["revision"],
            "base_config_sha256": sha256_file(base / "config.json"),
            "base_initialization": "architecture_only_then_full_detector_checkpoint_strict",
            "model_kind": "vision_encoder_and_binary_head_no_language_decoder",
            "attention": cfg["attn_implementation"],
            "sampling": {
                key: cfg[key]
                for key in ("min_pixels", "max_pixels", "select_frame_nums", "temporal_pad", "frame_strategy", "fps")
            },
            "score_definition": "sigmoid(single_binary_logit); higher means AI-generated",
            "threshold": self.threshold,
            "gpu": torch.cuda.get_device_name(self.device),
            "versions": versions,
            "license_status": config.get("license_status"),
            "initialization_seconds": time.perf_counter() - started,
        }

    def _decode(self, video: Path) -> tuple[list[Any], dict[str, Any]]:
        import decord
        from PIL import Image

        if not video.is_file():
            raise FileNotFoundError(video)
        decord.bridge.set_bridge("native")
        reader = decord.VideoReader(str(video), ctx=decord.cpu(0), num_threads=1)
        total = len(reader)
        fps = float(reader.get_avg_fps())
        if total < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video metadata: total_frames={total}, fps={fps}")
        indices = self.dataset._compute_video_sample_indices(total, fps)
        if len(indices) == 0:
            raise ValueError("No video frames selected")
        array = reader.get_batch(indices).asnumpy()
        frames = [Image.fromarray(frame).convert("RGB") for frame in array]
        return frames, {
            "total_frames": total,
            "source_fps": fps,
            "selected_frame_indices": [int(index) for index in indices],
            "selected_timestamps_s": [float(index / fps) for index in indices],
            "frames_used": len(frames),
        }

    def predict_frames(
        self, item: dict[str, Any], frames: list[Any], video_metadata: dict[str, Any]
    ) -> dict[str, Any]:
        """Score caller-selected decoded frames with the unchanged visual forward.

        The caller owns frame selection and decoding. No additional temporal
        sampling is performed; the normal processor's spatial processing and
        temporal patch padding still apply.
        """
        return self.predict(item, decoded_frames=frames, video_metadata=video_metadata)

    def predict(
        self, item: dict[str, Any], *, decoded_frames: list[Any] | None = None,
        video_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        torch = self.torch
        result = {
            "sample_id": item["sample_id"],
            "dataset": item["dataset"],
            "path": item["path"],
            "true_label": item["label"],
            "model_id": self.model_id,
            "score_fake": None,
            "label": None,
            "pred_label": None,
            "latency_s": None,
            "error": None,
            "provenance": self.provenance,
        }
        if decoded_frames is not None:
            result["provenance"] = dict(self.provenance, sampling_override={
                "mode": "caller_selected_decoded_frames",
                "processor_resamples_frames": False,
            })
        started = time.perf_counter()
        try:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            if decoded_frames is None:
                frames, metadata = self._decode(Path(item["path"]))
            else:
                frames, metadata = decoded_frames, dict(video_metadata or {})
                if not frames:
                    raise ValueError("Caller-selected frame batch is empty")
                indices = metadata.get("selected_frame_indices")
                if not isinstance(indices, list) or len(indices) != len(frames):
                    raise ValueError("Caller must provide one original frame index per decoded frame")
            # The label placeholders never enter the forward pass or prompt.
            batch = self.dataset.collate_fn([
                (frames, torch.zeros(1), torch.tensor(0.0), item["path"])
            ])
            batch = {
                key: value.to(self.device, non_blocking=True)
                for key, value in batch.items()
                if key in ("pixel_values", "image_grid_hws")
            }
            with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16
            ):
                output = self.model(**batch)
                score = float(torch.sigmoid(output["cls"].float()).reshape(-1)[0].item())
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise RuntimeError(f"Non-finite or invalid detector score: {score}")
            torch.cuda.synchronize(self.device)
            predicted = int(score >= self.threshold)
            result.update(
                score_fake=score, label=predicted, pred_label=predicted,
                video_metadata=metadata,
                peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(self.device),
            )
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            torch.cuda.empty_cache()
        result["latency_s"] = time.perf_counter() - started
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/models/native_scale.yaml"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", help="Override runtime.device, e.g. cuda:0")
    parser.add_argument("--validate-only", action="store_true", help="Validate manifest/config without loading GPU dependencies")
    args = parser.parse_args()
    import yaml

    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if args.device:
        config.setdefault("runtime", {})["device"] = args.device
    items = read_manifest(args.manifest.resolve(), args.data_root)
    if args.validate_only:
        print(json.dumps({
            "model_id": config["model_id"], "samples": len(items),
            "real": sum(item["label"] == 0 for item in items),
            "ai": sum(item["label"] == 1 for item in items),
            "missing_files": [item["path"] for item in items if not Path(item["path"]).is_file()],
            "gpu_loaded": False,
        }, ensure_ascii=False))
        return 0
    if args.output is None:
        parser.error("--output is required for inference")
    if args.output.exists():
        parser.error("Output already exists; choose a new run path to preserve results")
    detector = NativeScaleDetector(config, args.project_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with args.output.open("x", encoding="utf-8") as stream:
        for item in items:
            result = detector.predict(item)
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            failures += result["error"] is not None
            print(json.dumps({key: result[key] for key in ("sample_id", "score_fake", "pred_label", "latency_s", "error")}, ensure_ascii=False), flush=True)
    print(json.dumps({"output": str(args.output), "samples": len(items), "failures": failures}))
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
