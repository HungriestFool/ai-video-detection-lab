# Datasets and the first 30-video baseline

This project predicts whether a video was AI-generated. Labels are 0 for real footage and 1 for AI-generated footage. The first experiment uses the exact same ten videos per dataset for both model families. It is a deployment and failure-case check, not a publication-quality estimate of accuracy.

## Selected releases

| Dataset | Pinned source | Video count | Download |
| --- | --- | --- | --- |
| GenBuster-200K-mini | l8cv/GenBuster-200K-mini, revision 58af00f022d8272f42de3be912e9a905bf6087d2 | 4,800 real + 5,000 generated | 5.46 GB ZIP |
| ViF-CoT-4K source videos | JoeLeelyf/ViF-CoT-4K, revision c9e9b30e47e216f72c50664c43750674a79c0ded | 3,502 real + 3,502 generated | 1.29 GB ZIP |
| FilmBench | skylenage/FilmBench, revision 1ac4811a5553935c8c4ac56a55ecb2e3c9ee99b8 | Entire collection 9,213 generated videos; first experiment 10 | Ten MP4 files plus the 13 MB metadata CSV |

The two ZIP sizes, publisher SHA256 values and actual central-directory entries were checked on 2026-12-09. The program fixes revisions, asserts the expected mixed-dataset counts, verifies full archive SHA256 values, checks extracted ZIP CRCs, and records a SHA256 for every downloaded video. It never loads executable code from a dataset.

### Official sources

- GenBuster-mini data and files: https://huggingface.co/datasets/l8cv/GenBuster-200K-mini
- Training versus evaluation data in the original project: https://github.com/l8cv/BusterX
- ViF source videos: https://huggingface.co/datasets/JoeLeelyf/ViF-CoT-4K/tree/main
- ViF training use and license: https://github.com/JoeLeelyf/Skyra
- FilmBench data and metadata: https://huggingface.co/datasets/skylenage/FilmBench

GenBuster-mini's data card states MIT. Skyra declares CC BY 4.0 for ViF-CoT-4K and requires adherence to Kinetics, Panda-70M and other source-dataset terms. FilmBench's card states Apache-2.0. These tags do not replace the rights attached to upstream real footage or film references. No raw data or third-party model files belong in this project's Git repository.

## Run the preparation

Python 3.10 or newer is sufficient for this script. It requires no Hugging Face token and no additional Python packages. Use a persistent directory on the GPU instance.

Inspect metadata and lock the sample list without downloading videos:

    python scripts/prepare_datasets.py --root /mnt/ai-video-data --mode plan

Download only the 30 baseline videos using ZIP byte ranges and FilmBench file URLs:

    python scripts/prepare_datasets.py --root /mnt/ai-video-data --mode smoke

Prepare the two complete mixed datasets for later fine-tuning, plus the same ten FilmBench videos:

    python scripts/prepare_datasets.py --root /mnt/ai-video-data --mode full

The first two source ZIP files total about 6.75 GB. Retaining both the ZIP archives and extracted MP4s requires roughly twice that amount, plus metadata and FilmBench clips. Models, environments, training caches, checkpoints and optical flow are additional storage. Avoid expanding every video to PNG frames without measuring the disk cost.

To prepare just one dataset:

    python scripts/prepare_datasets.py --root /mnt/ai-video-data --datasets vif-cot --mode full

The program never downloads all 144 GB of FilmBench implicitly. That requires an explicit flag:

    python scripts/prepare_datasets.py --root /mnt/ai-video-data --datasets filmbench --mode full --full-filmbench

Downloads resume from .part files after interruption. A server that ignores a resume request causes a restart of that partial download, not concatenation of incompatible bytes. An existing complete file with an incorrect checksum produces an error for inspection rather than being silently overwritten.

### FilmBench when the GPU host cannot reach the official metadata API

The optional `--filmbench-catalog` uses the bundled, reviewed official file metadata instead of making one `paths-info` request per video:

```bash
python scripts/prepare_datasets.py \
  --root /mnt/ai-video-data --datasets filmbench --mode smoke \
  --hf-endpoint https://hf-mirror.com \
  --filmbench-catalog configs/filmbench-smoke10.catalog.json
```

On 2026-12-09, one credential-free request to the [official pinned paths-info API](https://huggingface.co/api/datasets/skylenage/FilmBench/paths-info/1ac4811a5553935c8c4ac56a55ecb2e3c9ee99b8) returned HTTP 200 and all ten selected paths with positive file sizes and valid LFS SHA256 values. The ten videos total **150,029,032 bytes**. This establishes their download metadata, not that the videos have been downloaded or decoded.

The committed catalog records the official source URL, repo, revision, retrieval time, original response SHA256 and each path, byte size and SHA256. Its complete file SHA256 is pinned in the preparation script:

```text
ed61b75b03167f7743c40379377b0aaac376e62d5cd4a2aab17b8b144c4163f4
```

The loader checks this hash, the fixed repo/revision and CSV identity, safe canonical video paths, unique entries, positive sizes, valid SHA256 values and coverage of every selected video. It records the catalog hash in the sample rows and the catalog provenance in `manifests/filmbench/summary.json`. It does not use metadata from the third-party download endpoint as its trust source. Each complete video still has to match its official size and SHA256 before `available=true` is recorded.

The bundled catalog covers the unchanged seed-2026 ten-video selection only. A different seed or `--full-filmbench` must have complete reviewed metadata; insufficient coverage produces an error before video downloads and does not fall back silently to the blocked API. Without `--filmbench-catalog`, the existing live official API behavior remains unchanged.

CSV download, its fixed full-file SHA256 and sample selection are unchanged. An already verified `metadata/filmbench_videos.csv` is reused; otherwise it is downloaded through the selected public endpoint. The catalog is not a replacement for that CSV. Plan mode still leaves video availability false and video SHA256 null, because no video bytes have been verified.

## Manifests

The ready-to-run combined baseline manifest is:

    /mnt/ai-video-data/manifests/smoke.jsonl

Per-dataset manifests are:

    /mnt/ai-video-data/manifests/genbuster-mini/smoke10.jsonl
    /mnt/ai-video-data/manifests/vif-cot/smoke10.jsonl
    /mnt/ai-video-data/manifests/filmbench/smoke10.jsonl

Each record contains sample_id, absolute path, label, dataset, generator, source_group, split and sha256. Additional fields preserve archive member, dataset revision, availability, pairing or movie/prompt metadata. Full runs also produce all.jsonl and train/validation/test.jsonl. FilmBench is kept in external_test.jsonl.

Plan mode creates .plan.jsonl manifests with available=false and sha256=null. Those manifests are for inspection, not model evaluation. Smoke mode records the full collection index but downloads only ten videos from each dataset, so most rows in all/train/validation/test manifests are unavailable until full mode completes. Downstream training must require available=true and a present file.

The configuration summary is in configs/datasets.yaml. The standard-library script uses a matching fixed release lock in SPECS. Changing dataset versions is an explicit code/config change and requires rechecking metadata and checksums.

## Reproducible samples and separation

- Seed is 2026. Selection uses SHA256-based ordering rather than OS directory order or Python's process-random hash.
- GenBuster-mini selects five real and five generated clips, with coverage of the four included generator families. Its opaque hash filenames do not provide a verified original-video mapping. source_group is therefore explicitly marked opaque_filename_no_original_source_mapping. Byte-identical duplicates are detected, but this release alone cannot establish semantic/source independence. Any later formal split requires better provenance metadata or independently sourced external testing.
- ViF uses normalized.json, which explicitly connects each original video to its generated counterpart. The script chooses five matched real/fake pairs from distinct original YouTube sources. It groups every cut and generated variant by the original 11-character YouTube ID, so paired or related clips cannot cross train/validation/test.
- Mixed-dataset splits use deterministic source-group hashing with approximate 80/10/10 proportions. Every source group included in smoke10 is reserved for the test split before fine-tuning. Splits are not exactly class-balanced and the actual counts are reported in summary.json.
- Full downloads merge byte-identical groups before splitting and fail on contradictory labels. This detects exact duplicates, not perceptually similar versions. A later combined multi-dataset training pool still needs cross-dataset provenance/near-duplicate checking.

All selection is performed without looking at model predictions. Both models must read the same locked manifest. Do not choose an easier set of ten after inspecting outcomes.

## FilmBench is an AI-only external check

The actual CSV fields are uid, task, model, movie_type, movie_name, reference_type, zh_prompt, video_path and image_path. The code consumes video_path directly instead of constructing guessed URLs.

The baseline filters task=t2v and movie_type=华语剧情, rejects animation keywords, selects five different reference-movie/prompt groups, and includes Seedance 2.0 plus Kling V3 for each prompt. The metadata filter is intended to select live-action-style Chinese drama content. A first visual decode should still confirm the generated clips fit that description.

Movie names describe source references for prompts; they do not mean the dataset contains original real movie videos. A Chinese narrative clip in FilmBench is also not necessarily a complete commercial short-drama episode. For later split design, the manifest preserves both prompt_group and the more conservative reference-movie source_group.

All ten FilmBench labels are 1. Report AI-detection recall and missed detections on this set. It cannot measure real-video specificity, false-positive rate, AUROC or balanced accuracy by itself. The two mixed-dataset smoke sets each contain five real clips and five generated clips, but ten observations are too few for a stable model ranking.

## ViF count and generator details

The name ViF-CoT-4K refers to roughly 4,000 fine-grained annotated records, not to the number of MP4 files in source_videos.zip. The source package contains 7,004 videos with real/generated labels. Not every source video has a full artifact explanation and bounding-box annotation.

The checked archive contains seven configurations from Wan2.1/Wan2.2, HunyuanVideo and CogVideoX1.5. Although broader project text mentions Sora/Kling, this pinned source ZIP should not be described as containing those engines. The downloader uses the actual normalized.json model values.

## Local validation

    python -m unittest discover -s tests -p test_dataset_manifest.py

The tests exercise path traversal and symlink rejection, genuine normalized.json-style pairing, upstream-source split isolation, deterministic balanced sampling and FilmBench's two-engine/five-prompt selection. Live metadata checks are optional and separate from the unit test suite. GPU inference, video decode and training are not performed by this preparation script.
