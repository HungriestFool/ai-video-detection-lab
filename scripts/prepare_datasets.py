#!/usr/bin/env python3
"""Prepare pinned, labelled AI-video datasets with reproducible smoke samples.

Standard-library-only downloader. See docs/datasets.md for data limitations.
It never interprets downloaded code or deserializes pickle objects.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import http.client
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib


SPECS = {
    "genbuster-mini": {
        "repo": "l8cv/GenBuster-200K-mini",
        "revision": "58af00f022d8272f42de3be912e9a905bf6087d2",
        "archive": "GenBuster-200K-mini.zip",
        "size": 5458325142,
        "sha256": "332a012eac1c0207378714d639391f991a9a200108d9c3c8f9f493a1e4c81c20",
        "license": "MIT (dataset card); upstream media rights remain applicable",
        "counts": {0: 4800, 1: 5000},
    },
    "vif-cot": {
        "repo": "JoeLeelyf/ViF-CoT-4K",
        "revision": "c9e9b30e47e216f72c50664c43750674a79c0ded",
        "archive": "source_videos.zip",
        "size": 1294907616,
        "sha256": "6f47fc9935c6545c7c237a6d15ef8c0e7e26a6826160bb54a6f2f5e83d2c6fae",
        "license": "CC BY 4.0 per Skyra repository, plus source-dataset terms",
        "counts": {0: 3502, 1: 3502},
    },
    "filmbench": {
        "repo": "skylenage/FilmBench",
        "revision": "1ac4811a5553935c8c4ac56a55ecb2e3c9ee99b8",
        "metadata": "filmbench_videos.csv",
        "metadata_size": 12978024,
        "metadata_sha256": "6a474f3082ef503709af1d7e9b7336936d46a58a2fac28b05efcb6be5f577ce5",
        "license": "Apache-2.0 (dataset card); upstream reference-media rights remain applicable",
    },
}
DEFAULT_FILM_MODELS = ("Seedance 2.0", "Kling V3")
FILMBENCH_SMOKE_CATALOG_SHA256 = "ed61b75b03167f7743c40379377b0aaac376e62d5cd4a2aab17b8b144c4163f4"
CHUNK = 4 * 1024 * 1024
OFFICIAL_HF_ENDPOINT = "https://huggingface.co"


def validate_hf_endpoint(value):
    if value not in ("https://huggingface.co", "https://hf-mirror.com"):
        raise ValueError("HF endpoint must be exactly https://huggingface.co or https://hf-mirror.com; no credentials, port, query or path")
    return value


def log(message):
    print(message, file=sys.stderr, flush=True)


def url_for(spec, relative, endpoint=OFFICIAL_HF_ENDPOINT):
    safe_member(relative)
    validate_hf_endpoint(endpoint)
    return "{}/datasets/{}/resolve/{}/{}".format(
        endpoint, spec["repo"], spec["revision"], urllib.parse.quote(relative, safe="/"))


def request(url, headers=None):
    return urllib.request.Request(url, headers={
        "User-Agent": "ai-video-detection-lab/1.0",
        "Accept-Encoding": "identity", **(headers or {})})


def fetch_bytes(url, max_bytes=32 * 1024 * 1024):
    with urllib.request.urlopen(request(url), timeout=60) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Metadata exceeds its configured size limit")
    return data


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_file(path, size=None, sha256=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    return sha256 is None or sha256_file(path) == sha256


def download_file(url, destination, *, size=None, sha256=None, attempts=4):
    """Resume a .part file, validate length and optional publisher SHA256."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if verified_file(destination, size, sha256):
        return destination
    if destination.exists():
        raise ValueError(f"Existing destination failed verification: {destination}")
    part = destination.with_name(destination.name + ".part")
    if part.is_symlink():
        raise ValueError("Refusing to write through a partial-file symlink")
    for attempt in range(attempts):
        offset = part.stat().st_size if part.exists() else 0
        if size is not None and offset > size:
            raise ValueError(f"Partial file is longer than the source: {part}")
        if size is not None and offset == size:
            if verified_file(part, size, sha256):
                part.replace(destination)
                return destination
            raise ValueError(f"Completed partial file has the wrong SHA256: {part}")
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with urllib.request.urlopen(request(url, headers), timeout=60) as response:
                if offset and response.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)",
                                         response.headers.get("Content-Range", ""))
                    if not match or int(match.group(1)) != offset:
                        raise ValueError("Server returned a different byte range")
                elif offset and response.status == 200:
                    # The server ignored Range. Restart rather than append corruption.
                    offset = 0
                elif response.status not in (200, 206):
                    raise ValueError(f"Unexpected download status: {response.status}")
                mode = "ab" if offset else "wb"
                last_report = time.monotonic()
                with part.open(mode) as stream:
                    while True:
                        chunk = response.read(CHUNK)
                        if not chunk:
                            break
                        stream.write(chunk)
                        offset += len(chunk)
                        if size is not None and offset > size:
                            raise ValueError("Download exceeds the publisher's byte size")
                        if time.monotonic() - last_report > 15:
                            log(f"{destination.name}: {offset / 1e9:.3f} GB")
                            last_report = time.monotonic()
            if size is not None and offset != size:
                raise OSError(f"Incomplete download: {offset}/{size} bytes")
            if sha256 is not None and sha256_file(part) != sha256:
                raise ValueError(f"SHA256 mismatch: {part}; retained for inspection")
            part.replace(destination)
            return destination
        except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
            if attempt + 1 == attempts:
                raise
            log(f"Download interrupted ({type(exc).__name__}), resuming attempt {attempt + 2}")
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError("Unreachable download state")


class HTTPRangeFile(io.RawIOBase):
    """Seekable bounded reader for ZIP central directories and selected members."""
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0
        self.cache = collections.OrderedDict()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def read(self, amount=-1):
        amount = self.size - self.position if amount < 0 else min(amount, self.size - self.position)
        if amount <= 0:
            return b""
        if amount > 256 * 1024 * 1024:
            raise ValueError("Single remote ZIP read exceeds 256 MiB; use full mode")
        start, end = self.position, self.position + amount - 1
        key = (start, end)
        if key in self.cache:
            data = self.cache[key]
        else:
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(request(self.url, {"Range": f"bytes={start}-{end}"}), timeout=60) as response:
                        expected = f"bytes {start}-{end}/{self.size}"
                        if response.status != 206 or response.headers.get("Content-Range") != expected:
                            raise ValueError(f"Server did not honor exact Range {start}-{end}")
                        data = response.read(amount + 1)
                    if len(data) != amount:
                        raise OSError("Incomplete HTTP range")
                    break
                except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
                    if attempt == 3:
                        raise
                    log(f"Range interrupted ({type(exc).__name__}), retrying attempt {attempt + 2}")
                    time.sleep(2 ** attempt)
            if amount <= 8 * 1024 * 1024:
                self.cache[key] = data
                while len(self.cache) > 8:
                    self.cache.popitem(last=False)
        self.position += len(data)
        return data


def safe_member(member):
    """Reject zip-slip paths, Windows paths and path aliases before writing."""
    if not member or "\\" in member or "\x00" in member:
        raise ValueError(f"Unsafe archive path: {member!r}")
    path = PurePosixPath(member)
    if path.is_absolute() or ".." in path.parts or any(":" in part for part in path.parts):
        raise ValueError(f"Unsafe archive path: {member!r}")
    return path


def safe_target(root, member):
    root = Path(root).resolve()
    target = root.joinpath(*safe_member(member).parts)
    if not target.resolve().is_relative_to(root):
        raise ValueError("Archive destination escapes its root")
    relative = target.relative_to(root)
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"Refusing existing symlink: {cursor}")
    return target


def extract_member(archive, info, root):
    if stat.S_ISLNK(info.external_attr >> 16):
        raise ValueError(f"Symlink in archive: {info.filename}")
    destination = safe_target(root, info.filename)
    if info.is_dir():
        destination.mkdir(parents=True, exist_ok=True)
        return None
    if info.file_size > 8 * 1024 ** 3:
        raise ValueError("Unexpected member larger than 8 GiB")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # CRC checks avoid silently keeping an incomplete previous extraction.
    if destination.is_file() and destination.stat().st_size == info.file_size:
        crc = 0
        with destination.open("rb") as stream:
            for chunk in iter(lambda: stream.read(CHUNK), b""):
                crc = zlib.crc32(chunk, crc)
        if crc & 0xFFFFFFFF == info.CRC:
            return destination
        raise ValueError(f"Existing extracted file failed CRC: {destination}")
    partial = destination.with_name(destination.name + ".extracting")
    if partial.is_symlink():
        raise ValueError("Refusing extraction through a symlink")
    with archive.open(info) as source, partial.open("wb") as target:
        shutil.copyfileobj(source, target, CHUNK)
    if partial.stat().st_size != info.file_size:
        raise ValueError("Extracted length differs from ZIP index")
    partial.replace(destination)
    return destination


def rank(seed, value):
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def source_from_video_id(video_id):
    """Panda clips and Kinetics segments encode the 11-character YouTube ID."""
    if re.fullmatch(r"[A-Za-z0-9_-]{11}(?:-\d+|_\d+_\d+)?", video_id):
        return "youtube:" + video_id[:11]
    raise ValueError(f"Unrecognised ViF source ID; inspect before splitting: {video_id}")


def base_record(dataset, member, label, generator, root, source_group, basis):
    return {
        "sample_id": dataset + ":" + hashlib.sha256(member.encode()).hexdigest()[:20],
        "path": str(safe_target(root, member)),
        "label": label,
        "dataset": dataset,
        "generator": generator,
        "source_group": source_group,
        "source_group_basis": basis,
        "split": None,
        "sha256": None,
        "available": False,
        "archive_member": member,
        "source_revision": SPECS[dataset]["revision"],
    }


def index_genbuster(names, root):
    records = []
    for member in names:
        if not member.endswith(".mp4"):
            continue
        parts = safe_member(member).parts
        if parts[:2] == ("train", "real") and len(parts) == 3:
            label, generator = 0, "real"
        elif parts[:2] == ("train", "fake") and len(parts) == 4:
            label, generator = 1, parts[2]
        else:
            raise ValueError(f"Unexpected GenBuster member: {member}")
        opaque_id = PurePosixPath(member).stem
        records.append(base_record("genbuster-mini", member, label, generator, root,
                                   "genbuster-opaque:" + opaque_id,
                                   "opaque_filename_no_original_source_mapping"))
    return records


def index_vif(metadata, names, root):
    if not isinstance(metadata, list):
        raise ValueError("ViF normalized.json must contain a list")
    available = set(names)
    records = []
    for item in metadata:
        group = source_from_video_id(item["video_id"])
        for label, field in ((0, "video_path"), (1, "aigc_video_path")):
            member = item[field]
            if member not in available:
                raise ValueError(f"ViF metadata points to a missing member: {member}")
            row = base_record("vif-cot", member, label, item["aigc_model"] if label else "real", root,
                              group, "normalized_video_id_original_youtube_source")
            row["pair_id"] = item["video_id"]
            records.append(row)
    if len({r["archive_member"] for r in records}) != len(records):
        raise ValueError("Duplicate ViF metadata member")
    return records


def balanced_smoke(records, seed=2026):
    """Five real and five fake, with paired ViF samples and diverse generators."""
    if records and records[0]["dataset"] == "vif-cot":
        pairs = collections.defaultdict(dict)
        for row in records:
            pairs[row["pair_id"]][row["label"]] = row
        candidates = [p for p in pairs.values() if set(p) == {0, 1}]
        by_generator = collections.defaultdict(list)
        for pair in candidates:
            by_generator[pair[1]["generator"]].append(pair)
        generators = sorted(by_generator, key=lambda g: rank(seed, g))
        for group in by_generator.values():
            group.sort(key=lambda p: rank(seed, p[1]["sample_id"]))
        chosen, sources = [], set()
        while len(chosen) < 10:
            progress = False
            for generator in generators:
                candidates = by_generator[generator]
                while candidates and candidates[0][1]["source_group"] in sources:
                    candidates.pop(0)
                if not candidates:
                    continue
                pair = candidates.pop(0)
                sources.add(pair[1]["source_group"])
                chosen.extend((pair[0], pair[1]))
                progress = True
                if len(chosen) == 10:
                    break
            if not progress:
                raise ValueError("Not enough independent real/fake pairs")
        return chosen
    real = sorted((r for r in records if r["label"] == 0), key=lambda r: rank(seed, r["sample_id"]))
    by_generator = collections.defaultdict(list)
    for row in records:
        if row["label"] == 1:
            by_generator[row["generator"]].append(row)
    for group in by_generator.values():
        group.sort(key=lambda r: rank(seed, r["sample_id"]))
    generators = sorted(by_generator, key=lambda g: rank(seed, g))
    fake = []
    while len(fake) < 5:
        progress = False
        for generator in generators:
            if by_generator[generator]:
                fake.append(by_generator[generator].pop(0))
                progress = True
                if len(fake) == 5:
                    break
        if not progress:
            raise ValueError("Not enough fake samples")
    if len(real) < 5:
        raise ValueError("Not enough real samples")
    return real[:5] + fake


def assign_splits(records, smoke, seed=2026):
    reserved = {row["source_group"] for row in smoke}
    for row in records:
        group = row["source_group"]
        value = int(rank(seed, group)[:16], 16) / 2 ** 64
        row["split"] = "test" if group in reserved else "train" if value < .8 else "validation" if value < .9 else "test"


def assert_group_disjoint(records):
    observed, duplicate_bytes = {}, {}
    for row in records:
        key, split = row["source_group"], row["split"]
        if key in observed and observed[key] != split:
            raise ValueError(f"Source group leaks across splits: {key}")
        observed[key] = split
        digest = row.get("sha256")
        if digest:
            if digest in duplicate_bytes and duplicate_bytes[digest] != split:
                raise ValueError(f"Identical bytes cross splits: {row['sample_id']}")
            duplicate_bytes[digest] = split


def coalesce_identical_content(records):
    """Keep exact duplicate groups together, including transitive source groups."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    by_sha, labels = {}, {}
    for row in records:
        group, digest = row["source_group"], row.get("sha256")
        find(group)
        if not digest:
            continue
        if digest in labels and labels[digest] != row["label"]:
            raise ValueError("Identical video bytes have contradictory real/fake labels")
        labels[digest] = row["label"]
        if digest in by_sha:
            a, b = find(group), find(by_sha[digest])
            parent[max(a, b)] = min(a, b)
        by_sha[digest] = group
    for row in records:
        row["source_group"] = find(row["source_group"])


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def save_manifests(root, dataset, records, smoke, mode, metadata_provenance=None):
    folder = root / "manifests" / dataset
    assert_group_disjoint(records)
    write_jsonl(folder / "all.jsonl", records)
    for split in ("train", "validation", "test", "external_test"):
        subset = [r for r in records if r["split"] == split]
        if subset:
            write_jsonl(folder / f"{split}.jsonl", subset)
    write_jsonl(folder / ("smoke10.plan.jsonl" if mode == "plan" else "smoke10.jsonl"), smoke)
    summary = {
        "dataset": dataset, "mode": mode, "source": SPECS[dataset],
        "official_source_endpoint": OFFICIAL_HF_ENDPOINT,
        "download_endpoint": records[0].get("download_endpoint", OFFICIAL_HF_ENDPOINT) if records else OFFICIAL_HF_ENDPOINT,
        "download_endpoint_semantics": "configured public transport; previously verified local files may be reused",
        "labels": dict(collections.Counter(r["label"] for r in records)),
        "splits": dict(collections.Counter(r["split"] for r in records)),
        "downloaded_videos": sum(r["available"] for r in records),
        "smoke_sample_ids": [r["sample_id"] for r in smoke],
        "metric_note": "AI recall only; no real negatives" if dataset == "filmbench" else "10-sample smoke check, not a reliable population accuracy estimate",
    }
    if metadata_provenance is not None:
        summary["file_metadata_provenance"] = metadata_provenance
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def prepare_archive(dataset, root, mode, seed, endpoint=OFFICIAL_HF_ENDPOINT):
    spec = SPECS[dataset]
    url = url_for(spec, spec["archive"], endpoint)
    extraction_root = root / "datasets" / dataset
    local_archive = root / "downloads" / spec["archive"]
    if mode == "full":
        log(f"Downloading and SHA256-checking {dataset}")
        download_file(url, local_archive, size=spec["size"], sha256=spec["sha256"])
        source = local_archive
    else:
        source = HTTPRangeFile(url, spec["size"])
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        for info in archive.infolist():
            safe_member(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Archive contains a symlink")
        if dataset == "genbuster-mini":
            records = index_genbuster(names, extraction_root)
        else:
            metadata = json.loads(archive.read("source_videos/normalized.json"))
            records = index_vif(metadata, names, extraction_root)
        counts = dict(collections.Counter(r["label"] for r in records))
        if counts != spec["counts"]:
            raise ValueError(f"Pinned dataset count mismatch: {dataset}, {counts}")
        for row in records:
            row["download_endpoint"] = endpoint
        smoke = balanced_smoke(records, seed)
        selected = records if mode == "full" else smoke if mode == "smoke" else []
        for index, row in enumerate(selected, 1):
            info = archive.getinfo(row["archive_member"])
            file_path = extract_member(archive, info, extraction_root)
            row["sha256"] = sha256_file(file_path)
            row["size_bytes"] = info.file_size
            row["zip_crc32"] = f"{info.CRC:08x}"
            row["available"] = True
            if index % 500 == 0 or index == len(selected):
                log(f"{dataset}: verified {index}/{len(selected)} videos")
    coalesce_identical_content(records)
    assign_splits(records, smoke, seed)
    summary = save_manifests(root, dataset, records, smoke, mode)
    return smoke, summary


def film_rows(csv_bytes, root):
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig")))
    required = {"uid", "task", "model", "movie_type", "movie_name", "zh_prompt", "video_path"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"Unexpected FilmBench CSV fields: {reader.fieldnames}")
    rows = []
    for item in reader:
        member = item["video_path"]
        if not member.startswith("video/") or not member.endswith(".mp4"):
            raise ValueError(f"Unexpected FilmBench video path: {member}")
        movie = item["movie_name"].strip()
        group_key = movie if movie and movie != "#N/A" else item["uid"]
        row = base_record("filmbench", member, 1, item["model"], root,
                          "filmbench-movie:" + hashlib.sha256(group_key.encode()).hexdigest()[:20],
                          "reference_movie_conservative_group_plus_prompt_id")
        row.update({"prompt_group": "filmbench-prompt:" + item["uid"],
                    "prompt_id": item["uid"], "task": item["task"],
                    "movie_type": item["movie_type"], "reference_movie": movie,
                    "prompt_zh": item["zh_prompt"], "split": "external_test"})
        rows.append(row)
    if len({r["archive_member"] for r in rows}) != len(rows):
        raise ValueError("Duplicate FilmBench video path")
    return rows


def select_film_smoke(records, seed=2026, models=DEFAULT_FILM_MODELS):
    """Five distinct movie/prompt groups, each generated by two fixed engines."""
    if len(models) != 2 or len(set(models)) != 2:
        raise ValueError("Film smoke selection requires two different generators")
    prompts = collections.defaultdict(dict)
    for row in records:
        if row["movie_type"] != "华语剧情" or row["task"] != "t2v":
            continue
        if row["generator"] not in models or row["reference_movie"] in ("", "#N/A"):
            continue
        if re.search(r"动画|动漫|卡通|二次元|3D渲染|CGI|cartoon|animation", row["prompt_zh"], re.I):
            continue
        prompts[row["prompt_group"]][row["generator"]] = row
    complete = [p for p in prompts.values() if all(m in p for m in models)]
    complete.sort(key=lambda p: rank(seed, p[models[0]]["prompt_group"]))
    selected, movies = [], set()
    for prompt in complete:
        group = prompt[models[0]]["source_group"]
        if group in movies:
            continue
        movies.add(group)
        selected.extend(prompt[model] for model in models)
        if len(selected) == 10:
            return selected
    raise ValueError("Fewer than five suitable paired Chinese drama prompt groups")


def hf_file_metadata(spec, member):
    safe_member(member)
    # paths-info gives the immutable LFS SHA256 without downloading the video.
    url = f"https://huggingface.co/api/datasets/{spec['repo']}/paths-info/{spec['revision']}"
    payload = json.dumps({"paths": [member], "expand": False}).encode()
    req = urllib.request.Request(url, data=payload, method="POST", headers={
        "Content-Type": "application/json", "User-Agent": "ai-video-detection-lab/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        entries = json.load(response)
    if len(entries) != 1 or entries[0].get("path") != member:
        raise ValueError(f"Cannot resolve FilmBench file metadata: {member}")
    item = entries[0]
    digest = item.get("lfs", {}).get("oid")
    if not digest or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"No publisher SHA256 for FilmBench video: {member}")
    return int(item["size"]), digest


def load_filmbench_catalog(path, spec, required_members):
    """Use the reviewed official response offline; never derive hashes from a mirror."""
    path = Path(path).expanduser()
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("FilmBench catalog must be a regular JSON file no larger than 4 MiB")
    raw = path.read_bytes()
    catalog_sha256 = hashlib.sha256(raw).hexdigest()
    if catalog_sha256 != FILMBENCH_SMOKE_CATALOG_SHA256:
        raise ValueError("FilmBench catalog SHA256 differs from the reviewed official metadata catalog")
    catalog = json.loads(raw)
    source_url = f"https://huggingface.co/api/datasets/{spec['repo']}/paths-info/{spec['revision']}"
    if not isinstance(catalog, dict) or catalog.get("schema_version") != 1:
        raise ValueError("Unsupported FilmBench catalog schema")
    if catalog.get("repo") != spec["repo"] or catalog.get("revision") != spec["revision"]:
        raise ValueError("FilmBench catalog repo/revision differs from the pinned release")
    if catalog.get("source_url") != source_url or catalog.get("csv_sha256") != spec["metadata_sha256"]:
        raise ValueError("FilmBench catalog does not identify the pinned official metadata source")
    if not isinstance(catalog.get("fetched_at"), str) or not catalog["fetched_at"]:
        raise ValueError("FilmBench catalog has no official retrieval time")
    files = catalog.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("FilmBench catalog has no file entries")
    entries = {}
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError("FilmBench catalog contains an invalid file entry")
        member = item["path"]
        normalized = safe_member(member).as_posix()
        if member != normalized or not member.startswith("video/") or not member.endswith(".mp4"):
            raise ValueError(f"Invalid FilmBench catalog video path: {member!r}")
        size, digest = item.get("size_bytes"), item.get("sha256")
        if type(size) is not int or size <= 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid FilmBench catalog size/SHA256: {member}")
        if member in entries:
            raise ValueError(f"Duplicate FilmBench catalog path: {member}")
        entries[member] = (size, digest)
    missing = set(required_members) - entries.keys()
    if missing:
        raise ValueError(f"FilmBench catalog is missing {len(missing)} selected files; it cannot serve this seed or --full-filmbench selection")
    provenance = {"kind": "reviewed_official_catalog", "catalog_path": str(path.resolve()),
                  "catalog_sha256": catalog_sha256, "source_url": source_url,
                  "repo": spec["repo"], "revision": spec["revision"],
                  "fetched_at": catalog["fetched_at"], "catalog_file_count": len(entries)}
    return entries, provenance


def prepare_filmbench(root, mode, seed, full=False, endpoint=OFFICIAL_HF_ENDPOINT, catalog=None):
    spec = SPECS["filmbench"]
    metadata_path = root / "metadata" / "filmbench_videos.csv"
    download_file(url_for(spec, spec["metadata"], endpoint), metadata_path,
                  size=spec["metadata_size"], sha256=spec["metadata_sha256"])
    records = film_rows(metadata_path.read_bytes(), root / "datasets" / "filmbench")
    if len(records) != 9213:
        raise ValueError(f"Pinned FilmBench count mismatch: {len(records)}")
    for row in records:
        row["download_endpoint"] = endpoint
    smoke = select_film_smoke(records, seed)
    chosen = records if full else smoke
    metadata, provenance = None, None
    if catalog is not None:
        metadata, provenance = load_filmbench_catalog(catalog, spec, [row["archive_member"] for row in chosen])
        for row in chosen:
            row["metadata_catalog_sha256"] = provenance["catalog_sha256"]
    if mode != "plan":
        for index, row in enumerate(chosen, 1):
            size, digest = metadata[row["archive_member"]] if metadata is not None else hf_file_metadata(spec, row["archive_member"])
            download_file(url_for(spec, row["archive_member"], endpoint), row["path"], size=size, sha256=digest)
            row.update({"sha256": digest, "size_bytes": size, "available": True})
            log(f"filmbench: verified {index}/{len(chosen)} videos")
    summary = save_manifests(root, "filmbench", records, smoke, mode, metadata_provenance=provenance)
    return smoke, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Persistent data directory, e.g. /mnt/ai-video-data")
    parser.add_argument("--datasets", nargs="+", choices=list(SPECS), default=list(SPECS))
    parser.add_argument("--mode", choices=("plan", "smoke", "full"), default="full",
                        help="plan: metadata only; smoke: selected 30 videos; full: full two mixed sets and 10 FilmBench videos")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--hf-endpoint", type=validate_hf_endpoint,
                        default=os.environ.get("AIV_HF_ENDPOINT", OFFICIAL_HF_ENDPOINT),
                        help="Public resolve downloads only: official HF or hf-mirror.com. Metadata/SHA provenance stays official.")
    parser.add_argument("--full-filmbench", action="store_true", help="Explicitly download all 9,213 FilmBench videos (~144 GB)")
    parser.add_argument("--filmbench-catalog", type=Path,
                        help="Explicit reviewed official FilmBench file-metadata JSON; defaults to the live official paths-info API")
    args = parser.parse_args()
    if args.filmbench_catalog is not None and "filmbench" not in args.datasets:
        parser.error("--filmbench-catalog requires filmbench in --datasets")
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    all_smoke, summaries = [], []
    for dataset in args.datasets:
        log(f"Preparing {dataset}, mode={args.mode}, revision={SPECS[dataset]['revision']}")
        if dataset == "filmbench":
            smoke, summary = prepare_filmbench(root, args.mode, args.seed, args.full_filmbench,
                                              args.hf_endpoint, args.filmbench_catalog)
        else:
            smoke, summary = prepare_archive(dataset, root, args.mode, args.seed, args.hf_endpoint)
        all_smoke.extend(smoke)
        summaries.append(summary)
    name = "smoke.plan.jsonl" if args.mode == "plan" else "smoke.jsonl"
    write_jsonl(root / "manifests" / name, all_smoke)
    print(json.dumps({"root": str(root), "manifest": str(root / "manifests" / name),
                      "mode": args.mode, "datasets": summaries}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
