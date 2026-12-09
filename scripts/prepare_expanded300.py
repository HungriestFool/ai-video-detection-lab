#!/usr/bin/env python3
"""Lock and download 300 videos without consulting model predictions.

Stdlib only. Build the small catalog where official HF metadata is reachable;
copy it and its SHA256 sidecar to the GPU, then use --mode download there.
No full dataset ZIP is downloaded. Failed samples are never replaced.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import sys
import zipfile
import zlib
import urllib.request

import prepare_datasets as d

SEED = 20261209
DATASETS = ("genbuster-mini", "vif-cot", "filmbench")
MODELS = ("Seedance 2.0", "Kling V3")
FILM_GENRES = ("华语剧情", "华语爱情", "华语家庭", "华语悬疑", "华语犯罪", "华语喜剧")
RELEASE_FIELDS = ("repo", "revision", "archive", "size", "sha256", "metadata", "metadata_size", "metadata_sha256")


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def releases():
    return {name: {k: v for k, v in d.SPECS[name].items() if k in RELEASE_FIELDS} for name in DATASETS}


def anchors_for(records, anchors):
    lookup = {r["sample_id"]: r for r in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate candidate sample ID")
    chosen = []
    for anchor in anchors:
        row = lookup.get(anchor["sample_id"])
        if row is None:
            raise ValueError("Previously locked sample missing from metadata: " + anchor["sample_id"])
        for key in ("archive_member", "dataset", "label", "source_group", "source_revision"):
            if row[key] != anchor[key]:
                raise ValueError("Anchor metadata changed: " + anchor["sample_id"] + ":" + key)
        row = dict(row)
        row["sha256"] = anchor["sha256"]
        row["preserved_from_smoke30"] = True
        chosen.append(row)
    return chosen


def choose_genbuster(records, anchors):
    chosen = anchors_for(records, anchors)
    for label in (0, 1):
        seen = {r["sample_id"] for r in chosen}
        digests = {PurePosixPath(r["archive_member"]).stem for r in chosen}
        groups = collections.defaultdict(list)
        for row in records:
            if row["label"] == label and row["sample_id"] not in seen:
                groups[row["generator"]].append(row)
        for rs in groups.values():
            rs.sort(key=lambda r: d.rank(SEED, r["sample_id"]))
        while sum(r["label"] == label for r in chosen) < 50:
            counts = collections.Counter(r["generator"] for r in chosen if r["label"] == label)
            available = [g for g, rs in groups.items() if rs]
            if not available:
                raise ValueError("Insufficient distinct GenBuster samples")
            generator = min(available, key=lambda g: (counts[g], d.rank(SEED, g)))
            row = groups[generator].pop(0)
            digest = PurePosixPath(row["archive_member"]).stem
            if digest in digests:
                continue
            digests.add(digest)
            chosen.append(dict(row))
    return chosen


def choose_vif(records, anchors):
    chosen = anchors_for(records, anchors)
    selected_sources = {r["source_group"] for r in chosen}
    pairs = collections.defaultdict(dict)
    for row in records:
        if row["label"] in pairs[row["pair_id"]]:
            raise ValueError("Duplicate ViF pair label")
        pairs[row["pair_id"]][row["label"]] = row
    candidates = [p for p in pairs.values() if set(p) == {0, 1}]
    while len(chosen) < 100:
        counts = collections.Counter(r["generator"] for r in chosen if r["label"] == 1)
        available = [p for p in candidates if p[1]["source_group"] not in selected_sources]
        if not available:
            raise ValueError("Fewer than 50 distinct paired ViF source groups")
        pair = min(available, key=lambda p: (counts[p[1]["generator"]], d.rank(SEED, p[1]["generator"]), d.rank(SEED, p[1]["sample_id"])))
        if pair[0]["source_group"] != pair[1]["source_group"]:
            raise ValueError("ViF pair source mismatch")
        selected_sources.add(pair[1]["source_group"])
        chosen.extend((dict(pair[0]), dict(pair[1])))
    return chosen


def choose_film(records, anchors):
    chosen = anchors_for(records, anchors)
    prompts = collections.defaultdict(dict)
    for row in records:
        if row["movie_type"] not in FILM_GENRES or row["task"] != "t2v" or row["generator"] not in MODELS:
            continue
        if row["reference_movie"] in ("", "#N/A") or re.search(r"动画|动漫|卡通|二次元|3D渲染|CGI|cartoon|animation", row["prompt_zh"], re.I):
            continue
        if row["generator"] in prompts[row["prompt_group"]]:
            raise ValueError("Duplicate FilmBench generator for prompt")
        prompts[row["prompt_group"]][row["generator"]] = row
    complete = [p for p in prompts.values() if set(p) == set(MODELS)]
    selected_prompts = {r["prompt_group"] for r in chosen}
    selected_movies = {r["source_group"] for r in chosen}
    for distinct_movies in (True, False):
        for pair in sorted(complete, key=lambda p: (FILM_GENRES.index(p[MODELS[0]]["movie_type"]), d.rank(SEED, p[MODELS[0]]["prompt_group"]))):
            first = pair[MODELS[0]]
            if first["prompt_group"] in selected_prompts or (distinct_movies and first["source_group"] in selected_movies):
                continue
            if len({r["source_group"] for r in pair.values()}) != 1:
                raise ValueError("FilmBench prompt pair has inconsistent movie sources")
            selected_prompts.add(first["prompt_group"])
            selected_movies.add(first["source_group"])
            chosen.extend(dict(pair[model]) for model in MODELS)
            if len(chosen) == 100:
                return chosen
    raise ValueError("Fewer than 50 suitable Chinese live-action narrative prompt pairs; selection will not be weakened silently")


def validate_selection(rows, anchor_ids):
    if len(rows) != 300 or len({r["sample_id"] for r in rows}) != 300:
        raise ValueError("Expected exactly 300 unique sample IDs")
    if not set(anchor_ids).issubset({r["sample_id"] for r in rows}):
        raise ValueError("Original smoke30 coverage changed")
    for name in DATASETS:
        rs = [r for r in rows if r["dataset"] == name]
        expected = {1: 100} if name == "filmbench" else {0: 50, 1: 50}
        if dict(collections.Counter(r["label"] for r in rs)) != expected:
            raise ValueError("Incorrect label balance: " + name)
        if any(r["source_revision"] != d.SPECS[name]["revision"] for r in rs):
            raise ValueError("Unpinned dataset revision")
        for row in rs:
            if d.safe_member(row["archive_member"]).as_posix() != row["archive_member"]:
                raise ValueError("Unsafe member alias")
        if name == "vif-cot":
            groups = collections.defaultdict(list)
            for r in rs:
                groups[r["source_group"]].append(r)
            if len(groups) != 50 or any(len(v) != 2 or {r["label"] for r in v} != {0, 1} or len({r["pair_id"] for r in v}) != 1 for v in groups.values()):
                raise ValueError("ViF must contain exactly 50 real/AI pairs with distinct source groups")
        if name == "filmbench":
            groups = collections.defaultdict(list)
            for r in rs:
                groups[r["prompt_group"]].append(r)
            if len(groups) != 50 or any(len(v) != 2 or {r["generator"] for r in v} != set(MODELS) for v in groups.values()):
                raise ValueError("FilmBench must contain exactly 50 two-generator prompt pairs")


def archive_metadata(name, cache, endpoint):
    path = cache / (name + ".metadata.json")
    if path.exists():
        return json.loads(path.read_text())
    spec = d.SPECS[name]
    with zipfile.ZipFile(d.HTTPRangeFile(d.url_for(spec, spec["archive"], endpoint), spec["size"])) as archive:
        value = {"dataset": name, "source_url": d.url_for(spec, spec["archive"], endpoint), "infos": [
            {key: getattr(info, key) for key in ("filename", "header_offset", "compress_size", "compress_type", "file_size", "CRC", "flag_bits", "external_attr")}
            for info in archive.infolist()]}
        if name == "vif-cot":
            raw = archive.read("source_videos/normalized.json")
            value.update(normalized=json.loads(raw), normalized_sha256=hashlib.sha256(raw).hexdigest())
    atomic_json(path, value)
    return value


def build_catalog(args):
    if not args.reuse_manifest:
        raise ValueError("Catalog building requires --reuse-manifest with the fixed original 30")
    anchors = load_rows(args.reuse_manifest)
    if len(anchors) != 30 or len({r["sample_id"] for r in anchors}) != 30:
        raise ValueError("Expected 30 distinct anchor rows")
    if dict(collections.Counter(r["dataset"] for r in anchors)) != {name: 10 for name in DATASETS}:
        raise ValueError("Expected ten anchors per dataset")
    cache = args.metadata_root or args.catalog.parent / "expanded300-metadata"
    cache.mkdir(parents=True, exist_ok=True)
    selected, metadata_sources = [], []
    for name in DATASETS[:2]:
        meta = archive_metadata(name, cache, args.hf_endpoint)
        infos = {i["filename"]: i for i in meta["infos"]}
        if len(infos) != len(meta["infos"]):
            raise ValueError("Duplicate ZIP member")
        for item in infos.values():
            d.safe_member(item["filename"])
            if stat.S_ISLNK(item["external_attr"] >> 16):
                raise ValueError("ZIP symlink rejected")
        records = d.index_genbuster(infos, Path("datasets") / name) if name == "genbuster-mini" else d.index_vif(meta["normalized"], infos, Path("datasets") / name)
        if dict(collections.Counter(r["label"] for r in records)) != d.SPECS[name]["counts"]:
            raise ValueError("Pinned full dataset count mismatch")
        choose = choose_genbuster if name == "genbuster-mini" else choose_vif
        rs = choose(records, [r for r in anchors if r["dataset"] == name])
        for row in rs:
            info = infos[row["archive_member"]]
            row.update(size_bytes=info["file_size"], zip_crc32=f"{info['CRC']:08x}", zip_info=info)
            if name == "genbuster-mini":
                digest = PurePosixPath(row["archive_member"]).stem
                if not re.fullmatch(r"[0-9a-f]{64}", digest) or row.get("sha256") not in (None, digest):
                    raise ValueError("GenBuster content-addressed filename differs from prior digest")
                row["sha256"] = digest
        selected.extend(rs)
        metadata_sources.append({"dataset": name, "source_url": meta["source_url"], "cached_metadata_sha256": d.sha256_file(cache / (name + ".metadata.json")), "archive_full_sha256_verified": False})
    spec = d.SPECS["filmbench"]
    csv_path = cache / spec["metadata"]
    d.download_file(d.url_for(spec, spec["metadata"], args.hf_endpoint), csv_path, size=spec["metadata_size"], sha256=spec["metadata_sha256"])
    records = d.film_rows(csv_path.read_bytes(), Path("datasets") / "filmbench")
    if len(records) != 9213:
        raise ValueError("Pinned FilmBench row count differs")
    film = choose_film(records, [r for r in anchors if r["dataset"] == "filmbench"])
    api = f"https://huggingface.co/api/datasets/{spec['repo']}/paths-info/{spec['revision']}"
    req = urllib.request.Request(api, data=json.dumps({"paths": [r["archive_member"] for r in film], "expand": False}).encode(), method="POST", headers={"Content-Type": "application/json", "User-Agent": "ai-video-detection-lab/expanded300"})
    with urllib.request.urlopen(req, timeout=60) as response:
        raw = response.read(2 * 1024 * 1024)
    entries = json.loads(raw)
    lookup = {r["path"]: r for r in entries}
    if len(entries) != 100 or set(lookup) != {r["archive_member"] for r in film}:
        raise ValueError("Official paths-info did not return all 100 selected FilmBench videos")
    for row in film:
        item = lookup[row["archive_member"]]
        digest = item.get("lfs", {}).get("oid")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or type(item.get("size")) is not int or item["size"] <= 0:
            raise ValueError("Missing official FilmBench size/SHA256")
        if row.get("sha256") not in (None, digest):
            raise ValueError("FilmBench anchor hash changed")
        row.update(sha256=digest, size_bytes=item["size"])
    metadata_sources.append({"dataset": "filmbench", "source_url": api, "fetched_at_utc": utcnow(), "response_sha256": hashlib.sha256(raw).hexdigest(), "csv_sha256": spec["metadata_sha256"], "official_sha_entries": 100})
    (cache / "filmbench-expanded100.official-response.json").write_bytes(raw)
    selected.extend(film)
    for row in selected:
        row.pop("path", None)
        if "prompt_zh" in row:
            row["prompt_zh_sha256"] = hashlib.sha256(row.pop("prompt_zh").encode()).hexdigest()
        row["available"] = False
        row["split"] = "external_test" if row["dataset"] == "filmbench" else "test"
    validate_selection(selected, [r["sample_id"] for r in anchors])
    catalog = {"schema_version": 1, "seed": SEED, "created_at_utc": utcnow(), "releases": releases(), "anchor_manifest_sha256": d.sha256_file(args.reuse_manifest), "anchor_sample_ids": [r["sample_id"] for r in anchors], "selection_rule": "Preserve original30; deterministic SHA256 seed ranking; diversify generators; ViF unique source pairs; Film 50 unique Chinese live-action narrative prompts with two fixed generators, genre priority then distinct movies first; never use predictions", "film_genre_priority": list(FILM_GENRES), "film_selected_genre_counts": dict(collections.Counter(r["movie_type"] for r in film)), "film_genre_note": "Pinned metadata contains only 22 suitable paired 华语剧情 prompts; other explicitly listed Chinese live-action narrative genres fill the 50-prompt target. Animation/scifi/fantasy categories are not included.", "source_metadata": metadata_sources, "rows": selected}
    atomic_json(args.catalog, catalog)
    digest = d.sha256_file(args.catalog)
    args.catalog.with_suffix(args.catalog.suffix + ".sha256").write_text(digest + "\n")
    return {"catalog": str(args.catalog), "sha256": digest, "samples": 300, "video_bytes": sum(r["size_bytes"] for r in selected), "film_movie_groups": len({r["source_group"] for r in film}), "metadata_only": True}


def load_catalog(path, expected_sha=None):
    raw = Path(path).read_bytes()
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("Oversized catalog")
    if expected_sha is None:
        expected_sha = Path(str(path) + ".sha256").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha) or hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Catalog SHA256 mismatch")
    value = json.loads(raw)
    if value.get("schema_version") != 1 or value.get("seed") != SEED or value.get("releases") != releases():
        raise ValueError("Catalog schema, seed or release pin differs")
    validate_selection(value["rows"], value["anchor_sample_ids"])
    return value, expected_sha


def verify_video(path, row):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != row["size_bytes"]:
        raise ValueError("Missing/unsafe/wrong-size video: " + str(path))
    digest, crc = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(data)
            crc = zlib.crc32(data, crc)
    actual = digest.hexdigest()
    if row.get("sha256") and actual != row["sha256"]:
        raise ValueError("Video SHA256 mismatch: " + row["sample_id"])
    if row.get("zip_crc32") and f"{crc & 0xffffffff:08x}" != row["zip_crc32"]:
        raise ValueError("ZIP member CRC32 mismatch: " + row["sample_id"])
    return actual


def extract_range(row, destination, endpoint):
    spec, info = d.SPECS[row["dataset"]], row["zip_info"]
    if info["flag_bits"] & 1 or info["compress_type"] not in (0, 8):
        raise ValueError("Encrypted or unsupported ZIP compression")
    remote = d.HTTPRangeFile(d.url_for(spec, spec["archive"], endpoint), spec["size"])
    remote.seek(info["header_offset"])
    header = remote.read(30)
    fields = struct.unpack("<IHHHHHIIIHH", header)
    signature, _, flags, method = fields[:4]
    filename_len, extra_len = fields[-2:]
    if signature != 0x04034B50 or flags & 1 or method != info["compress_type"]:
        raise ValueError("ZIP local header differs from pinned catalog")
    filename = remote.read(filename_len).decode("utf-8" if flags & 0x800 else "cp437")
    if filename != row["archive_member"]:
        raise ValueError("ZIP local member name differs")
    remote.seek(extra_len, 1)
    if remote.tell() + info["compress_size"] > spec["size"]:
        raise ValueError("ZIP member outside pinned archive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".expanded.part")
    if partial.is_symlink():
        raise ValueError("Unsafe partial-file symlink")
    decoder = zlib.decompressobj(-15) if method == 8 else None
    remaining, written = info["compress_size"], 0
    with partial.open("wb") as output:
        while remaining:
            data = remote.read(min(4 * 1024 * 1024, remaining))
            remaining -= len(data)
            if decoder:
                data = decoder.decompress(data, row["size_bytes"] - written + 1)
            written += len(data)
            if written > row["size_bytes"]:
                raise ValueError("Inflated ZIP member exceeds fixed size")
            output.write(data)
        if decoder:
            data = decoder.flush(row["size_bytes"] - written + 1)
            written += len(data)
            if written > row["size_bytes"] or not decoder.eof or decoder.unused_data:
                raise ValueError("Invalid deflate member boundary")
            output.write(data)
    verify_video(partial, row)
    partial.replace(destination)


def obtain(row, root, endpoint, catalog_sha):
    result = dict(row)
    destination = d.safe_target(root / "datasets" / row["dataset"], row["archive_member"])
    existed = destination.exists()
    if not existed:
        if row["dataset"] == "filmbench":
            d.download_file(d.url_for(d.SPECS["filmbench"], row["archive_member"], endpoint), destination, size=row["size_bytes"], sha256=row["sha256"])
        else:
            extract_range(row, destination, endpoint)
    digest = verify_video(destination, row)
    result.pop("zip_info", None)
    result.update(path=str(destination), sha256=digest, available=True, download_endpoint=endpoint, metadata_catalog_sha256=catalog_sha, data_origin="reused_verified" if existed else "direct_file_sha256" if row["dataset"] == "filmbench" else "zip_range_crc32_verified", full_archive_sha256_verified=False if row["dataset"] != "filmbench" else None)
    return result


def download(args):
    catalog, catalog_sha = load_catalog(args.catalog, args.catalog_sha256)
    root = args.root.resolve()
    folder = root / "manifests"
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".expanded300.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    d.write_jsonl(folder / "expanded300.plan.jsonl", catalog["rows"])
    started, completed, failures = utcnow(), {}, []
    progress_path = folder / "expanded300.progress.json"
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(obtain, row, root, args.hf_endpoint, catalog_sha): row for row in catalog["rows"]}
        for future in concurrent.futures.as_completed(futures):
            row = futures[future]
            try:
                completed[row["sample_id"]] = future.result()
            except Exception as exc:
                failures.append({"sample_id": row["sample_id"], "dataset": row["dataset"], "error_type": type(exc).__name__, "error": str(exc)})
            atomic_json(progress_path, {"n_expected": 300, "n_verified": len(completed), "n_errors": len(failures), "verified_bytes": sum(r["size_bytes"] for r in completed.values()), "updated_at_utc": utcnow(), "errors": failures})
            d.log(f"expanded300: verified {len(completed)}/300, errors={len(failures)}")
    ordered = [completed[r["sample_id"]] for r in catalog["rows"] if r["sample_id"] in completed]
    receipt = {"schema_version": 1, "state": "failed" if failures else "verified", "started_at_utc": started, "finished_at_utc": utcnow(), "catalog_sha256": catalog_sha, "seed": SEED, "n_expected": 300, "n_verified": len(ordered), "n_errors": len(failures), "n_bytes": sum(r["size_bytes"] for r in ordered), "errors": failures, "download_endpoint": args.hf_endpoint, "data_origin_counts": dict(collections.Counter(r["data_origin"] for r in ordered)), "source_groups": {name: sorted({r["source_group"] for r in ordered if r["dataset"] == name}) for name in DATASETS}, "full_archive_sha256_verified": False, "integrity_note": "All selected ZIP members verify full-file CRC32 and record full-file SHA256; GenBuster also checks content-addressed filename SHA256. FilmBench checks official full-file SHA256. Whole ZIP archives were not downloaded or SHA256-verified."}
    if not failures:
        validate_selection(ordered, catalog["anchor_sample_ids"])
        digests = [r["sha256"] for r in ordered]
        if len(set(digests)) != 300:
            receipt.update(state="failed", n_errors=1, errors=[{"error": "Duplicate video bytes found; no automatic sample replacement"}])
        else:
            manifest = folder / "expanded300.manifest.jsonl"
            d.write_jsonl(manifest, ordered)
            receipt.update(manifest=str(manifest), manifest_sha256=d.sha256_file(manifest), labels_by_dataset={name: dict(collections.Counter(r["label"] for r in ordered if r["dataset"] == name)) for name in DATASETS})
    atomic_json(folder / "expanded300.receipt.json", receipt)
    if receipt["state"] != "verified":
        raise RuntimeError("Expanded dataset incomplete; see expanded300.receipt.json. No samples were replaced.")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("catalog", "download"), default="download")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--catalog-sha256")
    parser.add_argument("--reuse-manifest", type=Path, help="Original fixed30 manifest; required when building catalog. Downloads reuse files at --root.")
    parser.add_argument("--metadata-root", type=Path)
    parser.add_argument("--hf-endpoint", type=d.validate_hf_endpoint, default=os.environ.get("AIV_HF_ENDPOINT", d.OFFICIAL_HF_ENDPOINT))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    print(json.dumps(build_catalog(args) if args.mode == "catalog" else download(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
