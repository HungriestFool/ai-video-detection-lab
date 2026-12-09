# ModelScope download verification — 2026-12-09

## Direct observations from the rented GPU

- Submission `20261209-ms-02`, region 1 RTX A4000, PyTorch 2.6 CUDA 12.4 image.
- Official author-linked mirror: `DanceText/DefakerOne2` on ModelScope.
- `modelscope.cn` returned normal HTTP 302 to `cdn-lfs-cn-1.modelscope.cn`; final response HTTP 206.
- Weight transfer: 2026-12-09 11:15:38.147895 UTC through 11:19:50.744269 UTC, 252.596374 seconds.
- Received 4,426,558,864 bytes, approximately 17.52 MB/s (decimal units).
- Full SHA-256: `1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c`.
- All 9 required files passed the original pinned Hugging Face catalog checks at 11:20:30 UTC.
- No user VPN, account token, proxy rotation, disabled TLS validation, or security-bypass path was used.

## What this establishes

The measured node is not completely isolated from the public Internet. A domestic ModelScope download route works at normal throughput. Prior poor HF mirror transfers cannot be attributed solely to GPU performance or universal outbound blocking. The earlier v6 downloader wrongly rejected ordinary HTTPS redirects; v7 corrected that implementation problem.

The timing above is for a complete verified 4.43 GB transfer, not an extrapolation from a small HEAD/range probe. It does not establish that every international route is usable, nor does it prove the throughput of future large datasets.

## Separate inference failure

The model loaded all 617 weight entries successfully. The first video preflight failed after 0.576 seconds with `AttributeError: 'list' object has no attribute 'shape'`. At this checkpoint there are **0 valid model predictions**. Video preprocessing compatibility is being debugged. The old runner published weights only after inference; therefore the verified weight was still local to this instance, not yet durable on the netdisk. The next revision changes persistence to happen immediately after verification.

## Other measured paths

Earlier GPU diagnostics reached domestic Python package indexes; the official HF route and a GitHub/Drive webpage probe timed out or returned connection errors. These route-specific failures do not imply a blanket lack of Internet connectivity. The Drive file download URL has not yet been measured on this GPU. A mirror URL can redirect to a different storage host, so checking the actual redirected route and transferred bytes matters.

## Evidence and reproducibility

Persistent run: `/mnt/AI_Video_Lab_20261209/modelscope-baseline-20261209-ms-02/`. Files: `job.log`, `weight-progress.jsonl`, `weight-receipt.json`, `status.json`, and `first10/logs/defakerone2_preflight.log`. Raw runtime logs are not committed to Git. Source receipt: `deployments/modelscope_v7.json`.

Old HF download instance `ZNNk5a` was explicitly released after this successful alternative download route was verified; platform displayed released.
