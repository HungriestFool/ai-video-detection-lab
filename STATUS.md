# 当前进度

证据截至：2026-12-09 **10:32 UTC / 北京时间 18:32**。接手以 `main` 最新文档、平台实时状态及对应 submission 的证据为准。

## 当前结论

**v5 的 Defaker 环境安装已完成，Torch 2.6、Torchvision 0.21、Transformers 5.2 的 Qwen 类及 CUDA 检查通过。10:23:13 UTC 开始下载 Defaker 权重，文件计数显示 8/9 完成，但 4.43 GB 主权重尚未确认完整校验；模型预测仍为 0。** 现有任务处于权重下载阶段，不要重复租卡或重复提交。

**GenBuster-mini 10 条（5 真 + 5 假）已经在云端逐文件验证，并锁定为本次输入。** 下一门槛是完整 Defaker 权重下载和校验、单条模型预检，再取得 10 条正式预测。8/9 是文件数量，不能当作大权重的字节完成率；环境和 CUDA 通过不等于模型前向已完成。

## 本次提交与配置

| 项目 | 当前配置或已确认事实 |
| --- | --- |
| Submission | `defaker10-v5-20261209-01`，已提交，勿复用 |
| 实际 run | `20261209T102034Z-37` |
| 硬件/镜像 | A4000，1 区，16GB，平台显示 driver 560；PyTorch 2.6 / CUDA 12.4 镜像；已回读运行日志 |
| 模型选择 | `AIV_MODELS=defakerone2`，仅运行 Defaker |
| 输入 | `AIV_INPUT_MANIFEST=/mnt/AI_Video_Lab_20261209/artifacts/data/manifests/prestaged-genbuster10.jsonl` |
| 解释器 | `/root/miniconda3/envs/myconda/bin/python`，本次已确认 Python 3.11.13 |
| 环境/测速 | `AIV_REUSE_IMAGE_TORCH=1`、`AIV_PROBE_DOWNLOAD_SOURCES=1` |
| Defaker 配置 | `configs/models/defakerone2_16gb.yaml`，8,388,608 总视频像素、2 FPS、最多 32 帧、BF16 |
| 当前目标 | 先 1 条预检，再 **10 条正式预测**；不等待 FilmBench 或 Native-Scale |

10:20:34 UTC（北京时间 18:20:34）已归档旧锁 `20261209T091929Z-20`；对应旧 A30 已确认停止。入口只允许这个前缀，其他锁保留不删。归档证据保存在 `stale-lock-20261209T091929Z.json`。

v5 模型组采用 **256 KiB / 30 秒**，已完整读到 HF 镜像样本，用时约 **12.2 秒、21.5 KB/s**，选中该模型入口。包源选中清华，2 MB 样本约 **1.483 MB/s**。这与旧诊断的 2 MB / 12 秒规则不同，不能把选源成功解释为完整权重已下载。

10:21:34 UTC（北京时间 18:21:34）进入 `setup_defakerone2`，依赖安装随后完成；镜像 Torch 复用、Qwen 类导入与 CUDA 检查通过，日志记录 `bf16_cuda_probe_passed=true`、`torchvision_cpu_probe_passed=true`。Transformers 5.2.0 的 10.4 MB 包曾显示约 8.9 MB/s，这是该包读数，不能外推模型速度。**10:23:13 UTC（北京时间 18:23:13）开始 Defaker 权重下载**，主权重 4,426,558,864 字节尚未完成可确认的完整校验。

日志出现 egress（传出流量）额度预警，**截至本次证据尚未观察到硬性网络拒绝**。预警归属及其对下载的影响未确认，不能归因为用户矩池云配额耗尽。

本次证据：项目上一级 `deployment_evidence/defaker_v5_first-baseline.log`。原始环境标识不随文档提交。

## 已上传版本和数据

- 私有仓库：[HungriestFool/ai-video-detection-lab](https://github.com/HungriestFool/ai-video-detection-lab)。v5 `main` 提交：[`319cbbad1c930e9894248519701d1f601dfe6a25`](https://github.com/HungriestFool/ai-video-detection-lab/commit/319cbbad1c930e9894248519701d1f601dfe6a25)。本次状态更新将形成后续提交。
- v5 代码 ZIP：**42 文件、139,456 字节**，SHA-256 `113f8added93d918c143826dd04c80c49d21348a4cda73139c9fff103a652d4d`，UI 上传完成。
- 数据 ZIP `genbuster-smoke10-verified.zip`：**6,640,827 字节**，SHA-256 `13021f8f614465449838aabcdb5248777342895f684df499a137aa9d8d04e35f`；`scripts/stage_genbuster_smoke.py` 已在云端完成 10 条校验并生成输入清单。
- 本地原始清单：`/workspace/scratch/614633324d6f/local-smoke-data/manifests/genbuster-mini/smoke10.jsonl`，SHA-256 `e32b197be3eb9c4afb69be5a01bd52e87cec6ab4c1df9ab285ee7bd75acd5baa`；本地 10 个文件已验证。

此前本地下载在 360 秒预算到期、开始 ViF 时退出 124，ViF/FilmBench 未完成。总目标仍是共享 30 条视频、两模型共 60 条正式预测；当前先拿到 Defaker 的 10 条结果，两个混合数据集全量下载和微调继续后置。

FilmBench 官方元数据离线目录及加载实现已在**本地源码完成，尚未部署到当前 v5**：`configs/filmbench-smoke10.catalog.json`，目录文件 2,380 字节，覆盖 10 条预选视频，其登记大小合计 **150,029,032 字节**。这只是元数据，**没有下载这 10 个视频**。用法与校验说明见 [下载说明](docs/downloads.md)。

## 先前实测证据与当前限制

独立诊断 `network-diagnosis-20261209-01` 于 2026-12-09 10:06:08–10:07:02 UTC（北京时间 18:06:08–18:07:02）完成，实例已释放，运行 3 分钟、现金计费 ¥0.00；它不是当前新实例。详见 [静态网络诊断报告](reports/network-diagnosis-20261209.md)。

| 诊断项目 | 历史实测结果 |
| --- | --- |
| PyPI 包样本 | 三入口均取得完整 2 MB；USTC 入口最终跳转 TUNA，本轮约 1.13 MB/s |
| HF 数据镜像 | 2 MB / 6.316 秒，约 0.317 MB/s |
| HF 模型镜像 | 64 KiB 成功；旧 2 MB / 12 秒规则下仅收 674,669 字节 |
| 官方 HF / GitHub / Google Drive | 本次所测请求失败或超时，不能泛化为所有路径永久不可用 |
| 正确候选解释器 | `/root/miniconda3/envs/myconda/bin/python`：3.11.13，Torch 2.6.0+cu124，Torchvision 0.21.0+cu124 |

这些历史结果不能证明完整权重已能稳定下载，也不能推出“没有外网”或“必须用 VPN”。本次新实例已补充解释器、基础 CUDA 和新规则测速证据，完整权重和模型前向仍待完成。

旧 `baseline-v4-20261209-01` 因遗留锁退出 1，平台重启被 submission 去重跳过，实例已释放。v2/v3 也均为环境/下载失败、0 推理；不要把历史失败任务的收据当成本次结果。

## 下一步

继续回读 `defaker10-v5-20261209-01` / `20261209T102034Z-37` 的日志，确认完整 Defaker 权重校验、单条预检、10 条预测和评测；观察流量预警是否出现实际拒绝，不凭预警推断原因。现有任务未确认结束前，不另开重复任务。

SSH 仍未连通，Jupyter 页被浏览器安全策略拒绝，不能绕过；继续正常平台批处理。用户已授权租卡、扩盘、建仓及多租小卡，但显存不能直接相加。当前没有推理准确率或微调结果；源码准备和本地测试不等于部署成功。
