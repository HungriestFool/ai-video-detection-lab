# 当前进度

更新日期：2026-12-09（Asia/Shanghai）。接手以 `main` 最新文档、平台实时状态和对应 submission 的证据为准。

## 当前结论

**网络诊断已实际完成；并非所有公网下载都失败。诊断 A4000 已确认释放，运行 3 分钟、现金计费 ¥0.00，当前没有本任务 GPU 运行。模型推理仍为 0，完整权重和云端测试视频尚未齐备。**

本地已下载并验证 **GenBuster-mini 10 条（5 真 + 5 假）**，已发起上传，云端完整性校验尚待执行。下一步优先把这 10 条预上传，为 **Defaker 首轮**准备输入，不等待 FilmBench 或 Native-Scale 全部准备完成。Defaker 权重仍须到位并校验，不能将样本准备等同于部署成功。

## 实测网络结果

诊断时间为 2026-12-09 **10:06:08–10:07:02 UTC / 北京时间 18:06:08–18:07:02**。独立诊断入口退出 0；分组下载探针退出 1，原因是模型下载组没有通过完整 2 MB / 12 秒的测试。详细数据见 [网络诊断报告](reports/network-diagnosis-20261209.md)。

| 项目 | 实测结果 |
| --- | --- |
| PyPI 包样本 | 官方、TUNA、USTC 入口均取得完整 2,000,000 字节；本轮最快为 USTC 入口，最终重定向至 TUNA，约 **1.13 MB/s** |
| HF 数据镜像 | 2 MB 成功，用时 **6.316 秒**，约 **0.317 MB/s** |
| HF 模型镜像 | 64 KiB 小探针成功；2 MB 测试在 12 秒内只收到 **674,669 字节**，不满足模型源选择条件 |
| 官方 HF / GitHub / Google Drive | 本次测试的目标请求失败或超时；不代表这些站点的所有路径永久不可用 |
| 已找到的镜像环境 | `/root/miniconda3/envs/myconda/bin/python`：Python **3.11.13**、Torch **2.6.0+cu124**、Torchvision **0.21.0+cu124** |

这是诊断实例上的短样本测试，不能证明完整 GB 级权重已经能稳定下载，也不能推出“没有外网”或“必须使用 VPN”。正确解释器路径已确认；CUDA 计算和模型前向尚未验证。

## 数据进度与当前优先级

本地清单：`/workspace/scratch/614633324d6f/local-smoke-data/manifests/genbuster-mini/smoke10.jsonl`。10 个文件均存在，带 SHA-256 和 `available=true`；清单 SHA-256 为 `e32b197be3eb9c4afb69be5a01bd52e87cec6ab4c1df9ab285ee7bd75acd5baa`。

该次本地对照下载在 360 秒预算到期、刚开始 ViF 阶段时以 124 退出。**ViF 与 FilmBench 尚未完成；不能将预算到期直接归为源文件不可下载。** GenBuster 这 10 条已发起上传，云端完整性校验尚待执行。

总目标仍是两模型对同一 30 条视频产生 60 条正式预测。本轮采用 `smoke`，两个混合数据集全量下载推后；先完成 Defaker 在已备好的 10 条上的首轮，再扩展剩余数据和另一模型。

## 代码与部署记录

- 私有仓库：[HungriestFool/ai-video-detection-lab](https://github.com/HungriestFool/ai-video-detection-lab)。最新已知 `main` checkpoint：[`6c7b6b3`](https://github.com/HungriestFool/ai-video-detection-lab/commit/6c7b6b3)。本次文档更新将形成后续提交。
- v4 源码提交：`31b12ec2ef642d26f5c4bdbdd6dac2bcad11e8aa`，37 文件；已上传 ZIP 122,048 字节，SHA-256 `4fda7b1e6f38dc3a4ac2b2495607a7d78caa0f3f4969a518093338e630e0f8e5`。
- `baseline-v4-20261209-01` 曾因旧 `.cloud_job.lock` 退出 1；平台重启被 submission 去重跳过，对应实例已释放。没有证据表明 `baseline-v4-20261209-02` 已启动。
- 独立诊断 `network-diagnosis-20261209-01` 已完成并释放；它不是模型推理任务，也没有完成权重下载。

## 下一步与边界

先预上传已校验的 GenBuster 10 条，并明确 Defaker 权重的传输/校验路线；完整权重下载需要独立证据。重用本次确认的 Python/Torch 环境时，仍需在新实例验证实际路径及 CUDA。后续运行前核对遗留锁所属任务已停止，保留证据后处理；不要复用已消耗的 submission 或重复租卡。

SSH 仍未连通，Jupyter 页面被浏览器安全策略拒绝，不能绕过；继续正常平台批处理。用户已授权租卡、扩盘、建仓和多租小卡，但显存不能直接相加。当前没有推理准确率或微调结果；13 项本地测试不替代 GPU 验证。

## 后续首模型运行配置（尚待云端验证）

已加入单模型和预置清单入口：`AIV_MODELS=defakerone2`，`AIV_INPUT_MANIFEST=/mnt/AI_Video_Lab_20261209/artifacts/data/manifests/prestaged-genbuster10.jsonl`。这轮只期望 10 条正式预测，另有 1 条预检，不算完成最初的 60 条目标。

模型组测速已改为同组 256 KiB / 30 秒，并移除隐藏的 6 秒 socket 上限；新的源选择尚待实例实测。数据包为 `genbuster-smoke10-verified.zip`，6,640,827 字节，SHA-256 `13021f8f614465449838aabcdb5248777342895f684df499a137aa9d8d04e35f`。`scripts/stage_genbuster_smoke.py` 逐条校验 SHA、标签与来源后生成远端清单。
