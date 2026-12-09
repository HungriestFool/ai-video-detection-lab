# AI 视频检测固定 300 条基线与全帧复检

运行 `expanded-20261209-ms-03-r4` 于北京时间 2026-12-09 23:45 完成。两个模型各对固定 300 个视频做一次基线预测，共 **600 条有效预测，0 错误、0 缺失、0 重复、0 清单外记录**。两模型均在 RTX A4000 16 GB 完成真实推理。此批未微调。

## 固定阈值 0.5 的基线

| 模型 | 数据集 | 有效 | 准确率 | AI 检出率 | 真实误报率 | AI 漏检 | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| DefakerOne2 preview | GenBuster-200K-mini | 100/100 | 100% | 50/50（100%） | 0/50（0%） | 0 | 1.0000 |
| Native-Scale 720p | GenBuster-200K-mini | 100/100 | 82% | 45/50（90%） | 13/50（26%） | 5 | 0.9172 |
| DefakerOne2 preview | ViF-CoT source_videos | 100/100 | 66% | 17/50（34%） | 1/50（2%） | 33 | 0.8916 |
| Native-Scale 720p | ViF-CoT source_videos | 100/100 | 72% | 30/50（60%） | 8/50（16%） | 20 | 0.7874 |
| DefakerOne2 preview | FilmBench | 100/100 | — | 77/100（77%） | — | 23 | — |
| Native-Scale 720p | FilmBench | 100/100 | — | 98/100（98%） | — | 2 | — |

AUROC 由原始分数与锁定标签计算，同分算半。ViF-CoT 上 Defaker 的 AUROC 较高，在固定 0.5 下 Native 检出的 AI 更多，同时误报更多。FilmBench 仅含 AI。ViF-CoT 为 50 组真实与 AI 配对，FilmBench 为 50 个来源 × Kling V3 和 Seedance 2.0。GenBuster 的不透明文件名无法核实语义来源是否独立。历史 smoke30 包含于本批。

## 基线运行成本

| 模型 | 数据集 | 视频时长均值（秒） | 输入帧平均（范围） | 单条耗时均值（秒） | 峰值显存分配（GiB） |
|---|---|---:|---:|---:|---:|
| DefakerOne2 | GenBuster | 5.042 | 10（10–10） | 2.142 | 4.837 |
| DefakerOne2 | ViF-CoT | 5.889 | 11.49（5–30） | 0.574 | 4.431 |
| DefakerOne2 | FilmBench | 15.042 | 30（30–30） | 5.415 | 4.840 |
| Native-Scale | GenBuster | 5.042 | 8（8–8） | 1.729 | 1.715 |
| Native-Scale | ViF-CoT | 5.889 | 7.80（5–8） | 0.339 | 1.450 |
| Native-Scale | FilmBench | 15.042 | 8（8–8） | 3.060 | 1.730 |

视频时长为原始帧数除以平均帧率。逐条耗时和峰值来自运行记录，显存表示框架分配峰值。r4 启动器共 5,242 秒，含恢复、依赖准备、评测与复检。模型配置为 BF16/SDPA，Torch 2.6.0+cu124、torchvision 0.21.0+cu124。Defaker 使用 Transformers 5.2.0、2 FPS、至多 32 帧、8,388,608 视频像素预算、纯视频统一采样。Native 使用 Transformers 5.27.0、2 FPS、至多 8 帧，官方 720p 单 logit 取 sigmoid。Defaker 本地权重身份以 ModelScope 持久收据为准，运行日志中的 Hugging Face revision 是请求值。Native 上游提交为 `f313500bc6f75a0fc53f01609c38912f36880247`，使用已验证的无损分片索引。

## 全帧复检

| 模型 | 数据集 | 已完整复检 | 漏检找回 / 基线漏检 | 对照新增误报 / 原正确对照 | 对照误报（基线 → 复检） | 有效窗口 |
|---|---|---:|---:|---:|---:|---:|
| DefakerOne2 | GenBuster | 5/5 | — | 1/5 | 0 → 1 | 35 |
| DefakerOne2 | ViF-CoT | 38/38 | 8/33 | 0/5 | 0 → 0 | 234 |
| DefakerOne2 | FilmBench | 23/23 | 20/23 | — | — | 506 |
| **DefakerOne2 合计** | | **66/66** | **28/56** | **1/10** | **0 → 1** | **775** |
| Native-Scale | GenBuster | 12/12 | 4/5 | 4/6 | 1 → 5 | 360 |
| Native-Scale | ViF-CoT | 40/40 | 6/20 | 1/17 | 3 → 4 | 979 |
| Native-Scale | FilmBench | 2/2 | 2/2 | — | — | 180 |
| **Native-Scale 合计** | | **54/54** | **12/27** | **5/23** | **4 → 9** | **1,519** |

全部基线漏检均纳入各自复检，原始窗口共 **2,294 个，0 失败、0 缺失**。Defaker 采用连续 32 帧、步长 16，Native 采用连续 8 帧、步长 4，均补齐尾部。按原始窗口帧索引核对每条视频覆盖和最高分。Defaker 复检阶段约 23 分 29 秒，窗口显存峰值 4.886 GiB。Native 约 25 分 01 秒，窗口显存峰值 1.730 GiB。复检结果与基线分别保存。

两组真实对照的选法和样本量不同。Defaker 选 10 个基线真阴性，Native 选 27 个真实对照，其中 4 个原本已误报，2 个使用跨数据集对照。表中“新增”以原正确对照为分母。最高窗口分数用于诊断，定向复检只支持这些样本的找回和新增误报计数。

## 核验证据与复现

- 持久 NAS 根为 `/mnt/AI_Video_Lab_20261209`。运行目录包含原始清单、两基线 JSONL、两套复检计划、逐窗口与逐视频结果，以及云端评测报告。逐文件大小和 SHA256 见 [读回索引](../deployment_evidence/resume-r4-readback-index.json)。
- 固定目录 `configs/expanded300.catalog.json` 的 SHA256 为 `e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af`。逐行核对 300 个 ID、已知视频哈希、标签、来源分组、生成器和来源版本。正式清单 SHA256 为 `6848a691a85445ccfdb2802e9eb1d77bbc30cba3733f783ab7762f5d67a6741b`，300 个不同视频内容哈希。
- 最后一条 Kling362 从 NAS 下载实物，独立验证为 39,784,132 字节，SHA256 `d8e466c1de79580c7ecb1f5da146249fa6b73f3ab0dd39e49535ac07442d2a84`，与目录、清单和尾部收据一致。
- GPU 运行配置由 `continuation-source.json`、模型逐条 provenance 和两套 `run.json` 锁定。原始部署为 `expanded-resume-r4-source.zip` 与 `launch_resume_r4_20261209.sh`，见 [部署身份](../deployment_evidence/resume-r4-package.json)。复跑须用同一资产和隔离目录，复用 bootstrap 时指定新的 run ID。原 r4 启动入口仅用于追溯，其启动标记保留。
- 本次独立核验重建日志中的帧覆盖和聚合。视频时长与显存取自原始执行记录，GPU 输入张量没有再次采集。

在仓库根，用 Python 3.11 对挂载 NAS 或按索引保持目录结构的已下载副本运行：

```bash
src=/mnt/AI_Video_Lab_20261209
r="$src/expanded-20261209-ms-03-r4"
out=/tmp/ai-video-r4-audit
python3 scripts/summarize_expanded_results.py \
  --manifest "$r/manifest.jsonl" \
  --predictions "defakerone2=$r/defaker300/defakerone2.jsonl" "native_scale=$r/native300/native_scale.jsonl" \
  --rechecks "defakerone2=$r/recheck-defaker/summary.json" "native_scale=$r/recheck-native/aggregate.json" \
  --outdir "$out"
python3 scripts/summarize_r4_run.py \
  --source "$src" --audit "$out/summary.json" --catalog configs/expanded300.catalog.json \
  --tail-video "$src/artifacts/data/datasets/filmbench/video/KlingV3/KlingV3_t2v-362.mp4" \
  --output "$out/verified.json"
```

补充脚本对固定范围内的已有证据记录校验摘要。未挂载 NAS 时可按 [收集指南](resume-observation-guide.md) 整理证据副本，并分别指定下载的视频路径。
