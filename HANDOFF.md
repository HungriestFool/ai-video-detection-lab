# 接手说明

先读 `main` 分支最新的 [STATUS.md](STATUS.md)，再核对云端现有日志，不要只读取初始提交。这份交接用于继续执行当前实验；代码已准备好不等于模型已部署成功。

最新已知失败：A30 的 v3 任务已执行 Conda 探测，现有 Python 3.8/3.9 不满足版本要求，随后从官方源下载 uv 多次 read timeout。模型环境未安装，**0 条预测**；A30 已确认释放，本次运行 15 分钟，当前没有其他本任务 GPU 运行。平台曾重复启动，不能依赖外层 `exit 0` 防止重跑。

## 任务与已授权范围

用户要检测视频是否由 AI 生成。部署两条已有权重的路线：**DefakerOne2 preview** 与 **Native-Scale 720p**；准备两套真实/AI 混合数据及一套剧情生成视频样本。两个模型各测每个数据集 10 条，共 **60 条正式预测**。另各做 1 条预检，预检结果单独保存。

用户已授权租卡、付款、扩充存储和创建 GitHub 仓库；已授权动作不必再次询问。接手时先确认已有资源和任务，避免重复付费或重复执行。账号登录、凭据和访问限制仍须按正常流程处理，仓库不保存密钥、token、账号资产、手机号或 SSH 连接信息。

用户新近明确允许多租小卡，并要求在 GPU 实例上先测不同下载源速度，选择最快且内容相同、可校验的源。多张卡可用于兼容的独立任务并行；单模型跨卡运行须确认实现支持并实测，不能简单相加显存。下载测速、镜像源选择和多卡运行均仍待执行。

完成基线之后再根据误报、漏检和资源消耗安排微调，最后做视频上传演示。现在没有启动训练，也没有实测准确率可对外引用。

## 首先做这四件事

1. 本次 A30 已确认释放，当前没有其他本任务 GPU。接手先复核平台实时状态并读取 `bootstrap.log`、最新 `artifacts/runs/<jobid>/status.json`，避免沿用旧实例信息或与随后新建的任务重复执行。
2. 对照 `job.log`、`events.jsonl`、`source-manifest.json` 判断实际阶段和代码版本。`bootstrap-result.json` 可能是前一轮残留，必须将 `ended_at_utc` 与最新启动时间、run/status 对齐。平台表面的正常退出、或旧结果文件中的完成状态，都不能证明最新实验成功。
3. 确认 `artifacts/models` 与 `artifacts/data` 中已有文件及下载收据，保留 `.part` 等断点续传信息。先利用已完成下载，不清空目录重来。
4. 私有仓库 [HungriestFool/ai-video-detection-lab](https://github.com/HungriestFool/ai-video-detection-lab) 已完成首次完整同步与关键文件回读核验。继续在此仓库同步进度，接手以最新 `main` 的状态为准；不再新建重复仓库。

GitHub 首次完整同步已验证：31 个文件已推送到 `main`，提交为 [`5bc8a3bd6e677e5c5001db42b3485fa9b710c4af`](https://github.com/HungriestFool/ai-video-detection-lab/commit/5bc8a3bd6e677e5c5001db42b3485fa9b710c4af)。已用远端 `fetch_file` 核验 `STATUS.md`、`HANDOFF.md`、`scripts/cloud_job.sh` 和 Native-Scale 适配器与当时本地逐字一致。更早的 `603c0dbb9ec3218a9d1c714f918a93183eeb0c2e` 只有 README，不能代表完整项目。后续进展继续提交，接手应查看最新状态而不是停在任一历史快照。

## 模型与实验口径

| 模型 | 固定来源 | 当前运行口径 |
| --- | --- | --- |
| DefakerOne2 | `qcf568/DefakerOne2`，revision `00111bb17f534a42fa66ccd07bb82390a0019174`，`preview` | `AIV_DEFAKER_CONFIG=configs/models/defakerone2_16gb.yaml`；总视频像素预算 8,388,608，2 FPS，最多 32 帧；当前在 24GB 卡仍保留此配置 |
| Native-Scale | `mgiant/Qwen2.5ViT-AIGVDetection`，commit `f313500bc6f75a0fc53f01609c38912f36880247` | 720p 完整视觉检测权重；中心窗口目标 8 帧；不加载语言解码器 |

DefakerOne2 当前实现是视频输入基线，未复现论文完整 entropy routing/分支融合。Native-Scale 当前采样中心窗口，不能称为检查整段短剧的所有时刻。两者保持各自采样方式，读取同一份视频清单；分数与采样细节写进结果。阈值初始 0.5，分数未经现实数据校准。

清单 `label`：0=真实，1=AI。结果 `label`/`pred_label` 是预测，`true_label` 是真值。评测始终以清单标签为准；错误和缺失不补成有效预测。

## 数据和首轮样本

| 数据集 | 完整公开版本规模 | 首轮 |
| --- | --- | --- |
| GenBuster-200K-mini | 4,800 真实 + 5,000 AI，共 9,800 | 5 真 + 5 假 |
| ViF-CoT-4K 的 source_videos | 3,502 真实 + 3,502 AI，共 7,004；名称中的 4K 不代表视频文件数 | 5 真 + 5 假 |
| FilmBench | 全集 9,213 个 AI 视频 | 选定 10 条华语剧情 t2v 片段，五个电影/提示组各两种生成器 |

`--mode full` 准备前两套完整数据和同一组 FilmBench 10 条，不自动下载全部 FilmBench。FilmBench 是 AI-only，只报告 AI 检出率/漏检，不能单独测真实视频误报率或平衡准确率。10 条/数据集只用于部署检查，不能据此可靠地排名模型。

GenBuster 的原视频来源映射不充分，不能宣称来源独立；ViF 按原 YouTube ID 分组。正式微调前要核对来源重叠、跨数据集近重复和未见生成器划分。详见 [docs/datasets.md](docs/datasets.md)。

## 当前部署方式与路径

持久根目录为 `/mnt/AI_Video_Lab_20261209`。上传包解压到 `project/`；`launch_bundle.sh` 设置持久数据根为 `artifacts/`；因此实际模型、数据、结果分别在 `artifacts/models`、`artifacts/data`、`artifacts/runs/<jobid>`。

`cloud_job.sh` 将源码复制到 `/root/ai-video-runtime/projects/<jobid>`，虚拟环境与 vendor 也在本地运行盘。`/mnt` 不支持符号链接，不能把 venv 放在那里。每次运行创建新结果目录，并使用 `artifacts/.cloud_job.lock` 防止并行执行；确认旧实例停止之前，不删除锁。

当前通过矩池云正常容器批处理入口运行。SSH 未连通不能解释为认证错误；Jupyter 页面有明确浏览器安全拒绝，不再尝试绕过。批处理默认 4 小时。外层入口此前安排保存真实结果后退出 0，但**实际未阻止平台重复启动**：v3 日志出现 2026-12-09 09:06:19、09:11:29、09:14:53、09:19:29 UTC 四个启动时间。不能继续依赖这个退出码安排，也不能以平台“正常退出”判断实验成功。接手应先核实资源停止和重启策略，再启动下一次实验。

## 查状态与继续运行

以下是**已获得正常平台终端或批处理执行入口后**使用的命令，不要求开辟新的连接方式。

只读检查，不启动新实验：

```bash
python3 - <<'PY'
from pathlib import Path
root = Path('/mnt/AI_Video_Lab_20261209')
for name in ('bootstrap-result.json',):
    path = root / name
    print(str(path), path.read_text() if path.is_file() else 'not yet present')
for path in sorted((root / 'artifacts/runs').glob('*/status.json')):
    print(str(path), path.read_text())
PY
```

本次原任务已释放。下一次优先选择已带 Python 3.11 的镜像；此前的 A4000 / driver 580 / PyTorch 2.6 / CUDA 12.4 镜像可作为待核实候选。v3 已能探测 Conda 路径，找到满足版本的解释器即可避免额外 uv 下载。按用户要求，先在新 GPU 实例测各下载源的真实吞吐、响应和内容校验结果，再选最快可校验源；其他大文件下载的网络可用性仍待实测，不能假定已经解决。

从实际运行项目目录调用现有入口。示例先查看计划：

```bash
AIV_PERSIST_ROOT=/mnt/AI_Video_Lab_20261209/artifacts \
AIV_RUNTIME_ROOT=/root/ai-video-runtime \
AIV_DEFAKER_CONFIG=configs/models/defakerone2_16gb.yaml \
bash scripts/cloud_job.sh --plan
```

正式入口使用同样变量，去掉 `--plan`，为 `AIV_JOB_ID` 设置唯一名称。入口自动探测 Python、分档 Torch、安装环境、校验下载、运行两次预检和 60 条预测。驱动低于 570 会选 Torch 2.6.0 / Torchvision 0.21.0 / cu118；570 及以上默认选择 2.9.0 / 0.24.0 / cu128。根据新实例实际预检确认所选分档，不能沿用已停止实例的硬件假设。

若环境与下载都已完成，只需要继续基线，可在运行项目目录使用已有虚拟环境：

```bash
export DEFAKER_VENV=/root/ai-video-runtime/venvs/defakerone2
export NATIVE_SCALE_VENV=/root/ai-video-runtime/venvs/native-scale
export AIDETECT_PYTHON="$DEFAKER_VENV/bin/python"

bash scripts/run_baselines.sh \
  --manifest /mnt/AI_Video_Lab_20261209/artifacts/data/manifests/smoke.jsonl \
  --outdir /mnt/AI_Video_Lab_20261209/artifacts/runs/UNIQUE_NEW_RUN/baseline \
  --defaker-config configs/models/defakerone2_16gb.yaml \
  --defaker-model /mnt/AI_Video_Lab_20261209/artifacts/models/defakerone2/preview \
  --native-checkpoint /mnt/AI_Video_Lab_20261209/artifacts/models/native_scale/Qwen2.5ViT-720p.pth \
  --native-base /mnt/AI_Video_Lab_20261209/artifacts/models/Qwen2.5-VL-3B-Instruct
```

先确认虚拟环境实际路径；以该次 `status.json`/日志为准。不得并行执行这条命令和现有 `cloud_job.sh`。不要复用旧输出目录。

仅重算已有结果时，不需要 GPU：

```bash
python3 scripts/evaluate.py \
  --manifest EXISTING_BASELINE/manifest.jsonl \
  --predictions defakerone2=EXISTING_BASELINE/defakerone2.jsonl native_scale=EXISTING_BASELINE/native_scale.jsonl \
  --outdir NEW_EVALUATION_DIRECTORY
```

## 常见故障及接手边界

- **Python/pip/uv 下载**：v2 在解释器选择阶段失败。v3 的 Conda 探测已在远端执行，A30 镜像的候选仅为 3.8/3.9；官方 `files.pythonhosted.org` 的约 21.3MB uv 下载多次 read timeout。先读 `python-discovery.json`；下一次优先使用含 Python 3.11 的镜像，避免把更换实例误记为已经修复所有网络问题。
- **CUDA/依赖**：先看 `preflight-before.json`、`torch-profile.json`、`preflight-after.json`。基本 CUDA 探针通过仍不等于模型前向通过。
- **下载**：利用已有缓存和收据续传。Native-Scale 可使用已校验的 1.34GB 应急权重；远端是否已上传需实际检查，不凭本地副本推断。
- **显存**：当前 Defaker 已采用 8M 总像素预算。若仍 OOM，应另存配置和运行 ID；不默默缩帧/降分辨率后混合比较。
- **评测失败**：保留日志和已完成预测，报告有效数、错误数、缺失数。完整成功需 60 个有效正式输出；不能把空文件或失败行算成功。
- **许可**：Native-Scale 可公开获取，但核对版本未找到明确上游 LICENSE；不把源码或权重重新分发到项目。数据使用还需遵守上游视频来源条款。

## GitHub 同步与完成交接

首次完整项目同步已完成并核验。继续向同一私有仓库推送后续自有代码、配置、README、GOAL、PLAN、STATUS 和本文件。当前没有本任务 GPU 实例；下载测速脚本在准备中，测速尚未执行。`.gitignore` 排除模型、数据、上游源码、环境、原始日志与凭据；提交前检查暂存内容。不要把运行目录整包推到 GitHub。

每次取得新证据后更新 `STATUS.md`：记录当前阶段、真实退出码、有效/预期预测数、失败原因、代码提交、运行配置与部署包 hash。成功运行后可提交脱敏的汇总报告和复现说明，保留原始预测/下载收据在持久目录。用户希望其他 AI 能接手，因此遇到阻塞也要及时记录实际状态，不能以计划替代完成记录。
