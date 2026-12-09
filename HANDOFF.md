# 接手说明

先读 `main` 最新的 [STATUS.md](STATUS.md)，不要仅依赖初始提交。**源码与 13 项本地测试已准备好；截至本次交接，云端测速和模型预测仍为 0，权重与视频未下载齐。**

## 先处理当前任务

v4 已同步到私有 [GitHub 仓库](https://github.com/HungriestFool/ai-video-detection-lab)，提交 [`31b12ec2ef642d26f5c4bdbdd6dac2bcad11e8aa`](https://github.com/HungriestFool/ai-video-detection-lab/commit/31b12ec2ef642d26f5c4bdbdd6dac2bcad11e8aa)，37 个文件。上传 ZIP 的 SHA-256 为 `4fda7b1e6f38dc3a4ac2b2495607a7d78caa0f3f4969a518093338e630e0f8e5`，122,048 字节。

`baseline-v4-20261209-01` 已执行：2026-12-09 09:55:44 UTC 校验并解压 v4 后，因旧 `artifacts/.cloud_job.lock` 退出 1；09:55:49 UTC 平台重启被 submission 去重跳过。对应 A4000 已释放、计费 ¥0.00，当前没有本任务 GPU 实例。**尚未新租或提交 `baseline-v4-20261209-02`。用户要求先诊断网络，现已安排独立有界探针和官方访问资料核验，结果待取得。**

接手顺序：

1. **先查平台实时实例和最新提交收据，不要立即重复租卡。** 对照 `bootstrap.log`、`submissions/<id>.json`、run 的 `status.json` 和 `job.log`。
2. 读取旧锁内容并确认所属任务/实例已停止后，保留证据再处理遗留锁。不要移除活跃任务的锁。
3. 优先接续有界网络诊断，不能因旧锁已找到就直接重跑完整部署。当前 `-02` 尚未提交；若接手时已经有新任务，接续观察，不再启动第二份。不得复用已消耗的 `-01`。
4. 检查模型、数据及 `.part`/下载收据，续传已有内容；不要清空持久目录重新下载。

v4 开始新提交时会更新根 `bootstrap-result.json` 为 `running`，并将最终结果保存在逐 submission 收据；按 ID、hash 和时间核对。旧 v3 的根结果可能残留，不能拿它覆盖 v4 证据。v4 去重已在本次平台重启中生效，但平台是否停止和是否计费仍看实时状态。

## 当前实验目标与配置

用户要识别视频是否由 AI 生成。两条路线为 **DefakerOne2 preview** 和 **Native-Scale 720p**；各模型读取同一份 30 条清单，各跑 30 条，共 **60 条正式预测**。正式运行前各做同一视频的 1 条预检，另存结果。

**本轮明确使用 `smoke`：先下载所需 30 条、跑通 60 条预测，完整混合数据集下载放到后续。** 没有开始微调，不预设达标准确率。

| 数据集 | 完整版本规模 | 当前下载与评测 |
| --- | --- | --- |
| GenBuster-200K-mini | 4,800 真实 + 5,000 AI | 固定 5 真 + 5 假 |
| ViF-CoT source_videos | 3,502 真实 + 3,502 AI | 固定 5 真 + 5 假 |
| FilmBench | 9,213 个 AI 视频 | 固定 10 条华语剧情生成片段；AI-only，只报检出率/漏检 |

完整规模不代表当前已下载。GenBuster 来源映射不充分，ViF 按原视频来源分组；微调前仍需核对重叠。10 条/数据集用于部署检查，不能可靠排名。详见 [数据说明](docs/datasets.md)。

本次已使用的入口配置：

```bash
AIV_SUBMISSION_ID=baseline-v4-20261209-01
AIV_PROBE_DOWNLOAD_SOURCES=1
AIV_REUSE_IMAGE_TORCH=1
AIV_DATA_MODE=smoke
AIV_DEFAKER_CONFIG=configs/models/defakerone2_16gb.yaml
```

以上 `-01` 已消耗；后续重试须用唯一新 ID。镜像选项是 `Pytorch2.6.0_cuda_12.4`、Python 3.11 / Torch 2.6；最近卡为 A4000 16GB、driver 560。显式复用分支先检查预装 Torch/vision、CUDA/BF16，再为两个模型建隔离环境，不能因镜像标签看似正确而跳过实际检查。

Defaker 使用 8,388,608 的总视频像素预算，2 FPS、最多 32 帧；Native-Scale 取中心窗口目标 8 帧。前者不是完整论文路由/融合复现，后者不覆盖长视频全部时刻。阈值 0.5，分数未经现实概率校准。清单 `label` 为真值；输出 `label`/`pred_label` 为预测，`true_label` 为真值。失败和缺失不得填成真假分数。

## 云端路径与继续方式

持久根目录：`/mnt/AI_Video_Lab_20261209`。

| 路径（相对持久根） | 内容 |
| --- | --- |
| `bootstrap.log`、`bootstrap-result.json` | 当前入口日志与根状态 |
| `submissions/<submission_id>.json` | 固定提交的去重/结果收据 |
| `project/` | 已上传源码 |
| `artifacts/runs/<jobid>/` | 阶段状态、日志、测速、预检、源码清单和 `baseline/` |
| `artifacts/models/`、`artifacts/data/` | 可复用权重、视频与清单 |
| `artifacts/.cloud_job.lock` | 跨任务互斥锁 |

运行源码位于 `/root/ai-video-runtime/projects/<jobid>`，环境位于 `/root/ai-video-runtime/venvs/{defakerone2,native-scale}`。`/mnt` 不支持符号链接，venv 和 vendor 保留在本地运行盘。任务上限 4 小时。

通过正常平台终端/批处理入口进行只读检查；以下命令不会启动实验：

```bash
python3 - <<'PY'
from pathlib import Path
root = Path('/mnt/AI_Video_Lab_20261209')
for path in [root / 'bootstrap-result.json', *sorted((root / 'submissions').glob('*.json')), *sorted((root / 'artifacts/runs').glob('*/status.json'))]:
    print(str(path), path.read_text() if path.is_file() else 'not yet present')
PY
```

需要核对执行计划时，在实际源码目录运行：

```bash
AIV_PERSIST_ROOT=/mnt/AI_Video_Lab_20261209/artifacts \
AIV_DATA_MODE=smoke \
AIV_PROBE_DOWNLOAD_SOURCES=1 \
AIV_REUSE_IMAGE_TORCH=1 \
AIV_DEFAKER_CONFIG=configs/models/defakerone2_16gb.yaml \
bash scripts/cloud_job.sh --plan
```

正式执行由平台入口调用 `launch_bundle.sh BUNDLE.zip EXPECTED_SHA256 PERSISTENT_PROJECT_ROOT`，并设置唯一 `AIV_SUBMISSION_ID`。不得仅为了重试绕开锁或重复提交。两个模型由 `scripts/run_baselines.sh` 串行执行；重算已有指标可用：

```bash
python3 scripts/evaluate.py \
  --manifest EXISTING_BASELINE/manifest.jsonl \
  --predictions defakerone2=EXISTING_BASELINE/defakerone2.jsonl native_scale=EXISTING_BASELINE/native_scale.jsonl \
  --outdir NEW_EVALUATION_DIRECTORY
```

## 授权、访问与结果要求

用户已授权租卡、付款、扩盘、建仓及多租小卡，无需重复确认已授权动作。多卡用于兼容的独立任务或经验证的模型切分，不能直接相加显存。用户要求 GPU 上先测速，再选最快且同内容可校验的下载源；小样本测速成功不代表 GB 级文件下载已完成。

SSH 当前仍未连通，不等于平台认证失败。Jupyter 页被浏览器安全策略拒绝，禁止代理、转发或替代 URL 绕过；继续正常平台批处理。仓库不包含凭据、私钥、账号资产或 SSH 连接信息，也不上传原始模型/视频。

历史上 v2 卡在 Python/pip，v3 A30 因旧 Python 与 uv 超时失败并重复启动；旧 A30 已释放。v4 新路径目前只远端证实了 ZIP 校验、锁和去重，13 项本地测试不能代替 GPU 验证。网络诊断及旧锁证据处理后，仍需逐项核验测速、镜像 Torch 复用、下载、预检、60 个有效正式输出。

每有新证据及时更新 `STATUS.md` 并同步同一 GitHub 仓库。保留配置、部署包 hash、运行 ID、真实退出码和错误计数；不要把源码准备、进程启动或平台退出 0 写成部署成功。
