# 接手说明

先读 `main` 最新 [STATUS.md](STATUS.md) 和 [网络实测报告](reports/network-diagnosis-20261209.md)，再核对平台资源。**当前诊断已完成、实例已释放，0 条模型预测；权重与云端数据尚未准备齐。**

## 当前优先工作

1. 本地已有 GenBuster-mini 10 条：5 真、5 AI，均校验并生成清单。优先预上传这 10 条，为 **Defaker 首轮**准备输入，不等待 FilmBench 或 Native-Scale 全部就绪。
2. 明确 Defaker 完整权重的传输路线并核验内容。HF 模型镜像只证实小请求可达，2 MB / 12 秒测试未通过；不能当成 4.43 GB 权重已经可稳定下载。
3. 之后才启动所需 GPU 推理。先检查是否已有新实例/新任务，避免重复租用；使用经验证的解释器与镜像 Torch，先单条预检，再跑这 10 条。
4. 首轮完成后补齐另外两个数据集样本与第二模型，达到共享 30 条、两模型共 60 条正式预测。完整混合数据下载和微调均放后续。

本地清单：`/workspace/scratch/614633324d6f/local-smoke-data/manifests/genbuster-mini/smoke10.jsonl`。文件已发起上传，云端完整性校验尚待执行；上传后应核对每个文件 SHA-256 并重写路径，不能将本地绝对路径直接当作云端路径。清单 SHA-256 为 `e32b197be3eb9c4afb69be5a01bd52e87cec6ab4c1df9ab285ee7bd75acd5baa`。

本地下载在 360 秒预算结束、开始 ViF 时退出 124，未完成 ViF/FilmBench。保留已有文件和下载收据，继续时不要清空目录。

## 已得到的环境与网络证据

诊断于 2026-12-09 10:06:08–10:07:02 UTC 完成。独立入口退出 0，分组探针退出 1：PyPI 和 HF 数据组有合格源，HF 模型组未在限时内读满样本。A4000 1 区、driver 560，诊断实例已释放，运行 3 分钟、现金计费 ¥0.00。

- Python/Torch 候选已实际读到：`/root/miniconda3/envs/myconda/bin/python`，Python 3.11.13、Torch 2.6.0+cu124、Torchvision 0.21.0+cu124。系统 Python 与 Conda 根解释器不是这套 Torch 环境；下次实例仍应核验实际路径。
- USTC PyPI 入口的 2 MB 样本约 1.13 MB/s，实际跳转 TUNA；不能把入口名称当作独立物理线路。
- HF 数据镜像 2 MB / 6.316 秒成功；HF 模型镜像 64 KiB 成功，但 2 MB 在 12 秒只收 674,669 字节。
- 本次官方 HF、GitHub 仓库页和 Google Drive 模型页失败或超时；不能概括为无外网、必需 VPN，或所有请求都不可达。

完整模型与视频下载的校验仍是单独门槛。报告不含代理配置、内网 IP/DNS、账号或签名 URL。

## 模型和评测约定

| 项目 | 当前方案 |
| --- | --- |
| DefakerOne2 | `preview`；`configs/models/defakerone2_16gb.yaml`；8,388,608 总视频像素、2 FPS、最多 32 帧、BF16 |
| Native-Scale | 720p 检测权重；中心窗口目标 8 帧、2 FPS、BF16、SDPA |
| GenBuster 完整规模 / 首轮 | 4,800 真 + 5,000 AI / 5 真 + 5 AI |
| ViF 完整规模 / 首轮 | 3,502 真 + 3,502 AI / 5 真 + 5 AI |
| FilmBench 完整规模 / 首轮 | 9,213 AI / 10 条 AI 剧情；AI-only，只报检出率/漏检 |

`AIV_DATA_MODE=smoke` 先准备 30 条，完整规模不代表已下载。Defaker 当前不是完整论文路由/融合复现；Native-Scale 当前不检查长视频所有时刻。初始阈值 0.5；清单 `label` 是真值，输出 `label`/`pred_label` 是预测，`true_label` 是真值。错误和缺失不补成有效分数。10 条仅用于首轮部署检查，不能可靠排名。

## 版本、提交与持久目录

私有仓库：[HungriestFool/ai-video-detection-lab](https://github.com/HungriestFool/ai-video-detection-lab)。最新已知 checkpoint [`6c7b6b3`](https://github.com/HungriestFool/ai-video-detection-lab/commit/6c7b6b3)；接手读取最新 `main`。已上传的 v4 ZIP 对应源码提交 `31b12ec2ef642d26f5c4bdbdd6dac2bcad11e8aa`，SHA-256 `4fda7b1e6f38dc3a4ac2b2495607a7d78caa0f3f4969a518093338e630e0f8e5`，122,048 字节。

持久根为 `/mnt/AI_Video_Lab_20261209`：

| 相对路径 | 内容 |
| --- | --- |
| `bootstrap.log`、`bootstrap-result.json` | 模型批处理入口日志/根状态 |
| `submissions/<id>.json` | 固定提交的去重/结果收据 |
| `project/` | 上传源码 |
| `artifacts/runs/<jobid>/` | 阶段状态、日志、测速、预检和 `baseline/` |
| `artifacts/models/`、`artifacts/data/` | 可复用模型、视频和清单 |
| `artifacts/.cloud_job.lock` | 模型批处理互斥锁 |

运行源码和 venv 在 `/root/ai-video-runtime`；`/mnt` 不支持符号链接。已完成的 `baseline-v4-20261209-01` 因旧锁失败，重复启动由 submission 去重跳过，不能复用。`network-diagnosis-20261209-01` 是已完成的独立诊断，也不能当作推理完成。尚无 `baseline-v4-20261209-02` 启动证据。

v4 新提交会先把根结果写为 `running`，最终记录至逐 submission 收据。按 ID、hash、时间和 run 状态核对；旧 v3 根结果可能残留。处理旧锁前确认其任务已停止，重命名保留证据，不删除活跃锁。先前 v2/v3 均为环境/下载失败、0 推理，旧实例已释放。

## 正常入口与复核命令

现有完整入口参数仍保留以下配置，但本阶段先完成 Defaker 的 10 条，不必等待整套流程：

```bash
AIV_DATA_MODE=smoke
AIV_PROBE_DOWNLOAD_SOURCES=1
AIV_REUSE_IMAGE_TORCH=1
AIV_DEFAKER_CONFIG=configs/models/defakerone2_16gb.yaml
```

正式批处理由平台正常入口调用 `launch_bundle.sh BUNDLE.zip EXPECTED_SHA256 PERSISTENT_PROJECT_ROOT`，设置唯一新 `AIV_SUBMISSION_ID`。已有环境与本地权重就绪后，在实际项目目录单独运行 Defaker 的接口为：

```bash
DEFAKER_PYTHON_EXECUTABLE src/aidetect/models/defakerone2.py \
  --config configs/models/defakerone2_16gb.yaml \
  --model-path VERIFIED_LOCAL_MODEL_DIRECTORY \
  --manifest VERIFIED_CLOUD_MANIFEST.jsonl \
  --output NEW_PREDICTIONS.jsonl
```

先以另一个输出文件加 `--limit 1` 做预检；通过后再跑 10 条。上面的路径占位符必须替换为实际已校验位置。结果评测无需 GPU：

```bash
python3 scripts/evaluate.py \
  --manifest VERIFIED_CLOUD_MANIFEST.jsonl \
  --predictions defakerone2=NEW_PREDICTIONS.jsonl \
  --outdir NEW_EVALUATION_DIRECTORY
```

## 授权与限制

用户已授权租卡、付款、扩盘、建仓及多租小卡。先核对已有资源，避免重复执行；多卡显存不能直接相加，须有经验证的任务并行或模型切分支持。SSH 仍未连通，Jupyter 页被浏览器安全策略拒绝，禁止代理、转发或替代 URL 绕过；继续正常平台批处理。

仓库不放凭据、代理/内网信息、账号数据、签名 URL、原始模型或视频。13 项本地测试通过不代表 GPU 成功。每有新证据更新 STATUS 并同步同一仓库，保留真实退出码、有效/预期预测数、失败数和实际配置；没有结果就明确记录尚未完成。
