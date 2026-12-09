# 接手说明

先读 `main` 最新 [STATUS.md](STATUS.md) 和 [网络实测报告](reports/network-diagnosis-20261209.md)，再核对平台资源。**截至 2026-12-09 10:32 UTC（北京时间 18:32），v5 环境安装、Qwen 类导入及 CUDA 检查已通过，正在下载 Defaker 权重；显示 8/9 文件完成，4.43 GB 主权重尚未确认完整校验，0 条模型预测。** 不要沿用先前“安装依赖中”或“没有任务 GPU”的旧状态。

## 当前优先工作

1. 继续观察 `defaker10-v5-20261209-01`，实际 run 为 `20261209T102034Z-37`。10:23:13 UTC 已进入权重下载；下一步核对完整权重、1 条模型预检和 10 条正式预测。8/9 是文件数，不能当作大权重字节完成率。
2. `stage_genbuster_smoke.py` 已完成云端逐文件 SHA/标签校验，10 条清单已锁定；不要重复上传或重新下载这些输入。
3. 本次镜像 Torch 的 BF16 CUDA 和 torchvision CPU 探针均通过；完整权重与模型前向未完成。模型镜像 256 KiB / 30 秒测试通过，用时约 12.2 秒，不能将小样本成功视为完整 4.43 GB 权重可用。现有任务未确认结束前，不启动重复任务。
4. 首轮完成后补齐另外两个数据集样本与第二模型，达到共享 30 条、两模型共 60 条正式预测。完整混合数据下载和微调均放后续。

本地原始清单：`/workspace/scratch/614633324d6f/local-smoke-data/manifests/genbuster-mini/smoke10.jsonl`，SHA-256 `e32b197be3eb9c4afb69be5a01bd52e87cec6ab4c1df9ab285ee7bd75acd5baa`。数据 ZIP 为 **6,640,827 字节**，SHA-256 `13021f8f614465449838aabcdb5248777342895f684df499a137aa9d8d04e35f`；入口已在云端重新校验并生成 `artifacts/data/manifests/prestaged-genbuster10.jsonl`。

本地下载在 360 秒预算结束、开始 ViF 时退出 124，未完成 ViF/FilmBench。保留已有文件和下载收据，继续时不要清空目录。

FilmBench 的本地离线元数据实现已完成：`configs/filmbench-smoke10.catalog.json`（2,380 字节），登记 10 条预选视频、合计 150,029,032 字节。**这只是元数据，没有下载视频，也尚未部署到正在运行的 v5。** 后续源码可用 `--filmbench-catalog`，具体用法见 [docs/downloads.md](docs/downloads.md)；不要在旧 v5 中假定此参数已存在。

## 已得到的环境与网络证据

诊断于 2026-12-09 10:06:08–10:07:02 UTC 完成。独立入口退出 0，分组探针退出 1：PyPI 和 HF 数据组有合格源，HF 模型组未在限时内读满样本。A4000 1 区、driver 560，诊断实例已释放，运行 3 分钟、现金计费 ¥0.00。

- Python/Torch 候选已实际读到：`/root/miniconda3/envs/myconda/bin/python`，Python 3.11.13、Torch 2.6.0+cu124、Torchvision 0.21.0+cu124。系统 Python 与 Conda 根解释器不是这套 Torch 环境；下次实例仍应核验实际路径。
- USTC PyPI 入口的 2 MB 样本约 1.13 MB/s，实际跳转 TUNA；不能把入口名称当作独立物理线路。
- HF 数据镜像 2 MB / 6.316 秒成功；HF 模型镜像 64 KiB 成功，但 2 MB 在 12 秒只收 674,669 字节。
- 本次官方 HF、GitHub 仓库页和 Google Drive 模型页失败或超时；不能概括为无外网、必需 VPN，或所有请求都不可达。

完整模型与视频下载的校验仍是单独门槛。报告不含代理配置、内网 IP/DNS、账号或签名 URL。

**v5 新增实测**：包源选择清华（2 MB 样本 1.483 MB/s），模型镜像完整取得 256 KiB（约 12.2 秒、21.5 KB/s）；新规则不是静态报告中的旧 2 MB / 12 秒测试。Python 3.11.13、Torch 2.6 / Torchvision 0.21、Transformers 5.2 的 Qwen 类与 CUDA 检查通过，`bf16_cuda_probe_passed=true`、`torchvision_cpu_probe_passed=true`。依赖已安装完成，10:23:13 UTC 转入权重下载；截至 10:32 UTC，4,426,558,864 字节主权重尚无完整校验或模型前向完成证据。

日志出现 egress 额度预警，但目前尚未观察到硬性网络拒绝；归属及影响未确认，**不能归因为用户矩池云配额耗尽**。接手保留当前下载和收据，依据后续实际传输/错误记录判断，不仅凭提示作结论。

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

私有仓库：[HungriestFool/ai-video-detection-lab](https://github.com/HungriestFool/ai-video-detection-lab)。v5 checkpoint 为 [`319cbbad1c930e9894248519701d1f601dfe6a25`](https://github.com/HungriestFool/ai-video-detection-lab/commit/319cbbad1c930e9894248519701d1f601dfe6a25)；接手读取最新 `main`。已上传 v5 ZIP：**42 文件、139,456 字节**，SHA-256 `113f8added93d918c143826dd04c80c49d21348a4cda73139c9fff103a652d4d`。

持久根为 `/mnt/AI_Video_Lab_20261209`：

| 相对路径 | 内容 |
| --- | --- |
| `bootstrap.log`、`bootstrap-result.json` | 模型批处理入口日志/根状态 |
| `submissions/<id>.json` | 固定提交的去重/结果收据 |
| `project/` | 上传源码 |
| `artifacts/runs/<jobid>/` | 阶段状态、日志、测速、预检和 `baseline/` |
| `artifacts/models/`、`artifacts/data/` | 可复用模型、视频和清单 |
| `artifacts/.cloud_job.lock` | 模型批处理互斥锁 |

运行源码和 venv 在 `/root/ai-video-runtime`；`/mnt` 不支持符号链接。旧 v4 锁失败实例和独立诊断实例均已释放。当前任务是 **`defaker10-v5-20261209-01`**、run **`20261209T102034Z-37`**：A4000，1 区，16GB，平台显示 driver 560，PyTorch 2.6 / CUDA 12.4 镜像，环境就绪、权重下载中。

入口新提交先将根结果写为 `running`，最终记录至逐 submission 收据；按 ID、hash、时间和 run 核对。10:20:34 UTC 已归档旧锁 `20261209T091929Z-20` 至 `stale-lock-20261209T091929Z.json`；对应旧 A30 已确认停止。入口只允许该前缀，其他锁保留不删。

## 正常入口与复核命令

本次已提交的入口参数如下，**不要原样再次提交**：

```bash
AIV_SUBMISSION_ID=defaker10-v5-20261209-01
AIV_MODELS=defakerone2
AIV_INPUT_MANIFEST=/mnt/AI_Video_Lab_20261209/artifacts/data/manifests/prestaged-genbuster10.jsonl
AIV_PYTHON=/root/miniconda3/envs/myconda/bin/python
AIV_PROBE_DOWNLOAD_SOURCES=1
AIV_REUSE_IMAGE_TORCH=1
AIV_DEFAKER_CONFIG=configs/models/defakerone2_16gb.yaml
```

`AIV_INPUT_MANIFEST` 使用已上传清单并跳过数据集下载；`AIV_MODELS=defakerone2` 避免等待另一模型。平台入口调用 `launch_bundle.sh BUNDLE.zip EXPECTED_SHA256 PERSISTENT_PROJECT_ROOT`。仅在确认当前任务已结束且确需重试后，才用唯一新 submission。已有环境和权重就绪时，单独运行 Defaker 的接口为：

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

仓库不放凭据、代理/内网信息、账号数据、签名 URL、原始模型或视频。本地测试通过不代表 GPU 成功。每有新证据更新 STATUS 并同步同一仓库，保留真实退出码、有效/预期预测数、失败数和实际配置；没有结果就明确记录尚未完成。
