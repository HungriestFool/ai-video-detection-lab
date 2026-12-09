# 云端部署与检查

## 连接方式与当前边界

交互式开发优先 SSH：适合上传代码、使用持久终端、记录日志和执行相同实验。浏览器适合登录平台、选择实例、查看状态以及使用平台明确提供的任务入口。若当前执行环境无法访问 SSH 或 Jupyter，不通过代理、转发或替代域名绕过访问限制。

本项目准备了平台批处理方式：将代码通过矩池云支持的文件上传/网盘入口放到实例可见路径，由平台启动脚本执行，结果写回持久盘。任务成功或失败后，由平台的任务结束策略释放实例。**有启动脚本或租到了卡不等于模型已跑通**；以持久盘中的预检、下载校验、逐条预测、指标和退出状态记录为准。Python 解释器缺失、下载失败或推理失败均应产生明确失败状态，不写成功报告。

## 推荐目录

当前网盘 `/mnt` 不支持符号链接。虚拟环境、源码副本和需要链接的依赖放本地 SSD，权重、数据和结果放持久盘。目录可以通过任务入口的参数覆盖；以下是一个具体约定：

| 内容 | 路径示例 | 用途 |
|---|---|---|
| 上传的项目 | `/mnt/ai-video-detection-lab` | 平台可见的源码入口 |
| 运行中的源码 | `/root/ai-video-runtime/project` | 本地 SSD 上运行，安装 vendor 代码 |
| Defaker 环境 | `/root/ai-video-runtime/venvs/defakerone2` | 普通 venv，可创建链接 |
| CV 环境 | `/root/ai-video-runtime/venvs/native_scale` | 避免依赖相互覆盖 |
| 模型 | `/mnt/ai-video/models` | 跨实例保留权重 |
| 数据 | `/mnt/ai-video/data` | 保留原数据与样本清单 |
| 本次输出 | `/mnt/ai-video/runs/<run_id>` | 预检、日志、预测和指标 |

不要把包含 SSH 私钥、访问 token 或浏览器 cookie 的目录加入项目、上传包或结果日志。预检脚本不读取或打印环境变量，不读取身份凭据。

## 第一阶段：无权重的预检

在实际运行源码目录执行，替换运行结果目录：

```bash
python3 scripts/preflight.py \
  --project-root /root/ai-video-runtime/project \
  --models-root /mnt/ai-video/models \
  --data-root /mnt/ai-video/data \
  --results-root /mnt/ai-video/runs/first-run \
  --require-gpu \
  --output /mnt/ai-video/runs/first-run/preflight-before.json
```

预检记录 Python、系统、GPU 名称/显存/驱动/算力版本、磁盘空间和文件系统、FFmpeg/ffprobe、已安装包。它不会下载模型。`--min-free-gib 30` 可以增加空间门槛；该值检查每个目录所在磁盘，不能代替平台的网盘配额信息。缺少 FFmpeg 时记录不可用；Defaker 使用 PyAV 解码，但后续数据检查或 CV 管线可能需要 FFmpeg。

实际选择与运行状态以 `STATUS.md` 和本次预检文件为准。优先选预装 Python 3.11 的兼容镜像，避免为了引导 Python 增加海外下载。Torch wheel 自带 CUDA 运行库，基础镜像的 CUDA toolkit 版本不必与之完全相同；最后以安装后 CUDA 小矩阵运算和模型前向结果确认可用性。

## 第二阶段：安装独立环境

```bash
DEFAKER_VENV=/root/ai-video-runtime/venvs/defakerone2 \
  bash scripts/setup_defakerone2.sh
```

脚本推荐 Python 3.12，但兼容 3.11-3.13。若机器上需要指定 Python，用 `DEFAKER_PYTHON=/path/to/python3.12`。不要把这个虚拟环境放到 `/mnt`。

主要版本已从 PyPI 的对应发布元数据核查：Torch 2.9.0、TorchVision 0.24.0、Transformers 5.2.0、Accelerate 1.12.0、PyAV 16.0.1、NumPy 2.2.6、Pillow 11.3.0、PyYAML 6.0.3 均有 Python 3.11 的兼容 wheel 或通用 Python wheel。Torch 使用官方 cu128 源。Transformers **5.2.0 发布包内实际包含 `Qwen3_5ForConditionalGeneration`、`Qwen3VLProcessor` 和 `logits_to_keep` 接口**；没有使用仅在主分支存在的类名。

安装后用该环境重新预检：

```bash
/root/ai-video-runtime/venvs/defakerone2/bin/python scripts/preflight.py \
  --project-root /root/ai-video-runtime/project \
  --models-root /mnt/ai-video/models \
  --data-root /mnt/ai-video/data \
  --results-root /mnt/ai-video/runs/first-run \
  --check-runtime --require-gpu \
  --output /mnt/ai-video/runs/first-run/preflight-after.json
```

`--check-runtime` 真实导入 Qwen3.5 类，并执行一个很小的 CUDA 矩阵运算。它不下载权重，不能代替真实视频前向推理。初次部署不应直接跳到长训练任务。

## 第三阶段：下载和验证 Defaker 权重

```bash
/root/ai-video-runtime/venvs/defakerone2/bin/python scripts/fetch_defaker_weights.py \
  --dest /mnt/ai-video/models/defakerone2
```

只下载 `qcf568/DefakerOne2` 固定 revision `00111bb17f534a42fa66ccd07bb82390a0019174` 的 **preview 子目录和根目录的说明/许可证文件**，不会同时下载 release。使用公开下载，不传入账户 token。

该版本 `preview/model.safetensors` 为 **4,426,558,864 字节**，官方 LFS SHA-256 为：

```text
1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c
```

完整所选文件总计约 4.45GB。脚本从 pinned revision 的官方元数据读取每个文件的大小和 hash；LFS 文件核对 SHA-256，其余文件核对 Git blob SHA-1，并为全部本地文件额外计算 SHA-256。下载和校验结果写入 `download_manifest.json`。下载目录使用普通文件，拒绝已有符号链接。

下载中断时保留目标目录和它的 `.cache/huggingface` 元数据，重新执行同一命令即可续传；不要清理未完成下载文件。完整性不符时会明确失败，可用 `--force-redownload` 从相同 revision 重下。只查看下载计划用 `--dry-run`；只根据保存的清单做离线 hash 校验用 `--verify-only`。后者会读取所有模型字节，因此会产生几 GB 的磁盘读取，不会产生模型下载。

## 第四阶段：先单条，再固定清单

首先使用公共样本清单运行 1 条，检查处理器输入、评分、峰值显存和警告；然后用单独的结果文件运行两个模型的相同样本清单。单条与完整清单不要复用同一个输出文件，因为 run key 包含样本集合。

```bash
/root/ai-video-runtime/venvs/defakerone2/bin/python src/aidetect/models/defakerone2.py \
  --config configs/models/defakerone2.yaml \
  --model-path /mnt/ai-video/models/defakerone2/preview \
  --manifest /mnt/ai-video/data/manifests/smoke.jsonl \
  --output /mnt/ai-video/runs/first-run/defakerone2-one.jsonl \
  --limit 1
```

批量推理和统一评测由 `scripts/run_baselines.sh` 负责；以它的参数为准。模型/数据目录须与下载时一致。不要仅依据进程启动日志宣布任务成功：应检查每条结果的 `error`、输出条数与清单一致性、真假标签方向、格式告警以及评测脚本的独立真值。

当前 Defaker 适配器是 video-only 基线，默认 2 FPS、最多 32 帧、BF16、SDPA。它输出 Real/Fake 的条件分数，尚未实现完整论文的 entropy-routing。显存不足可降低 `--max-video-pixels`，但应重新命名配置/运行并保留这项变化。有关评分含义和微调边界，见 `docs/defakerone2.md`。

## 复现实验需要保留的文件

保留代码 commit/内容 hash、预检前后文件、权重下载清单、数据下载/选择清单、实际使用的配置、逐条预测 JSONL、指标 JSON、安装/推理日志和任务退出状态。云端批处理入口必须在最终退出前把状态写到持久盘；若整个实例启动失败，应从平台任务状态识别失败，不能凭本地生成的脚本推断云端已执行。

## 平台启动入口

把项目 ZIP 与 `scripts/launch_bundle.sh` 通过平台网盘界面上传到同一实验目录。实例的入口命令调用：

```bash
#!/bin/bash
export AIV_SUBMISSION_ID=UNIQUE_SUBMISSION_ID
bash /mnt/EXPERIMENT/launch_bundle.sh \
  /mnt/EXPERIMENT/ai_video_detection_lab.zip \
  VERIFIED_BUNDLE_SHA256 \
  /mnt/EXPERIMENT
```

替换路径、SHA256 与本次提交唯一的 `AIV_SUBMISSION_ID`。启动器先在 `submissions/<id>.json` 原子登记本次提交，再检查上传包、解压并运行 `cloud_job.sh`。平台即使重启同一入口，相同提交 ID 也不会重复执行下载或实验；修复后主动重新运行时使用新 ID。不要把返回 0 的“跳过重复提交”当成实验成功，要读该 ID 对应的原始结果。

默认准备两套完整混合数据和 10 条 FilmBench，每次实际执行上限四小时。日志在 `bootstrap.log` 和 `artifacts/runs/<run_id>/job.log`；详细状态在对应 `status.json`，启动器结果在 `bootstrap-result.json` 和提交收据中。已观察到平台会多次重启退出的入口，仅写 `exit 0` 不能防止重复执行；应使用上述持久提交记录，并在平台确认实例最终释放。

已观察到的当前存储套餐有效期为 2027-01-08，自动续费关闭。到期前应备份需要长期保存的结果或手动续期；重跑前先确认目录仍可用。

### 原始接口来源

- [DefakerOne2 固定权重目录](https://huggingface.co/qcf568/DefakerOne2/tree/00111bb17f534a42fa66ccd07bb82390a0019174)
- [固定 revision 的文件大小与 LFS hash 元数据](https://huggingface.co/api/models/qcf568/DefakerOne2/revision/00111bb17f534a42fa66ccd07bb82390a0019174?blobs=true)
- [Hugging Face 下载文档](https://huggingface.co/docs/huggingface_hub/guides/download)
- [Transformers 5.2.0 发布信息](https://pypi.org/project/transformers/5.2.0/)
- [Qwen3.5 在 Transformers 5.2.0 的实现](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
- [PyTorch 官方版本与安装配对](https://pytorch.org/get-started/previous-versions/)
