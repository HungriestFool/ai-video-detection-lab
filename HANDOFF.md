# 接手说明

先读最新 [STATUS.md](STATUS.md)，再核对矩池云实时资源和提交收据。**截至 2026-12-09 11:01 UTC（北京时间 19:01）：新 ModelScope 实例 `wLgevX` 已创建、最新 UI 为启动中；原 A4000 `ZNNk5a` 仍保留。两条路线尚无完整主权重校验或模型预测，不能报告准确率。**

## 当前运行中的任务

新提交 `AIV_MS_SUBMISSION_ID=20261209-ms-01` 使用独立入口 `scripts/run_modelscope_baseline.sh`。新实例选择 1 区 A4000、driver 580、PyTorch 2.6 / CUDA 12.4；实际环境待日志核验。顶层日志 `/mnt/AI_Video_Lab_20261209/modelscope-first-launch.log`；结果目录 `modelscope-baseline-20261209-ms-01/`，含 `status.json`、`weight-progress.jsonl`、`weight-receipt.json`、`first10/`。不要重复此 submission 或删除其目录。

已上传源码包 `ai_video_detection_lab_modelscope_v6.zip`（21 文件、70,270 字节），SHA256 `babc9dccf8242adb0c2e329e64c6b91bf8f56f773a41b4e7cca970becf36d470`。启动文件 `modelscope_v6_entrypoint.sh` 的 SHA256 为 `115ffc306b664f5e31b510e19c002eff86ee3efaa3305a70583c15ff64c0c8ab`。这版只包含首个模型的必要运行源码，不能据此认为 Native 新 setup 已在云端。

以下为暂时保留的旧 HF 任务：

- Submission：`defaker10-v5-20261209-01`；run：`20261209T102034Z-37`。
- 原实例：1 区 A4000 16GB，平台显示 driver 560，PyTorch 2.6 / CUDA 12.4 镜像。
- 已确认环境：Python 3.11.13、Torch 2.6 / Torchvision 0.21、Transformers 5.2，Qwen 类及 CUDA 检查通过。
- 当前阶段：HF 主权重下载。已观察约 767 MB → 831 MB 增长；8/9 不是权重字节完成 89%，也不是模型已加载。
- 当前输入：`/mnt/AI_Video_Lab_20261209/artifacts/data/manifests/prestaged-genbuster10.jsonl`，10 条已在云端验证。

**旧 HF 任务暂时保留。** 新 ModelScope 路线采用独立入口、提交标识和输出位置，不覆盖原下载、部分文件或收据。

## 紧接着要做的事

先回读新实例日志，确认源码校验、环境安装及国内源真实字节进度。原 HF 临时文件在此前增长到约 831 MB 后，后续观测尚无进一步增长；不要仅凭进程仍在或文件计数 8/9 判断它持续有有效吞吐。

执行顺序是：**主权重到本地 SSD → 完整模型校验 → 单条预检 → GenBuster 10 条预测 → 若云端 30 条全部校验完成，再跑 30 条 → 独立 `models-ms` 副本**。旧任务保留期间，依据各自真实日志判断进度。

### ModelScope 已有证据

固定大权重下载 URL：

```text
https://modelscope.cn/api/v1/models/DanceText/DefakerOne2/repo?Revision=04557b12c4676fbeebded6fbbe1fd5173050ba50&FilePath=preview%2Fmodel.safetensors
```

- 大小：**4,426,558,864 字节**。
- SHA256：`1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c`，与现有 HF catalog 一致。
- 固定 commit 的官方元数据返回 200；本地 64 KiB 请求返回 206，最终域名 `modelscope.cn`，无重定向。这不是 GPU 持续下载速度证明。
- 八个 preview 文件均已核对对应。计划仅从 ModelScope 下载大权重，另外七个 preview 文件和 README 从已完成的 HF 文件复制，最终仍用现有九文件 catalog 校验。
- README 两边不同；不可替换成 ModelScope README。也不要下载整个当前 preview 目录，它包含本轮不需要的额外头文件。

证据位于项目上一级 `deployment_evidence/modelscope-defaker2/`：`files-weight-pinned.json`、`preview-range-check.json`、`preview-hf-comparison.json`。普通搜索与 DeepSeek 补搜本轮均已成功。

## 三套数据的交接状态

**本地既定 30 条全部完成下载和逐文件校验。** 当前云端只有 GenBuster 10 条确认完成校验。ViF 约 1.23 MB ZIP 的 UI 上传已完成，但云端 SHA 尚未读取；FilmBench 的 9 分片浏览器上传已取消，云端未就绪。十余分钟仅传输前两片约 4 MB，后续改由 GPU 从 HF-Mirror 直接下载 FilmBench，避免浏览器中转大文件。

| 数据集 | 样本与本地视频字节数 | 可上传产物 |
| --- | --- | --- |
| GenBuster-mini | 5 真 + 5 AI；已在云端使用 | `genbuster-smoke10-verified.zip` |
| ViF-CoT-4K | 5 真 + 5 AI；1,217,184 字节 | `vif-cot-smoke10-verified.zip` 已上传，云端校验待确认 |
| FilmBench | 10 AI；150,029,032 字节 | 本地完整 ZIP 与 9 分片保留；上传已取消，改为 GPU 直接下载 |

产物目录为 `/workspace/shared/ai_video_transfer`。其中 `all-smoke30-verified.manifest.jsonl` 合并了既定 30 条，另有 20 条新增数据清单、相对路径版本和逐包收据。绝对路径统一指向 `/mnt/AI_Video_Lab_20261209/artifacts/data`。

`stage_smoke30.py` 已用本地实际 30 条及 FilmBench 分片重组验证通过；这保留了重组能力，不表示仍继续上传分片，也不表示云端已经完成。ViF 使用固定 ZIP 成员 CRC32 并记录完整单文件 SHA256；没有下载和验证整个 1.29 GB ZIP。FilmBench 对照官方离线 catalog 的逐文件大小与 SHA256，已不再是仅有元数据。具体收据随包保留。

## 第二模型与评测约定

Native-Scale 私有离线源码包及 hash 已备好，setup 尚未部署，GPU 前向和正式预测均未完成。后续接上已准备的 720p 检测权重与固定基础配置。

Defaker 使用 `configs/models/defakerone2_16gb.yaml`：8,388,608 总视频像素、2 FPS、最多 32 帧、BF16。该配置降低空间预算，不代表完整论文复现。两模型最终读取同一份已验证的 30 条清单，共 60 条正式预测；先得到的 10 条属于部署检查。

清单 `label` 是真值，预测为 `pred_label`，`true_label` 保留真值；错误和缺失不填成有效分数。FilmBench 全为 AI，只报告检出率与漏检。结果用 `scripts/evaluate.py` 生成，尚无有效预测时不报告准确率。

## 目录、授权与限制

私有仓库：[HungriestFool/ai-video-detection-lab](https://github.com/HungriestFool/ai-video-detection-lab)。读取最新 `main`，不要把旧 v5 代码包当作当前新增脚本已经部署。

持久根为 `/mnt/AI_Video_Lab_20261209`。当前日志、状态和结果在 `artifacts/runs/20261209T102034Z-37/`，视频在 `artifacts/data/`；原模型下载在 `artifacts/models/`。新 ModelScope 模型使用独立 `models-ms` 副本；运行环境与大文件下载优先本地 SSD，不能在不支持符号链接的 `/mnt` 上创建 venv。

用户已授权租卡付款、扩盘、建仓和多租卡。保留真实退出码、样本数、失败数及 hash 收据，不覆盖旧结果。继续正常平台批处理；SSH 未连通，Jupyter 的安全拒绝不得通过代理、转发或替代 URL 绕过。仓库只放代码、配置和脱敏证据，不放凭据、原始模型或视频。
