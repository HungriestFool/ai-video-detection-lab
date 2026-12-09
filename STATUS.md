# 当前进度

更新日期：2026-12-09（Asia/Shanghai）。这是接手时的状态快照；云端日志优先于本文，不能据此推断任务仍在运行。

## 当前结论

**已读取 v3 远端日志：Python 探测成功执行，但现有系统/Conda 解释器只有 3.8/3.9；下载约 21.3MB 的 uv 时多次 read timeout，尚未安装模型环境，0 条预测。A30 已确认释放，本次运行 15 分钟；当前没有其他本任务 GPU 在运行。**

| 项目 | 已知状态 |
| --- | --- |
| 本次任务硬件 | 1 区 A30，24GB，平台显示驱动 470；已确认释放，本次 15 分钟、0 条预测 |
| 基础镜像 | PyTorch 1.12.1 / CUDA 11.3；实验不直接使用此旧 Python/Torch 环境 |
| v3 环境实际进度 | 已探测系统 Python 3.8.10、Conda 3.9.12/3.9.13，均不满足 3.11–3.13；官方 `files.pythonhosted.org` 的 uv 下载 read timeout，未进入 Python 3.12 或模型环境安装 |
| Defaker 配置 | `configs/models/defakerone2_16gb.yaml`；BF16、2 FPS、最多 32 帧、总像素预算 8,388,608；当前 24GB 卡继续采用此保守配置 |
| Native-Scale 配置 | 720p 专用权重、中心窗口目标 8 帧、2 FPS、BF16、SDPA |
| 重启行为 | 外层入口即使安排退出 0，平台仍出现重复启动；不能把这个安排视为有效的防重启措施。4 小时上限也不能替代停止平台重复任务 |
| GitHub | 私有仓库 [HungriestFool/ai-video-detection-lab](https://github.com/HungriestFool/ai-video-detection-lab) 首次完整同步已验证：31 个文件已推送 `main` |

驱动与安装包组合做过官方元数据/接口核对，**本次 A30 没有进入 CUDA 检查或模型前向**。其他文档中的 A40、A4000、A6000 等记录属于早期实例或示例。

GitHub 首次完整同步提交为 [`5bc8a3bd6e677e5c5001db42b3485fa9b710c4af`](https://github.com/HungriestFool/ai-video-detection-lab/commit/5bc8a3bd6e677e5c5001db42b3485fa9b710c4af)，包含 31 个文件。已通过远端 `fetch_file` 核验 `STATUS.md`、`HANDOFF.md`、`scripts/cloud_job.sh` 和 Native-Scale 适配器与当时本地文件逐字一致。

更早的 `603c0dbb9ec3218a9d1c714f918a93183eeb0c2e` 只有 README。**接手时先读 `main` 分支最新的 `STATUS.md`，不要仅依赖初始提交或固定的历史快照。** 本次状态更新将由后续提交保存；完整同步成功不代表云端实验完成。

本次证据为已下载的 `deployment_evidence/a30_v3_bootstrap.log`（项目上一级，原始证据不随代码提交）。v3 出现四个启动时间：2026-12-09 **09:06:19、09:11:29、09:14:53、09:19:29 UTC**，对应北京时间 **17:06:19、17:11:29、17:14:53、17:19:29**。前三次后有 read timeout；最新可见片段已到第四次解释器探测。不要据此补写后续完成状态。

## 已部署代码指纹

### 待部署的后续源码

当前源码已增加三组七条渠道的 GPU 实例限量测速、分别选择包/模型/数据端点、预装 Torch 2.6/vision 0.21 的显式复用分支，以及 `AIV_SUBMISSION_ID` 持久去重。同一 ID 的平台重启会跳过执行，重新尝试必须使用新 ID。还保存了从官方接口获取的 Defaker 元数据快照，允许校验基准离线使用；镜像不提供新的 hash 基准。

上述路径已经过离线功能、语法和 13 项本地测试检查；启动器回归测试在测试副本中仅替换不可写的 `/mnt` 路径前缀。**这些更改尚未在新的 GPU 实例验证，不能把它们当成已解决的部署结果。**

### 历史云端版本 v3

- 部署包：v3，29 个文件，83,665 字节。
- ZIP SHA-256：`555e0b87a730c44c0729e836323751949bc66c794d5bf69abe82cf094a02d95d`。
- `HANDOFF.md` 与本文件在上传 v3 后补充，不属于该 ZIP 的 29 个文件。
- 最新仓库内容与已部署 ZIP 可能不同；核对 `source-manifest.json` 后再判断远端实际运行版本。

## 现有文件位置

实验持久目录：`/mnt/AI_Video_Lab_20261209`。

| 相对实验目录的路径 | 内容 |
| --- | --- |
| `bootstrap.log` | 上传包校验、启动与外层错误日志 |
| `bootstrap-result.json` | 可能是前一轮残留；须将 `ended_at_utc` 与本次启动时间、最新 run/status 对齐，不能单凭此文件判断最新任务 |
| `project/` | 上传包解压的项目 |
| `artifacts/runs/<jobid>/status.json` | 任务阶段、状态、退出码与路径 |
| `artifacts/runs/<jobid>/job.log`、`events.jsonl` | 安装、下载和执行日志 |
| `artifacts/runs/<jobid>/python-discovery.json`、`torch-profile.json` | 解释器探测和实际安装分档 |
| `artifacts/runs/<jobid>/preflight-*.json` | 环境及 GPU 预检 |
| `artifacts/runs/<jobid>/baseline/` | 两模型预测、预检、状态与评测报告 |
| `artifacts/models/`、`artifacts/data/` | 可跨实例保留的模型和数据 |
| `artifacts/.cloud_job.lock` | 运行互斥锁；先核实旧任务已结束，才能处理遗留锁 |

运行副本位于 `/root/ai-video-runtime/projects/<jobid>`。虚拟环境和上游代码在本地运行盘；`/mnt` 不支持符号链接，不在那里创建 venv。

## 已验证与待验证

已验证：公开代码/权重入口与固定 revision；数据元信息及下载校验规则；清单/指标测试；模型适配器 CPU 接口与脚本语法；失败预测不计为成功；v3 对缺少 pip 的解释器探测和标准库 uv bootstrap 的针对性修复。

Native-Scale 720p 应急副本已在本地完整下载：1,337,515,374 字节；SHA-256 为 `1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d`，396 个 ZIP 成员 CRC 全部通过。该散列为本地计算值，不是作者公布的签名；它不能证明远端已经收到文件。

当前已证实：远端源码运行、Conda 路径探测和不满足版本的判定均已执行；A30 已释放；GitHub 首次完整代码同步及关键文件回读核验完成。待验证：下一实例的可用 Python、下载源测速、两套环境安装、模型和全量数据下载、两次单条推理、60 条正式预测与报告。尚未开始微调。

## 已知失败和阻塞

1. v2 在 A4000 的 `select_python` 阶段因缺少 pip 失败，产生 **0 条预测**。v3 的 Conda 探测已在远端实际执行；本次 A30 镜像只有旧解释器，随后下载 uv 超时，仍为 **0 条预测**。
2. 当前执行环境的 SSH 直连有 DNS 失败，现有网络代理未完成握手。这不能归因为矩池云认证失败。现阶段使用平台正常容器入口批处理。
3. Jupyter 页面被浏览器安全策略拒绝。不得使用代理、转发、替代 URL 或隐藏通道绕过该限制。
4. GitHub 登录、建仓和首次完整同步均已完成并核验。后续继续向同一私有仓库同步进度，不再视其为当前阻塞。

## 下一步建议

本次 A30 已释放。下一次选择已带 Python 3.11 的镜像；此前观察到的 A4000 / driver 580 / PyTorch 2.6 / CUDA 12.4 镜像可作为候选，租用前核实实际可用性与解释器。v3 已能探测 Conda 路径，采用满足版本的现成解释器可避免额外 uv 下载。**这只减少一个已知失败点；模型、PyTorch 和数据等大文件的远端网络下载仍未验证，不能宣称网络问题已解决。**

用户新增要求：允许多租小卡；需要先确认实际多 GPU/独立任务兼容性，不能直接把多张卡的显存相加。下一实例上应先对不同下载源做实际测速，再选择速度最快且内容相同、可核对校验值的源。**测速、源选择与多卡部署均尚未完成。**

当前没有本任务 GPU 实例运行。下载测速脚本已准备并通过离线检查，尚未在 GPU 实例执行测速。下一次入口应显式设置 `AIV_SUBMISSION_ID`、`AIV_PROBE_DOWNLOAD_SOURCES=1` 和 `AIV_REUSE_IMAGE_TORCH=1`；选择兼容的 Python 3.11 / Torch 2.6 镜像，避免再次从旧镜像引导。

接手顺序与可执行命令见 [HANDOFF.md](HANDOFF.md)。
