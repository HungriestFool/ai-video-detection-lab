# 接手说明

先读 [STATUS.md](STATUS.md)。这是已取得第一模型实测结果、第二模型尚未完成的可续接实验项目；小样本结果不能视为总体准确率。用户已经授权矩池云租卡付款、扩盘、必要时多卡、GitHub 建仓和持续更新，无须重复请求这些授权。

## 最后已知状态与当前限制

**2026-12-09 12:40:23 UTC / 北京时间 20:40:23 更新：** 扩展修复已提交，云端 `expanded-20261209-ms-03-r1/` 与状态文件已出现；仅确认已接收、初始化中，不代表新增数据下载、权重校验或推理完成。源码 ZIP 为 198,426 字节，SHA256 `a365bbfe361a47eae539a2a06af2785256c84c4427dc01a59758b31e55eddc1a`；源码包及私有传输描述均在 UI 确认 2/2 上传完成，修复触发文件随后上传。

Native 四个标准 safetensors 分片、索引和校验证明已保存，CPU 加载器对 392 个张量逐位验证一致；真实 GPU 加载和前向仍未验证。恢复流程已将首次 Native 尝试设置为允许传输，先处理有时效的模型传输，再准备扩展数据；相关传输有效期截至约 13:32 / 13:36 UTC，接手应核验实际状态，不将私有地址或令牌写入仓库。

2026-12-09 **12:01 UTC / 北京时间 20:01**：控制连接已恢复，`Zrm7EN` 仍在运行。已回读 MS-03 和 comparison 的实际结果；初始比较任务于 **11:58:14 UTC** 以 `partial_or_failed` 结束，不能写成仍在执行原始比较任务。

**历史部署检查已完成 30/60 条预测**：Defaker30 共 30 条有效预测、0 条运行错误，GenBuster 10/10、ViF-CoT 9/10（1 条 AI 漏检）、FilmBench 检出 8/10（2 条 AI 漏检）。总计 27/30 正确仅是本次固定小样本结果，不能据此推断真实短剧泛化准确率。详见 [正式 30 条报告](reports/defaker30-20261209.md)。用户已将后续正式基线扩为 300 个不同视频、600 条预测，尚不能报告新批次已完成。

额外首批 GenBuster10 也已完成：5 真、5 AI 全部判断正确，不能与正式 GenBuster10 重复计为新测试样本。首批视频均为 121 帧、24 FPS，约 5.04 秒；抽取 10 帧，平均单条 2.187 秒（2.006–2.742 秒），PyTorch 峰值显存分配约 4.837 GiB。详见 [首批 10 条报告](reports/first10-genbuster-20261209.md)。

Native 环境安装已成功，GPU 直连作者 Drive 地址曾连接 90 秒收到 0 字节并报 `URLError: [Errno 99] Cannot assign requested address`。随后已通过云浏览器重新完整下载并校验本地权重，位于 `/workspace/shared/ai_video_transfer/Qwen2.5ViT-720p.verified.pth`，1,337,515,374 字节，SHA256 为 `1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d`。12:08 UTC 启动专线 2 上传，12:15 只显示 1%；12:19 另一线路的 1 MiB 测试显示 100% 但未确认完成。完整 Native 权重仍未确认到云端，没有有效 Native 预测。环境为 PyTorch 2.6.0+cu124、Transformers 5.27.0；真实 GPU 前向兼容仍待验证。

12:15 UTC 曾实际读到监督器等待修复、剩余 1,678 秒，对应截止约 **12:43 UTC / 北京时间 20:43**。本轮修复已于窗口内提交，12:40:23 UTC 新初始化状态出现；不能继续把监督器当作未使用的一次修复窗口。先回读 `expanded-20261209-ms-03-r1/status.json` 与 `session-20261209-ms-03/status.json`，勿重复租卡或重复提交。

本地临时工作区曾被重置，旧 Native 权重和旧视频转运副本确曾丢失；上述 Native 新副本现已重新下载校验，旧视频副本没有因此恢复。已从网盘 v8 ZIP 校验恢复 32 个脚本、源码和配置文件，重新下载真实结果证据。上一轮八文件检查点已提交 `95a8016d6c7fafbc429d2f29110e6c9c1c7f43a3`，tree 为 `08ed97a9162820702063059f99f5a3e5ca8092e4`。

## 最新实验要求与计数

后续正式基线改为**每模型、每数据集 100 条**。两个模型使用相同的 300 个不同视频：GenBuster 50 真 + 50 AI，ViF-CoT 50 真 + 50 AI，FilmBench 100 条 AI。离线目录 `configs/expanded300.catalog.json` 及 `.sha256` 已生成，290,438 字节，SHA256 为 `e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af`；视频总计 1,711,047,412 字节，保留原 30 条，新增 270 条约 1.55 GB 尚未云端下载。FilmBench 选取 50 个不同电影来源 × 2 个生成器，均为华语真人叙事片段，不是完整短剧。正式目标仍是 **600 条预测**，目录生成不等于视频已下载或实验已运行。

`scripts/prepare_expanded300.py` 已通过本地测试；Defaker 与 Native 的全帧覆盖脚本及适配器已完成 CPU 验证，没有新 GPU 推理结果。`run_expanded_evaluation.py` 与 `recover_modelscope_runtime.sh` 已随本轮修复包提交，当前仅确认初始化。每模型每集 100 条基线与全帧重检是否开始及完成，须读新目录日志和实际输出。

本批**先评测，不微调**。固定模型、阈值、采样和来源组；原 smoke30 保留为历史部署检查，不因扩大目标而修改其结果。若新清单重用旧视频，应明确标记重叠，只有核对相同运行配置与逐样本输出后才决定能否复用预测，不能直接把旧 30 条全部扣减新批次待办。

基线后对漏检 AI 做全帧覆盖的分段重检。每个可解码帧须进入至少一个片段输入，保存帧索引、片段范围、覆盖率和解码失败情况；不能仅因片段时间跨度覆盖了视频就声称全部帧参与推理。重检配置与视频级聚合规则均单独记录，baseline 与复检分目录保存，保留原始分数和运行错误。

仅对已知漏检 AI 的重检结果，只能说明这些案例的额外检出情况；不能推算整体准确率改善，也无法说明误报代价。若评估新分段方法的总体效果，须先冻结规则，再在包含真实视频的完整固定测试集上统一运行。任务清单以 [GOAL.md](GOAL.md) 与 [PLAN.md](PLAN.md) 为准。

## v8 部署身份

- 实例：`Zrm7EN`，1 区 RTX A4000 16GB，driver 580。
- 镜像：`Pytorch 2.6.0_cuda_12.4`，Python 3.11。
- 页面价格：¥1.35/小时。
- Submission：`20261209-ms-03`。
- 源码 ZIP：`ai_video_detection_lab_modelscope_v8.zip`，116,220 字节，32 文件。
- ZIP SHA256：`434e33488da620f01c227b42fb04d78f10e1b0baa32d75736478964ed9f5f911`。
- 入口：`modelscope_v8_entrypoint.sh`。
- 入口 SHA256：`f073ee8b8b6312c1a772f1afbc427c8e0f92daac3ea0f02ab64c7a4526c9dbe7`。
- 适配器修复文件 SHA256：`3514e9cda747eb44daecd34b64e8bf954ed14ebd6211d720362e2f0ee6483897`。

部署记录与入口位于 `deployments/modelscope_v8.json`、`deployments/modelscope_v8_entrypoint.sh`。代码修复提交：`f44c507a5bfd7f12e7b9ebc9de938d740008877e`，tree `1de8637d0a9405cb937a331982b3dd67b35e5136`。此文档提交可能更新 main，请以实际最新 main 为准。

## 云端目录

公共项目根：
`/mnt/AI_Video_Lab_20261209`

| 内容 | 项目根下相对路径 |
| --- | --- |
| 顶层启动日志 | `modelscope-third-launch.log` |
| MS 下载、持久化、首 10 条 | `modelscope-baseline-20261209-ms-03/` |
| 两模型共享 30 条比较 | `comparison-20261209-ms-03/` |
| 新扩展修复状态与输出（初始化中） | `expanded-20261209-ms-03-r1/` |
| 监督器状态与分阶段日志 | `session-20261209-ms-03/` |
| 已验证的持久 Defaker 模型 | `artifacts/models-ms/20261209-ms-03/defakerone2/` |
| 持久 Native 权重目标（未取得） | `artifacts/models/native_scale/Qwen2.5ViT-720p.pth` |
| GenBuster 首 10 条清单 | `artifacts/data/manifests/prestaged-genbuster10.jsonl` |
| 已完整验证的共享 30 条清单 | `all-smoke30-verified.manifest.jsonl` |

当前实例本地 SSD：
`/root/ai-video-modelscope-runtime/20261209-ms-03/`

其中 `project/` 是本轮代码，`venvs/defakerone2/` 和 `venvs/native-scale-comparison/` 是独立环境，`models/` 是推理使用的本地模型。释放实例前必须核验持久文件，不能把 SSD 当作网盘。

## 真实历史结论与本轮验证

1. **旧 HF 任务 / ZNNk5a**：环境与 GPU 检查通过，主权重传输极慢，曾看到部分文件约 767 MB → 831 MB，后续没有确认增长。8/9 是文件数，不是总字节 89%。该实例已释放。
2. **MS-01 / wLgevX / v6**：下载器错误拒绝正常 HTTP 302，主权重收到 0 字节。不是服务器权限拒绝。约 20 MB 配套文件复制和校验约 0.4 秒。已释放。
3. **MS-02 / q3841x / v7**：11:15:38–11:19:50 UTC 下载 4,426,558,864 字节，252.6 秒，约 17.5 MB/s。302 跳转到 `cdn-lfs-cn-1.modelscope.cn`，最终 206；11:20:30 九文件校验通过。617/617 权重条目加载成功。单条视频随后报 `AttributeError: 'list' object has no attribute 'shape'`，0 有效预测。
4. 已用 Transformers 5.2 官方参数合并逻辑在 CPU 上复现：原嵌套 text/video kwargs 没有获得 `return_tensors`，导致 `input_ids` 是 list。v8 分别设置两个分支的 `return_tensors="pt"`，增加 Tensor 契约和完整 stderr traceback；采样、权重、分类阈值不变。
5. MS-02 原流程在推理之后才保存权重，因失败没有持久化；其实例已释放，4.43 GB SSD 文件不可再用。v8 已改成先持久化。MS-02 comparison 目录曾于 11:23 UTC 出现，其成功状态未回读，不要用目录存在作完成证明。

6. **MS-03 / Zrm7EN / v8**：主权重 4,426,558,864 字节用时 266.591 秒，约 16.6 MB/s；九文件校验通过，并于 **11:40:22.625725 UTC** 完成持久副本校验。首批 10 条和正式 30 条均真实前向成功，v7 的张量问题已验证修复。
7. 本轮云端共享清单收据确认 30 个视频完整验证，10 真、20 AI；Defaker30 于 11:54:02 UTC 完成。Native setup 随后成功，但权重下载失败；11:58:14 UTC 比较结束，Defaker exit 0、Native exit 1、合并评测 exit 1。评测失败不抹掉第一模型结果，也不把第二模型缺失计成正确。
8. 本地连接恢复后已确认原临时权重和视频副本不在原路径，不能复用；云端持久 Defaker 模型和已验证 30 条视频仍可用。

v7 原始日志在 `modelscope-baseline-20261209-ms-02/`，顶层 `modelscope-second-launch.log`。实测诊断已提交 [报告](reports/modelscope-network-diagnosis-20261209.md)。

## 模型文件与推理配置

### DefakerOne2 preview

HF `qcf568/DefakerOne2`，锁定 revision：
`00111bb17f534a42fa66ccd07bb82390a0019174`

作者提供的 ModelScope `DanceText/DefakerOne2` 主权重固定地址：

```text
https://modelscope.cn/api/v1/models/DanceText/DefakerOne2/repo?Revision=04557b12c4676fbeebded6fbbe1fd5173050ba50&FilePath=preview%2Fmodel.safetensors
```

大小 4,426,558,864 字节；SHA256：
`1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c`。

其余七个 preview 小文件和 HF README 从旧持久目录已完成的文件复制，全部用 `configs/defakerone2-preview.catalog.json` 验证。两边 README 不同，不替换；不要下载当前 ModelScope preview 里的额外视觉头/分割头。主权重 commit 早于部分小文件上传，也不要把该 commit 当作整个目录的统一快照。

本轮持久目录 `/mnt/AI_Video_Lab_20261209/artifacts/models-ms/20261209-ms-03/defakerone2/` 已验证九文件完整；后续直接复用，不重新下载。Defaker 环境使用 Transformers **5.2.0**，不要因 Native 的独立环境版本而覆盖它。

配置 `configs/models/defakerone2_16gb.yaml`：总视频像素 8,388,608、2 FPS、最多 32 帧、BF16、SDPA。使用仅最后位置 logits，不保留 KV cache。这是低显存 video-only 适配，不是论文完整多分支复现，Real/Fake 分数也不是经过校准的概率。

### Native-Scale / Qwen2.5ViT

官方仓库 `mgiant/Qwen2.5ViT-AIGVDetection`，固定 commit：
`f313500bc6f75a0fc53f01609c38912f36880247`。

720p 权重 `Qwen2.5ViT-720p.pth`，1,337,515,374 字节，完整官方来源本地下载记录 SHA256：
`1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d`。
该 SHA 是我们已完整下载副本的指纹，不是作者发布的签名。

官方 Drive 文件 ID：`1XKOlVLgFK--dlTNC71O0pHcuhwmx0_Z6`。旧完整本地副本已随临时工作区重置丢失；随后从相同官方来源重新下载的新副本已完整校验，路径见本文件开头。MS-03 GPU 直连曾报上述 90 秒、0 字节错误；当前阻塞是将新本地副本完整传入网盘，尚未进行 Native 推理。网盘 `Qwen2.5ViT-720p.upload-cancelled.pth` 是历史未完成上传，不得当作完整权重使用。公开调研未找到作者的同一权重国内镜像，README 的 ModelScope 链接是数据集，不是这个检测权重。

离线源码已上传根目录：
`native-scale-f313500bc6f75a0fc53f01609c38912f36880247.offline.tar.gz`
SHA256 `dc1ccd86652e50028777f7738c5f64b8ae230cb04107a9d8de369cf41bf994c5`。

基础模型只需 Qwen2.5-VL-3B 的配置/processor 文件，不下载语言模型权重。基础 revision：
`66285546d2b821cf421d4f5eb2576359d3770cd3`。

## 数据

固定 smoke 30 条现已在云端逐文件完整验证并用于 Defaker30，收据为 30 视频、10 真、20 AI；完整训练集尚未下载。

| 数据集 | 完整集参考规模 | 本轮样本 |
| --- | --- | --- |
| GenBuster-200K-mini | 9,800：4,800 真 + 5,000 AI；ZIP 约 5.46 GB | 10：5 真 + 5 AI |
| ViF-CoT source_videos | 7,004：3,502 真 + 3,502 AI；ZIP 约 1.29 GB | 10：5 真 + 5 AI，5 配对来源组 |
| FilmBench | 9,213 AI-only，约 144 GB | 10 AI，5 剧情 prompt × Seedance2/KlingV3 |

已上传根目录的 GenBuster 包：
`genbuster-smoke10-verified.zip`，SHA256 `13021f8f614465449838aabcdb5248777342895f684df499a137aa9d8d04e35f`。

已上传 ViF 包：
`vif-cot-smoke10-verified.zip`，1,227,694 字节，SHA256
`12a8b01bd12e8c4737ba168dc2e400096a9ad9ff505b38a8af1b548f1118a0da`。

共享 30 条清单 SHA256：
`eeebbb584f202d419948616339aaa7c190701bcce00415242c3a94eafab06320`。

FilmBench 本轮已由 GPU 从 HF-Mirror 下载固定 10 条并按官方目录 hash 校验，使用 `configs/filmbench-smoke10.catalog.json`，不依赖 GPU 访问官方 paths-info API。旧浏览器分片上传已取消，根目录部分同名分片仍不可当作完整数据包使用。

云端可用视频位于 `/mnt/AI_Video_Lab_20261209/artifacts/data/`；锁定清单与收据在 `comparison-20261209-ms-03/manifest.jsonl` 和 `manifest.receipt.json`。旧本地 `/workspace/shared/ai_video_transfer` 已在工作区重置时丢失；当前重新下载的证据在 `/workspace/scratch/614633324d6f/deployment_evidence/modelscope-v8-recovered/` 和 `deployment_evidence/comparison-ms03/`，当前源码在 `/workspace/scratch/614633324d6f/ai-video-detection-lab/`。

## v8 继续执行与一次修复

`modelscope_session.py` 先运行 MS baseline，再调用 v8 包内新版 `continue_comparison.sh`。后续要求持久模型完整校验，但不要求首 10 条推理成功。Defaker30 报错后仍尝试 Native；数据未校验就不强行开展正式比较。

**不要解压旧 comparison_v1 包覆盖新代码。** 它是历史补充包，v8 不再依赖它。

监督器在两轮初始任务结束后最多等待 2,700 秒。状态见 `session-20261209-ms-03/status.json`。只接受一次修复：
- ready 文件：`repair-20261209-ms-03.ready.json`。
- 字段：`submission` 必须等于 MS-03，`file` 为上传 ZIP 基名，`sha256` 为真实完整 ZIP hash。
- ZIP 只包含 `scripts/`、`src/`、`configs/` 的普通文件，必须包含 `scripts/recover_modelscope_runtime.sh`。
- **先完成 ZIP 上传，再上传 ready**。监督器会检查 hash、路径、大小，仅在原任务结束后替换代码并运行 recovery，不开网络控制端口。
- recovery 参数是持久根与 submission。它应复用同卡 SSD/venv，并为新结果使用新目录，保留旧错误日志；不要调用会因 reservation 跳过的旧 submission 入口冒充重试。
- 等待期结束或一次修复完成后监督器退出。不能假定平台已释放实例，必须检查并显式释放不用的实例。

也可在确认无需修复后上传 `finish-20261209-ms-03.json`，内容为 `{"submission":"20261209-ms-03","finish":true}` 结束等待；不应在未回读结果前这么做。

## 后续操作顺序

1. 查 `Zrm7EN` 当前状态、计费，以及 `expanded-20261209-ms-03-r1/status.json` 和监督器状态。本轮一次修复已提交并出现初始化记录，不再按旧等待窗口重复提交。
2. 保留已经确认的 Defaker30 结果和九文件模型收据；不重复下载 Defaker，也不把重复推理算成新增预测。
3. 读取 `comparison-20261209-ms-03/logs/native_weights.log` 与 `native_setup.log`。已知失败是 Drive 连接阶段 0 字节，不是显存不足、模型报错或权限验证码。
4. 完成已重新校验的 Native 本地权重到网盘的传输，再核验完整大小/SHA并持久保存。不能拿其他架构的权重冒充 Native，也不能使用已取消上传的文件；上传进度 100% 或预分配文件大小不等于完整校验成功。随后验证 Native 环境与前向。
5. 跟踪已提交修复的模型传输、数据校验与后续推理阶段，复用同卡环境并保留旧错误。新目录存在只证明初始化已出现，不证明权重下载、模型加载或 600 条预测完成。
6. 历史 smoke 目标为共享 30 条 × 2 模型 = 60 条，目前只有 Defaker 的 30 条有效结果。最新正式基线为 300 个不同视频 × 2 模型 = 600 条，须先扩大并校验清单；Native 缺失、运行错误和覆盖不足须如实报告，首批 10 条和预检不重复计数。
7. 完整模型和结果确认持久保存后，显式释放不用的实例，不能把监督器退出当作停止计费。

如果控制环境再次中断，先从 GitHub 接手文件和网盘状态恢复，勿依赖临时工作区中的大文件。当前 ZIP 恢复只包括 32 个运行文件，其他仓库文件可通过 GitHub 获取。

每套数据 10 条仅用于部署检查，不能可靠排名；5 个配对/剧情来源组须避免后续训练测试泄漏。FilmBench 全 AI，报告检出率和漏检，不报告平衡准确率/AUC。保留错误、缺失、空分数，不编造模型结果。

项目与交接同步到私有 GitHub；仓库不放密码、令牌、原始模型或视频。/mnt 不支持符号链接，不在网盘上建 venv。SSH 当前未连通；曾受安全策略拒绝的 Jupyter 页面不应通过代理/IP/其他界面绕过。

