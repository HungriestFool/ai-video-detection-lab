# 接手说明

## 当前接手检查点

正式 r4 已完成，原始清单、600 条有效基线预测、120 个完整复检视频和 2,294 个有效窗口均已独立核验。固定清单无重复视频内容，最后一条 Kling362 实物 SHA256 已核对。两模型的 GPU 基线和复检均已产生有效结果。完整结果见 [r4 正式报告](reports/expanded300-r4-verified.md)，原始 NAS 证据路径及 SHA256 见 [读回索引](deployment_evidence/resume-r4-readback-index.json)。

接手续查结果时，使用报告中的 Python 3.11 命令重建逐条和逐窗口核验，保留原 r4 输出及启动标记。A4000 实例 `w0GMk4` 的清理状态以 [STATUS.md](STATUS.md) 最新平台记录为准。若未来需要受控复跑，使用同一固定目录、已持久化权重、隔离本地环境和新的 run ID。

### 历史交接与恢复记录

**2026-12-10 最新浏览器连接检查：** 首次普通 HTTPS 重开曾被自动审批拦截；用户随后明确回复“允许”，已批准内置浏览器通过普通 HTTPS 重开矩池云实例列表，**同一操作不再等待或重复请求授权**。根代理实际重试未再返回审批拒绝，而是 `Protocol error (Target.attachToTarget): No target with given id found`；按浏览器故障排查说明选择同一 Chrome 1、查询标签页及新建标签页，也遇到相同连接错误。当前阻塞是浏览器工具连接故障，不能说成矩池云站点拒绝访问或用户未授权。没有可读取的页面/有效标签，无法发起有效接管；没有新增云端结果，也没有发送停止命令。最新原始证据见 `deployment_evidence/browser-approved-connection-failure-20261210.json`。首次检查记录 `deployment_evidence/browser-access-retry-20261210.json` 中的“待审批”仅适用于此次明确授权之前。

先读 [STATUS.md](STATUS.md)。这是已取得第一模型实测结果、第二模型尚未完成的可续接实验项目；小样本结果不能视为总体准确率。用户已经授权矩池云租卡付款、扩盘、必要时多卡、GitHub 建仓和持续更新，无须重复请求这些授权。

## 当前接续入口

先按 [状态读取指南](reports/resume-observation-guide.md) 获取最新 `resume-bootstrap-r4/status.json`。需要打包已可正常读取的目录副本时，可用 `scripts/collect_run_evidence.py` 只读收集状态和原始结果；该工具未在云端部署或执行，不会恢复页面访问、触发任务或操作实例。

## 最后已知状态与当前限制

**观察受阻前的最新实证：** r4 已实际执行；`deployment_evidence/resume-r4/bootstrap-status-1419.json` 在 14:19:42.600368 UTC 为 `state=running`、`stage=film_tail_library`、elapsed 120.1 秒。`film-tail-receipt-1421.json` 更新于 14:18:00 UTC，尾部 5 条已有 4 条验证，0 已记录错误，仍 transferring。随后浏览器观察链路失效并曾被安全策略拒绝；用户后来已明确授权普通 HTTPS 重开，重试遇到浏览器工具连接错误。当前云端任务真实进度仍未知，不能断言已失败或已停止。新 GPU 预测尚无经回读核验的结果。

**数据当前覆盖为 299/300 个唯一视频已获完整验证收据：GenBuster100、ViF100、FilmBench99/100。** FilmBench 的 95 条历史 CPU 收据与尾部 4 条收据按固定目录合并去重，恰好 99 个唯一条目，仅缺 Kling362；证据为 `deployment_evidence/resume-r4/combined-film-receipts.json`。这不等于最终 300 条运行清单已核验，也不等于模型已完成推理。

尾部四条：Kling512、Kling219 为 existing_verified；Kling475 为新增转存 9.244 秒；Seedance482 为新增转存 17.251 秒。缺少 Kling362 的完成记录，文件为 `video/KlingV3/KlingV3_t2v-362.mp4`，sample_id `filmbench:0d8c9743d43de449d01f`，39,784,132 字节，官方 SHA256 `d8e466c1de79580c7ecb1f5da146249fa6b73f3ab0dd39e49535ac07442d2a84`。约 14:23 已通过原生浏览器上传正确本地公开视频到对应网盘目录，但上传完成未确认；须以完整 SHA 收据判断，不能依赖预分配大小。

**12 月 9 日观察阻断历史：** 网盘读回/下载先超时，刷新被策略以请求 URL 协议不允许为由拒绝；随后人工接管请求也被拒绝，未返回接管链接。证据为 `deployment_evidence/browser-observation-block-20261209.json`，与旧 Jupyter 阻断不同，也不是 GPU 任务终止通知。用户后来明确批准了内置浏览器普通 HTTPS 重开；该操作的待授权问题已解决，最新重试失败是下述浏览器工具连接错误。当前仍没有成功挂起的接管流程。

资源最后确认：`w0GMk4` UI 运行中；旧 `wnmgWA` 已释放且保留 24 小时临时快照，`Zrm7EN`、`wLge4J`、`PYbkNV` 均已释放。未向当前 GPU 发送停止命令；其现时状态未知。应在实际任务终止、所需结果已持久化后核验清理。

## 历史 r1–r3 恢复记录与当前 r4 包

r3 的已确认失败保持不变：14:07:32 UTC、3.14 秒、failed/select_python；Torch 2.6.0+cu124 导入成功，torchvision_import 随后仍报 setuptools/distutils AssertionError。移除 pip 导入仅处理已知触发因素，不能声称唯一根因已经解决，也未证明硬件故障。

r3 源码包 `expanded-resume-r3-source.zip` 为 240,823 字节，SHA256 `9ff22c0226bbcfef47dfc504c28b07aede4305f2911f8566674e5a7e1f6db002`；入口 `launch_resume_r3_20261209.sh` 为 4,863 字节，SHA256 `38e456b3a37f8c721edaf222afe0e6732e9e03518399fdd08a26b784df8a6120`。包和入口均已上传回读校验、旧 r2 入口已备份，正常 NAS 分派也已实际执行；结果是上述 r3 失败，不能把先前 mock 通过记成真实环境成功。

当前 r4 源码 `expanded-resume-r4-source.zip` 为 241,557 字节、55 文件，SHA256 `1d74d31134157b58e1149ea5e570b9ac24d6e59f2ce9dce29290e014bf8d7d7d`；入口 5,000 字节，SHA256 `6aeb295f7e33ba939acdb2469c19b52b2b388da6e696ce96b8b0395db018bd92`。两者已回读校验，经正常恢复 UI 的 `bash /mnt/AI_Video_Lab_20261209/launch_resume_r4_20261209.sh` 实际执行；当前仅确认尾部转存已运行，不能当作后续兼容探测、模型加载或基线完成。

`launch-failed-restarts.log` 保留旧 `wnmgWA` 失败 worker 重启与源码路径拒绝证据；其 r3 终止后已完成上述正常暂停/恢复。`wnmgWA`、旧 GPU `Zrm7EN` 以及 CPU `wLge4J`、`PYbkNV` 均已释放；目前需要追踪新恢复实例 `w0GMk4`。CPU 最终结算未核实，不能由界面 0.00 声称免费。

r1 于 13:29:59 UTC 因数据准备 2,700 秒超时失败（124）；原监督器同刻 `session_finished`，`first_exit_code=0`、`comparison_exit_code=1`、`repair_exit_code=1`、`release_required=true`，见 `deployment_evidence/resume-r2/original-session-final.json`。Film CPU 最终 95/100：40 新保存、55 复用、3 延后、2 截止错误；网络中位 107.22 秒、NAS 保存中位 0.987 秒。旧 `Zrm7EN` 已于约 14:06 UTC 确认释放；CPU `wLge4J` 和 `PYbkNV` 均已确认释放。

r2/r3 所用旧实例 **`wnmgWA`**（现已释放）曾实际启动 bootstrap：1 区 A4000 16GB、driver 580、8 vCPU、60 GB RAM、200 GB SSD、¥1.35/小时，所选镜像名为 PyTorch 2.6 / CUDA 12.4 / Python 3.11。**r2 存在 pip 导入触发风险；r3 移除后仍在 torchvision 导入处失败，完整原因未验证。Torch 导入成功不等于全部 GPU 检查通过，镜像名称或 mock 检查也不能替代实测。** 模型恢复和推理未开始；两个 GPU 上相同的 `/root` 路径不代表共享 SSD。

r2 源码包 `expanded-resume-r2-source.zip` 为 240,417 字节、55 文件，SHA256 `c58ebf823e91a86b89f2a918c4b9a7d9760e081d5988a79ae6a7dc9d79a8157a`；入口 `launch_resume_r2_20261209.sh` 为 1,611 字节，SHA256 `a4598d7e198b4c4c1b5dc79faa6f2dace8a80458be8d07bb5cbc7c5f7affad8b`。两者已从网盘回读校验。固定文件清单和三个新脚本指纹以 `deployment_evidence/resume-r2-package.json` 为准，不修改已投放包的身份记录。

此前补齐的五条 FilmBench 已在本地从官方公开源完整下载并核验：128,866,985 字节、27.20 秒；文件身份与持久文件 ID 记录在 `deployment_evidence/film-tail-library-sources.json`。私有描述 `film-tail-library.ready.json` 已于 **2026-12-09 14:42:47 UTC** 过期，不可直接复用，也不可提交 Git 或展示其中签名地址。r2、r3 在镜像探测失败后未执行到转存；r4 调整为先转存、后探测，实际已读回 4/5 条完整收据。最后一条及最终 300 条清单仍待核验。

当前 r4 冷启动设计从 NAS 恢复 Defaker 和 Native 权重、使用离线 Native 源码、复用镜像 Torch，Tuna 仅安装小环境依赖；不重新从 HF 拉取模型权重或安装 Torch。预算：内层工作 14,280 秒加 60 秒清理、每模型 baseline 3,000 秒、每模型复检 5,400 秒、外层冷启动 18,000 秒。保留 r1–r3 历史，当前输出应为 `expanded-20261209-ms-03-r4/`，bootstrap 状态/日志为 `resume-bootstrap-r4/status.json`、`resume-bootstrap-r4/logs/`，顶层为 `resume-r4-launch.log`。各阶段受全局预算约束；这些是配置，不证明任务已执行到相应阶段或已完成。

先前旧 GPU 约 6.5 GB 永久环境快照曾被自动审批以暂停未知进程风险拒绝，已取消且未创建。此次不同：已确认 r3 终止后，通过正常 UI 暂停 `wnmgWA` 生成 24 小时临时快照，再正常恢复成 `w0GMk4`；两段操作记录应分开保留，不能把本次成功记作此前被拒操作的重试成功。

## 历史下载与首次部署检查

以下按原检查时间保留记录，不是当前操作指令；当前资源与运行状态以上述 r4 检查点为准。

**历史检查点：2026-12-09 13:20:02 UTC。** FilmBench 辅助任务已从 13:18:41.940281 UTC 实际执行，80.36 秒时 `state=staging`、6/100 已验证、0 错误、`successful_network_bytes=100210058`、`verified_video_bytes=100210058`。完整动作收据未完成，不把 6 条直接计作全部新增。主 GPU `Zrm7EN` 的原 `expanded-r1` 最后仍为 13:11 UTC 的 227/300、0 个终止错误、新增预测 0 条；两个进程计数不能直接相加。辅助节点 `wLge4J` 为 1 区 4 vCPU / 16 GB / 40 GB，¥0.40/小时；旧 `PYbkNV` 已释放。

当时 r1 主数据阶段 2,700 秒截止为 **13:29:57 UTC**，总截止为 **14:37:53 UTC**。r1 后来已确认超时失败；这些历史时间不适用于 r4，辅助进程补齐数据不会自动重启 r1。

FilmBench 五文件包 `fastfilm-20261209-01.zip` 已确认完整上传网盘，60,922 字节，SHA256 `4f07b98b63bd79d35a5d9d28aa54c1e1f55172440c2a42cc700529b27d4ab387`。`stage_filmbench_fast.py` 为 13,951 字节，SHA256 `995284b1b784bca3ce8371e8bc15639cf4ab31605ce10751058b4ac8abc00f2c`。已实跑 12 workers、内部 900 秒/外层 960 秒，SSD 下载后校验完整官方 SHA，再原子保存并验证网盘文件；倒序且优先跳过主任务的 `.part`。使用独立正常 CPU 启动入口，不修改原 GPU 进程。

CPU 真实路由探测已读回：官方源 12.125 秒、0 字节，`URLError / Errno 99`；镜像 25.011 秒收到 4,119,199/4,194,304 字节后超时，首字节 6.938 秒，HTTP 206、Range 正确，最终主机 `cas-bridge.xethub.hf.co`。两项均 `success=false`，任务选择此前已知可用的镜像作为回退，不能记成完整探测成功或最快源证明。证据在 `deployment_evidence/fastfilm-ms03/routes.json` 和 `status-1320.json`。

该历史 CPU 任务的网盘记录为 `20261209-fastfilm-01/status.json`、`routes.json`、`receipt.json`；启动日志为 `fastfilm-launch-20261209-01.log`。当前本地同样本官方源与镜像 4 MiB 均约 11.7 秒，仅代表本地执行环境，不能推断 GPU/新 CPU 节点吞吐。本轮未改 VPN/代理。官方 MatPool machine-provider 技能已读，其 `node exec` 仍通过 SSH，没有独立 HTTPS exec 通道。

**前次辅助任务已完成：** 13:01:52 UTC 两数据集退出码均为 0，总用时 128.18 秒，包含测速与复用验证；`PYbkNV` 于约 13:03 UTC 在 UI 确认释放。释放界面的 0.00 不能视为最终结算费用，当前不记录已核实的最终账单。

**2026-12-09 13:01:47 UTC / 北京时间 21:01:47 更新：** GenBuster100、ViF-CoT100 两份收据均为 `complete`、`n_verified=100`、`n_errors=0`。GenBuster100 在 1.485 秒内复用验证全部现有文件，无新增下载；ViF100 用时 84.802 秒，其中 68 条现有复用、2 条并发完成复用、30 条新保存，成功响应字节数 8,030,074。两混合集共 200 条现已齐备，不能表述为此次新下载 200 条。FilmBench100、原 GPU 最终清单与模型基线尚需实时回读。

下载辅助节点 `PYbkNV` 已完成任务并于约 13:03 UTC 确认释放，配置为 1 区 4 vCPU / 16 GB RAM / 40 GB SSD，¥0.40/小时，正常容器入口；未改动原 GPU 进程。脚本为 `stage_selected_data_fast.py`、`run_fast_data_sidecar.py`、`launch_fastdata_20261209_01.sh`。包 `fastdata-20261209-01.zip` 为 59,002 字节，SHA256 `52e4b5a89a4e46a49a24bc3ef4542a9f5b6abcc39541e9408863593966b2e8fc`，正常任务上限 1,200 秒；包元数据位于 `deployment_evidence/fastdata-package-20261209-01.json`。此实例无须重复释放。

实际同样本测速：HF-Mirror 的 GenBuster 为 6.923 秒、ViF 为 5.432 秒成功；HF 官方两项约 38.01 秒均以 `URLError` 失败。收据与测速在 `deployment_evidence/fastdata-ms03/`；已验证选定视频的完整 SHA 和适用的成员 CRC，没有下载或校验完整源 ZIP。

**2026-12-09 12:45 UTC / 北京时间 20:45 更新：** Native 六文件已全部传入云端，经完整 SHA、来源属性验证并保存网盘。两模型权重均已具备；300 条数据正在下载，尚未确认全部完成，Native GPU 前向及新批次预测仍待验证。扩展修复于 12:40:23 UTC 被接收，目录为 `expanded-20261209-ms-03-r1/`。源码 ZIP 为 198,426 字节，SHA256 `a365bbfe361a47eae539a2a06af2785256c84c4427dc01a59758b31e55eddc1a`。

Native 传输从 12:41:07 UTC 开始，截至 12:45 UTC 完成四个标准 safetensors 分片、索引和校验证明的持久化。CPU 加载器对 392 个张量逐位验证一致；真实 GPU 加载和前向仍未验证。完整传输收据的 `status=complete`、`conversion_bitwise_verified=true`、`gpu_inference_verified=false`，持久索引为 `/mnt/AI_Video_Lab_20261209/artifacts/models/native_scale_sharded/model.safetensors.index.json`。接手应直接复用完整持久文件，不再依赖先前有时效的传输地址。

2026-12-09 **12:01 UTC / 北京时间 20:01**：控制连接已恢复，`Zrm7EN` 仍在运行。已回读 MS-03 和 comparison 的实际结果；初始比较任务于 **11:58:14 UTC** 以 `partial_or_failed` 结束，不能写成仍在执行原始比较任务。

**历史部署检查已完成 30/60 条预测**：Defaker30 共 30 条有效预测、0 条运行错误，GenBuster 10/10、ViF-CoT 9/10（1 条 AI 漏检）、FilmBench 检出 8/10（2 条 AI 漏检）。总计 27/30 正确仅是本次固定小样本结果，不能据此推断真实短剧泛化准确率。详见 [正式 30 条报告](reports/defaker30-20261209.md)。用户已将后续正式基线扩为 300 个不同视频、600 条预测，尚不能报告新批次已完成。

额外首批 GenBuster10 也已完成：5 真、5 AI 全部判断正确，不能与正式 GenBuster10 重复计为新测试样本。首批视频均为 121 帧、24 FPS，约 5.04 秒；抽取 10 帧，平均单条 2.187 秒（2.006–2.742 秒），PyTorch 峰值显存分配约 4.837 GiB。详见 [首批 10 条报告](reports/first10-genbuster-20261209.md)。

Native 环境安装已成功，GPU 直连作者 Drive 地址曾连接 90 秒收到 0 字节并报 `URLError: [Errno 99] Cannot assign requested address`。随后重新完整下载的本地原始权重位于 `/workspace/shared/ai_video_transfer/Qwen2.5ViT-720p.verified.pth`，1,337,515,374 字节，SHA256 为 `1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d`；新转换的云端分片已全部完整持久化。旧浏览器 PTH 整包上传于 3% 取消，不能使用其残留。环境为 PyTorch 2.6.0+cu124、Transformers 5.27.0；尚无有效 Native GPU 推理结果。

v8 的一次修复额度已被 r1 消耗，原监督器随后结束；`expanded-20261209-ms-03-r1/status.json` 与 `session-20261209-ms-03/status.json` 仅用于历史核对。当前追踪 r4，不向旧等待器再次提交 repair 或 finish 文件。

本地临时工作区曾被重置，旧 Native 权重和旧视频转运副本确曾丢失；Native 新副本已重新校验并转存 NAS。已核验的 r4 代码与观察阻断检查点为 `bf6e94a4b955135cbd78ac4714ed9363f1c71f25`，tree `47d8a4c8b7df0252953d06b2466f613e151ffee1`。这是编辑前已核验的 Git 记录，接手时另查远端 main；不能用 Git 更新时间替代云端运行证据。

## 最新实验要求与计数

后续正式基线改为**每模型、每数据集 100 条**。两个模型使用相同的 300 个不同视频：GenBuster 50 真 + 50 AI，ViF-CoT 50 真 + 50 AI，FilmBench 100 条 AI。离线目录 `configs/expanded300.catalog.json` 及 `.sha256` 已生成，290,438 字节，SHA256 为 `e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af`；视频总计 1,711,047,412 字节，保留原 30 条。两个混合集 200 条已完整验证，FilmBench 已有 99/100 完整收据；r4 的最终 300 条合并清单尚待核验。FilmBench 选取 50 个不同电影来源 × 2 个生成器，均为华语真人叙事片段，不是完整短剧。正式目标仍是 **600 条预测**，数据文件齐备不等于模型推理完成。

`scripts/prepare_expanded300.py` 及两模型全帧覆盖脚本、适配器已通过相应本地 CPU 检查，不能替代 GPU 实测。历史 r1 的恢复脚本已运行并在数据阶段超时；当前 r4 已实际进入尾部转存，后续 GPU 探测、模型恢复、每模型每集 100 条基线和全帧复检是否完成，均须读取 r4 的实际日志与输出。

本批**先评测，不微调**。固定模型、阈值、采样和来源组；原 smoke30 保留为历史部署检查，不因扩大目标而修改其结果。若新清单重用旧视频，应明确标记重叠，只有核对相同运行配置与逐样本输出后才决定能否复用预测，不能直接把旧 30 条全部扣减新批次待办。

基线后对漏检 AI 做全帧覆盖的分段重检。每个可解码帧须进入至少一个片段输入，保存帧索引、片段范围、覆盖率和解码失败情况；不能仅因片段时间跨度覆盖了视频就声称全部帧参与推理。重检配置与视频级聚合规则均单独记录，baseline 与复检分目录保存，保留原始分数和运行错误。

仅对已知漏检 AI 的重检结果，只能说明这些案例的额外检出情况；不能推算整体准确率改善，也无法说明误报代价。若评估新分段方法的总体效果，须先冻结规则，再在包含真实视频的完整固定测试集上统一运行。任务清单以 [GOAL.md](GOAL.md) 与 [PLAN.md](PLAN.md) 为准。

## 历史 v8 部署身份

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
| 历史 v8 顶层启动日志 | `modelscope-third-launch.log` |
| MS 下载、持久化、首 10 条 | `modelscope-baseline-20261209-ms-03/` |
| 两模型共享 30 条比较 | `comparison-20261209-ms-03/` |
| r1 失败状态与历史输出（保留不改） | `expanded-20261209-ms-03-r1/` |
| 当前 r4 bootstrap 状态与日志 | `resume-bootstrap-r4/status.json`、`resume-bootstrap-r4/logs/` |
| 当前 r4 环境探测与恢复收据 | `resume-bootstrap-r4/python-probe-attempts.json`、`image-runtime.json`、`defaker-restored.json`、`native-restored.json`（后三项同目录） |
| 当前 r4 评测输出，尚待回读 | `expanded-20261209-ms-03-r4/` |
| 当前 r4 顶层启动日志与退出记录 | `resume-r4-launch.log`、`resume-r4-launch-result.json` |
| 尾部转存完整校验收据 | `film-tail-library.verified.json` |
| 最终 300 条清单，尚待核验 | `artifacts/data/manifests/expanded300.manifest.jsonl` |
| r2 计划输出（bootstrap 已失败、无新预测） | `expanded-20261209-ms-03-r2/` |
| r2 已失败的冷启动状态与探测日志 | `resume-bootstrap-r2/status.json`、`resume-bootstrap-r2/logs/` |
| r2 顶层启动日志 | `resume-r2-launch.log` |
| 已过期的五条尾部视频私有传输描述（禁止 Git/展示地址或直接复用） | `film-tail-library.ready.json` |
| 已结束的历史 v8 监督器状态与日志 | `session-20261209-ms-03/` |
| 已验证的持久 Defaker 模型 | `artifacts/models-ms/20261209-ms-03/defakerone2/` |
| 已完整验证的持久 Native 分片索引 | `artifacts/models/native_scale_sharded/model.safetensors.index.json` |
| GenBuster 首 10 条清单 | `artifacts/data/manifests/prestaged-genbuster10.jsonl` |
| 已完整验证的共享 30 条清单 | `all-smoke30-verified.manifest.jsonl` |

新旧 GPU 的运行盘路径可同名，但不同实例不因此共享 SSD；暂停恢复可恢复镜像文件，仍须核对 r4 恢复收据：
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

官方 Drive 文件 ID：`1XKOlVLgFK--dlTNC71O0pHcuhwmx0_Z6`。从相同官方来源重新下载的新副本已完整校验，且转换后六文件已全部保存云端，路径见本文件开头。索引 SHA256 为 `38d6f3551eeef47b3ef16756b62d6051f7d107f7d79e7386fc3e59c8a03c6d08`；转换保留 392 个张量并通过 CPU 逐位一致性验证，不是换用其他模型。Native GPU 前向尚待验证。网盘历史 `Qwen2.5ViT-720p.upload-cancelled.pth` 及本次取消于 3% 的整包上传均不得使用。README 的 ModelScope 链接是数据集，不是检测权重。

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

## 历史 v8 监督器与一次修复协议（已结束）

以下只保留历史协议说明：r1 已消耗一次修复，监督器已结束，不能将这些步骤用于继续当前 r4。

`modelscope_session.py` 先运行 MS baseline，再调用 v8 包内新版 `continue_comparison.sh`。后续要求持久模型完整校验，但不要求首 10 条推理成功。Defaker30 报错后仍尝试 Native；数据未校验就不强行开展正式比较。

**不要解压旧 comparison_v1 包覆盖新代码。** 它是历史补充包，v8 不再依赖它。

监督器在两轮初始任务结束后最多等待 2,700 秒。状态见 `session-20261209-ms-03/status.json`。只接受一次修复：
- ready 文件：`repair-20261209-ms-03.ready.json`。
- 字段：`submission` 必须等于 MS-03，`file` 为上传 ZIP 基名，`sha256` 为真实完整 ZIP hash。
- ZIP 只包含 `scripts/`、`src/`、`configs/` 的普通文件，必须包含 `scripts/recover_modelscope_runtime.sh`。
- **先完成 ZIP 上传，再上传 ready**。监督器会检查 hash、路径、大小，仅在原任务结束后替换代码并运行 recovery，不开网络控制端口。
- recovery 参数是持久根与 submission。它应复用同卡 SSD/venv，并为新结果使用新目录，保留旧错误日志；不要调用会因 reservation 跳过的旧 submission 入口冒充重试。
- 等待期结束或一次修复完成后监督器退出。不能假定平台已释放实例，必须检查并显式释放不用的实例。

历史协议曾允许用 `finish-20261209-ms-03.json` 结束等待；当前等待器已结束，不再上传此文件。

## 后续操作顺序

1. 用户已明确允许内置浏览器普通 HTTPS 重开矩池云实例列表，不再为同一操作询问授权。最新重试被 `Target.attachToTarget` 工具连接错误阻断，没有页面可读；待同一浏览器连接恢复后，先读 `w0GMk4`、`resume-bootstrap-r4/status.json`、尾部收据与 r4 输出，避免重复启动。最后云端证据仍是 running/film_tail_library，不是失败；连接故障不能当作站点拒绝。
2. 核验最后 Kling362 的真实 NAS 完整 SHA 和五条尾部收据，确认最终 300 条锁定清单。原生浏览器上传曾尝试但未确认完成，不能直接再次覆盖或宣称成功；私有传输地址仍禁止进入 Git 或用户可见输出。
3. 核对 `resume-bootstrap-r4/` 中的环境探测、模型恢复与依赖日志，随后验证 Native 的真实 GPU 前向。r3 的冲突尚未被 r4 后续证据证明解决；不重复下载已验证模型，也不使用取消的 PTH 文件。
4. 核对最终 300 条清单后读取 `expanded-20261209-ms-03-r4/` 的基线、复检及退出码。r1–r3 是失败历史，保留原状；不能用其目录存在或旧 30 条输出证明新批次完成。
5. 复用已有完整收据覆盖的 GenBuster100、ViF100、FilmBench99。先确认最后 Kling362 是否已完整保存，再决定是否需要补传；不直接覆盖未核验文件，不复用已过期的传输地址。95 条历史 CPU 收据与尾部收据须按样本 ID 去重，不能相加重复计数。
6. `Zrm7EN`、`wLge4J`、`PYbkNV` 和 `wnmgWA` 已释放，无须重复操作；当前仅需追踪 `w0GMk4`。任务未被主动停止，先确认实际终止状态和结果持久化，再核验释放。此前永久快照拒绝与后来正常临时快照操作继续分开记录。
7. 历史 smoke 只有 Defaker30 结果。600 条新基线与全帧复检均未确认完成；缺失、错误和覆盖不足须如实报告。完成持久保存后显式释放不用的实例，不把脚本退出当作停止计费。

如果控制环境再次中断，先从 GitHub 接手文件和合规可得的网盘状态恢复，勿依赖临时工作区中的大文件。当前 r4 ZIP 为 55 个运行文件；32 文件仅指历史 v8 包。完整仓库另保留文档、测试与回读证据，不用旧包覆盖当前运行源码。

每套数据 10 条仅用于部署检查，不能可靠排名；5 个配对/剧情来源组须避免后续训练测试泄漏。FilmBench 全 AI，报告检出率和漏检，不报告平衡准确率/AUC。保留错误、缺失、空分数，不编造模型结果。

项目与交接同步到私有 GitHub；仓库不放密码、令牌、原始模型或视频。/mnt 不支持符号链接，不在网盘上建 venv。SSH 当前未连通；曾受安全策略拒绝的 Jupyter 页面不应通过代理/IP/其他界面绕过。

