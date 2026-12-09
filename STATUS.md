# 当前进度

更新日期：2026-12-09（Asia/Shanghai）。接手先读取 `main` 最新版本，再核对平台实时状态和本次提交的日志。

## 当前结论

**v4 第一次提交已实际启动，但被 v3 遗留的运行锁阻止，退出码 1；平台重启时，v4 的 submission 去重成功跳过重复执行。该 A4000 已释放，本次计费 ¥0.00。当前 0 次云端测速、0 条模型预测，权重和视频尚未在云端下载齐。**

**当前没有本任务 GPU 实例运行，尚未新租或提交 `baseline-v4-20261209-02`。** 用户要求优先诊断网络；主执行者已安排独立有界探针和矩池云官方访问资料核验，结果仍待取得。旧锁须核对所属 A30 已停止并保留证据后处理，不能直接删除或盲目重跑完整流程。

## v4 版本与本次配置

| 项目 | 已知事实 |
| --- | --- |
| GitHub | 私有 [HungriestFool/ai-video-detection-lab](https://github.com/HungriestFool/ai-video-detection-lab)，v4 为 37 个文件 |
| v4 提交 | [`31b12ec2ef642d26f5c4bdbdd6dac2bcad11e8aa`](https://github.com/HungriestFool/ai-video-detection-lab/commit/31b12ec2ef642d26f5c4bdbdd6dac2bcad11e8aa) |
| 已上传 ZIP | 122,048 字节；SHA-256 `4fda7b1e6f38dc3a4ac2b2495607a7d78caa0f3f4969a518093338e630e0f8e5` |
| 本次 submission | `baseline-v4-20261209-01`，已使用，重试必须用新 ID |
| 本次硬件 | 1 区 A4000 16GB，平台显示 driver 560；¥1.35/小时，按时计费；现已释放 |
| 所选镜像 | `Pytorch2.6.0_cuda_12.4`，标注 Python 3.11 / Torch 2.6；尚未进入实际环境验证 |
| 入口参数 | `AIV_PROBE_DOWNLOAD_SOURCES=1`、`AIV_REUSE_IMAGE_TORCH=1`、`AIV_DATA_MODE=smoke` |
| Defaker 配置 | `configs/models/defakerone2_16gb.yaml`：8,388,608 总视频像素、2 FPS、最多 32 帧、BF16 |
| 数据策略 | **先下载 30 条视频、跑 60 条正式预测；两个混合数据集全量下载推后** |

## 最新可复核证据

本地证据 `deployment_evidence/a4000_v4_bootstrap.log` 位于项目上一级，不随代码提交。2026-12-09 **09:55:44 UTC / 北京时间 17:55:44** 校验并解压了上述 v4 ZIP，随后因 `artifacts/.cloud_job.lock` 已存在而退出；**09:55:49 UTC / 北京时间 17:55:49** 再启动时记录 `Submission already recorded; skipping duplicate execution`。

v4 启动器在新提交开始时写入 `bootstrap-result.json` 的 `running` 状态，并保存 `submissions/<submission_id>.json`；不能再一概把根结果当作旧残留。读取时仍须核对 submission、ZIP hash、时间和对应 run。旧 v3 没有这套完整记录规则，其根结果可能属于早先轮次。

## 已完成与尚未完成

- **本地完成**：v4 源码、固定依赖/配置、下载源限量测速、镜像 Torch 显式复用、submission 去重；13 项本地测试通过。
- **远端已证实**：v4 上传包校验与解压；锁阻止执行；同 submission 去重生效。
- **尚未完成**：目标 GPU/预装 Torch 验证、真实下载测速、两套环境安装、模型和 30 条样本下载、两次单条预检、60 条预测及指标。没有实测准确率，没有微调。

Native-Scale 720p 的本地应急副本已完整验证：1,337,515,374 字节，SHA-256 `1cd9c3b7b9ecfe68ccc121a556a7a9db551f50d672c904751e98540860021e3d`。这是本地记录的官方副本指纹，非作者签名，也不能证明远端文件已齐。

## 历史失败与访问边界

v2 在 Python/pip 选择阶段失败；v3 的 A30 只有 Python 3.8/3.9，下载 uv 多次超时且重复启动，0 预测，A30 已释放。v4 选择新版镜像并复用现成 Torch，减少下载；这尚未在 GPU 上验证，不能宣称已解决部署或网络问题。

当前环境 SSH 仍未连通，不等于平台认证失败。Jupyter 页被浏览器安全策略拒绝，不能绕过；继续使用平台正常容器批处理入口。用户允许租卡、付款、扩盘、建仓及多租小卡，但多卡显存不能直接相加，必须确认实际代码兼容性。

下一步优先完成有界网络诊断和官方访问条件核验，再据证据决定下载源与后续执行；新结果尚未取得。后续重试前仍需核实资源状态并保留旧锁证据。路径和继续方式见 [HANDOFF.md](HANDOFF.md)。
