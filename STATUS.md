# 当前进度

运行进度实测截至：**2026-12-09 11:01 UTC / 北京时间 19:01**。接手时先核对平台实时状态和最新提交收据。

## 当前事实

**新的 ModelScope 独立任务已提交，平台确认创建 A4000 实例 `wLgevX`，最新 UI 为启动中。原 A4000 `ZNNk5a` 暂时保留；模型预测仍为 0 条。** 旧任务环境和 CUDA 检查通过，但 HF 主权重未下载完整。此前临时文件从约 **767 MB 增至 831 MB**，此后观测尚无进一步增长；8/9 是文件数量，不能表述为权重字节完成 89%。

| 项目 | 已确认状态 |
| --- | --- |
| 新任务 | `20261209-ms-01`；独立目录 `modelscope-baseline-20261209-ms-01` |
| 新实例 | `wLgevX`，1 区 A4000 16GB，选择 driver 580、PyTorch 2.6 / CUDA 12.4；环境尚待新日志核验 |
| 保留的旧任务 | `defaker10-v5-20261209-01`；run `20261209T102034Z-37`，`ZNNk5a` |
| 当前模型 | DefakerOne2 preview，16GB 配置；主权重 4,426,558,864 字节尚未完整校验 |
| 当前输入 | GenBuster 10 条（5 真、5 AI），已在云端逐文件校验 |
| 正式推理 | **0 条**，尚无准确率或微调结果 |

## 数据已经准备到哪一步

三套数据的既定 **30 条视频已全部在本地下载，并完成逐文件校验**，不再是只有计划清单或 FilmBench 元数据。

| 数据集 | 本地完成 | 云端状态 |
| --- | --- | --- |
| GenBuster-mini | 10 条：5 真、5 AI | 10 条已校验，当前任务正在使用 |
| ViF-CoT-4K | 10 条：5 真、5 AI，5 个成对来源组 | 1.23 MB ZIP 的 UI 上传已完成；云端 SHA 尚未读取，校验待确认 |
| FilmBench | 10 条 AI 剧情，5 个 prompt × 2 个生成器 | 9 分片浏览器上传已取消；云端未就绪，改由 GPU 从 HF-Mirror 直接下载 |

`stage_smoke30.py` 已在本地用实际 30 条视频及 FilmBench 分片重组验证通过；这不等于云端已执行完成。FilmBench 浏览器中转十余分钟仅传输前两片约 4 MB，已取消全部 9 片上传，后续改用 GPU 直接下载。完整本地视频、合并清单和 hash 收据仍保留在 `/workspace/shared/ai_video_transfer`。FilmBench 只有 AI 样本，后续仅报告检出率和漏检。

## 已核实的 ModelScope 替代来源

官方 `DanceText/DefakerOne2` 的固定主权重与现有 HF 锁定值一致：**4,426,558,864 字节**，SHA256 为 `1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c`。固定文件 commit 为 `04557b12c4676fbeebded6fbbe1fd5173050ba50`；正常公开 HTTP Range 请求已取得 206 和完整 64 KiB 前缀。

现有八个 preview 文件均已核对对应：两个大文件的官方 SHA256/大小相同，六个小文件的实际内容匹配。README 不同，继续复用原 HF README；不下载额外的分割头或视觉头。核验记录位于项目上一级 `deployment_evidence/modelscope-defaker2/`。

**新的 ModelScope 独立批处理已提交。** 新源码包 21 个文件、70,270 字节，SHA256 `babc9dccf8242adb0c2e329e64c6b91bf8f56f773a41b4e7cca970becf36d470`；入口脚本 SHA256 `115ffc306b664f5e31b510e19c002eff86ee3efaa3305a70583c15ff64c0c8ab`。两文件 UI 上传完成后才提交租用，容器会再次校验。顶层日志是 `modelscope-first-launch.log`，详细状态和逐 10 秒字节进度在独立任务目录。尚未确认这轮完成环境、权重下载或模型前向。

Native-Scale 的私有离线源码包及 hash 已准备好，但对应 setup 尚未部署，第二模型没有推理结果。

## 接下来

1. 回读新 ModelScope 任务日志，核验环境和本地 SSD 下载速度，确认完整九文件 catalog 校验通过；新路线成功前保留旧任务。
2. 先做单条模型预检，再取得 GenBuster 10 条正式预测；保存实际输出、错误和评测结果。
3. 核验已上传的 ViF 包；在 GPU 上用官方离线 catalog 从 HF-Mirror 下载 FilmBench，逐文件校验。若 30 条云端清单全部就绪，再运行同一模型的 30 条测试。
4. 在独立 `models-ms` 目录保存已验证模型副本，不覆盖旧 HF 下载或其部分文件。之后再部署 Native-Scale，完成两模型共享 30 条的比较。

总目标仍为两模型共 60 条正式预测；十条只是部署检查，不能据此可靠排名。继续使用矩池云正常批处理入口；SSH 未连通、Jupyter 被安全策略拒绝的限制不变。
