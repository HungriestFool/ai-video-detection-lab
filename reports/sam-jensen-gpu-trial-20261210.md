# Sam / Jensen 单片试跑记录 | 2026-12-10（北京时间）

## 已完成 | 21:16（北京时间）

任务 [482250](https://www.matpool.com/user/job-list?task=482250) 在一区 NVIDIA RTX A4000（16,376 MiB，驱动 535.216.01）完成。退出码为 0。两行结果均从持久网盘取回核对，运行错误和模型警告均为 0。[逐条原始记录](sam-jensen-a4000-482250.predictions.jsonl)

| 视频 | 原片时长 | 输入帧数 | AI 分数 | 阈值 0.5 判定 | 单条耗时 | 峰值显存分配 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Sam 的 Sora 2 宣传片，1280×720 | 133.696 秒 | 32 / 4009 | 0.99592922 | AI | 15.44 秒 | 4.86 GiB |
| 黄仁勋《世界巡演》X 转发版，960×720 | 85.635 秒 | 32 / 2568 | 0.49998742 | 未判为 AI | 8.80 秒 | 4.80 GiB |

DefakerOne2 preview 在 CUDA 上按 BF16、SDPA 和 8,388,608 总像素预算执行，沿整段均匀抽帧并限制最多 32 帧。时延包括解码、预处理和前向，权重加载时间单独发生。黄仁勋视频是实拍素材与 AI 改编的混合样本，分数距阈值约 0.00001258。分数未经概率校准。本次没有运行人脸匹配。

素材转存先验证输入包 SHA256，再验证两条 MP4 并写入网盘。结果目录为 `/mnt/AI_Video_Lab_20261209/sam-jensen-gpu-20261210-r4/`。Job 482249 未分配实例即已取消。A4000 实例 [qj35R3](https://www.matpool.com/user/node-list?keywords=qj35R3) 回显已释放。

## 21:02 GPU 续跑状态（北京时间）

- 20:52 分配一区 RTX 3090（24 GB，报价 ¥1.85/小时）给任务 [482248](https://www.matpool.com/user/job-list?task=482248)。核验 CUDA、BF16 张量、Python 3.12.4、Torch 2.6.0+cu124、Transformers 5.2.0 和持久模型主权重 SHA256。实例直连两个公开视频地址时均发生 SSL 连接重置，两个推理输入均缺失，退出码对应素材缺失。实例 `P4K4v5` 已回显释放。旧 A30 队列 482244 已回显终止。
- 已将验证过的两条视频制作成一个 [输入包](https://github.com/HungriestFool/ai-video-detection-lab/actions/runs/48550579831/artifacts/16408183715)，下载步骤逐条比对 SHA256。输入包 35,663,604 字节，SHA256 `93eb2334de711377536c5f76794384e110a8dcab30aabea0db5933bec274eee9`。
- [续跑任务 482249](https://www.matpool.com/user/job-list?task=482249) 已入队，使用网盘启动入口 `sam_jensen_gpu_r4_entry.sh`。入口先用 [转存脚本](../scripts/stage_sam_jensen_gpu_inputs.sh) 校验并写入持久输入目录，再沿用 BF16、SDPA、最多 32 帧配置，在独立 r4 输出目录评分。任务最后回显排队，尚未分配实例，暂无模型分数。
- 复核 16 区可选 A100 时，所在区域的个人网盘没有本项目。一区保留源权重，继续从一区调度。

## 20:45 状态复核（北京时间）

矩池云再次回显 A30 任务 482244 仍排队，未分配实例。项目网盘未出现 r2 推理目录，两段视频均无已核验的 DefakerOne2 分数。一区 A30、RTX A4000 和 A16 当前无可用库存。P100 有库存，现有试跑按 BF16 配置执行。新版 r3 启动器已从 GitHub 放到 `/mnt/AI_Video_Lab_20261209/sam_jensen_gpu_trial_r3.sh`，包含两段视频的下载地址与 SHA256。r3 尚未提交运行，r2 仍保留队列位置。

- 后续模型推理统一用 CUDA GPU，见 [main 的项目目标](https://github.com/HungriestFool/ai-video-detection-lab/blob/f18a19acc236f79025c34d8793871ee2badb5b52/GOAL.md)。
- Sam 使用 OpenAI 的 Sora 2 宣传片，1280×720、133.696 秒、4,009 帧。MP4 SHA256 为 `8e581c6b3bea6e0cb6356153872f0902d1809e664f64de2607631010d1bc2982`。此前 CPU 前向触及 12 分钟任务时限，原始预测缺失。CPU 工作流已禁用。
- Jensen 使用 [B 站原帖](https://www.bilibili.com/video/BV1VRHr6AEZ6/) 的 [公开转发版本](https://x.com/Bqlsj2023/status/2106899009105526922)。实际下载并解码验证为 960×720、85.635193 秒、2568 帧、12545248 字节。MP4 SHA256 为 `dbb9c999aba4dce4e08c8439f814c335843d5056b50496e11f4fd66126b35573`。这条含有实拍演唱会底片和 AI 改编部分，按独立试跑样本记录。[素材和校验收据](https://github.com/HungriestFool/ai-video-detection-lab/actions/runs/48540820466/artifacts/16401399657)
- Jensen 人脸匹配参考照选用 [NVIDIA Newsroom 官方头像](https://nvidianews.nvidia.com/bios/jensen-huang)。整段画面评分不使用参考照。
- 矩池云任务 482243 实际关联一区 A30 实例 `wJg2eG`。源码包校验通过，系统默认 `python3` 不满足 Python 3.11–3.13，脚本在进入推理前退出。实例列表已回显释放。
- 矩池云任务 [482244](https://www.matpool.com/user/job-list?task=482244) 使用 [r2 启动脚本](../scripts/run_sam_jensen_gpu_trial.sh)，增加 CUDA BF16 和镜像 Python 探测。最后回读为 19:54 提交后排队中，尚无关联实例和有效预测。执行环境随后不可用。
- [r3 启动脚本](../scripts/run_sam_jensen_gpu_trial_r3.sh) 增加经 SHA256 验证的 Jensen 720p 来源，保持 CUDA GPU、BF16、SDPA、全片均匀取样最多 32 帧和阈值 0.5。已上传 r3 脚本，尚未提交 r3 任务。恢复访问后先读回 482244 与持久输出，避免重复启动或覆盖已完成结果。
