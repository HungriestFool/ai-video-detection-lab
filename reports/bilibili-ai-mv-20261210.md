# B 站 AI MV 点测与双目标演示

2026-12-10 晚（北京时间）。单段视频评分使用 DefakerOne2 preview，CUDA BF16、SDPA，2 FPS 采样设置，按全片均匀取最多 32 帧，视频像素预算 8,388,608，阈值 0.5。源版本有平台编码和细微时长差异。模型分数用于本次样本点测，未做概率校准。

| 样本 | 实际推理版本 | 分辨率 | 时长 | 采样 | DefakerOne2 | 结果 |
|---|---|---|---:|---:|---:|---|
| [Uptown Funk](https://www.bilibili.com/video/BV1ThpK6dEhU/) | [同作者 X 发布](https://x.com/garylau_ai/status/2107670481155522952) | 1280×720 | 143.06 s | 32/8,581 | 0.9859336483 | 超过 0.5 |
| [晚安大小姐](https://www.bilibili.com/video/BV13bnE6ZEg2/) | [同作者 X 发布](https://x.com/garylau_ai/status/2112026052533035156) | 1280×720 | 118.53 s | 32/7,109 | 0.8807869099 | 超过 0.5 |
| [绅士 Gentle Man](https://www.bilibili.com/video/BV1Nbny69E31/) | [注明 B 站原片的 X 转载](https://x.com/zhousheng6688/status/2124870359732408528) | 1280×720 | 116.01 s | 32/3,480 | 0.1192033631 | 低于 0.5 |
| [Trouble Maker](https://www.bilibili.com/video/BV1nU4g6eEut/) | [比对画面后的作者 X 版](https://x.com/garylau_ai/status/2116399243300872391) | 1280×720 | 131.29 s | 待核验 | 待核验 | 已提交 [482256](https://www.matpool.com/user/job-list?task=482256) |

三条成功记录来自 [A4000 任务 482254](https://www.matpool.com/user/job-list?task=482254)。[逐样本原始记录](bilibili-ai-mv-20261210-r4.verified.jsonl) 含输入 SHA256、实际帧索引和每条耗时。矩池云确认该实例 ZNNk7G 已释放。Trouble Maker 的 A4000 任务 482255 排队时未分配实例，已取消并改投 A2000。作者版比给定 B 站剪辑长约 1.3 秒。

矩池云上的直接下载在请求 B 站网页时返回 HTTP 412。后续检索尚未核对到以下五条的可推理同源文件。

| 视频 | BV 号 |
|---|---|
| 迈克尔·许家印世界巡演 | BV1ztho6uE2G |
| 人生几十年，总会有风雨来陪 | BV1MEhK6VEh2 |
| 许家印空城计结算舞蹈 | BV1cC8B6pEMk |
| 文峰丧胆 | BV19aut64E1G |
| 马斯克和特朗普合唱《APT.》 | BV1kBxF6qEAe |

## 双目标演示续接

输入为上表已完成 GPU 评分的《Uptown Funk》和《晚安大小姐》，位于 `/mnt/AI_Video_Lab_20261209/bili-public-inputs-20261210-r1/`。整段分数从任务 482254 的原始证据读取并校验两条视频的 SHA256。

- 黄仁勋参考为 [NVIDIA Newsroom 官方头像](https://nvidianews.nvidia.com/bios/jensen-huang)。
- 马斯克参考为 [The Royal Society 头像](https://commons.wikimedia.org/wiki/File:Elon_Musk_Royal_Society_(crop2).jpg)，CC BY-SA 3.0，文件用作特征参考。
- [模型与参考照片资产包](https://github.com/HungriestFool/ai-video-detection-lab/actions/runs/48563349607) 含固定 YuNet、SFace 权重和两张参考。ZIP SHA256 为 `3a0472da04fd3ba9f986036177f294419f13be11fab40ac0c3614113a70c74a6`。
- [演示渲染器](../scripts/render_bili_identity_demo_gpu.py) 使用 ONNX Runtime CUDA，记录模型计算节点的实际提供程序，按约 10 Hz 和明显切镜时重新匹配。画面每个框显示对应参考的余弦相似度，顶部显示整段 DefakerOne2 分数。
- [矩池云启动脚本](../scripts/launch_bili_identity_gpu.sh) 对应一区 PyTorch 2.6.0 镜像。已确认 A2000 能加载 CUDA 12.4 和 cuDNN 9.1。直接上传的 ZIP 显示预分配大小，但在 GPU 侧未通过完整 SHA256 校验。

| 任务 | 验证结果 | 实例 |
|---|---|---|
| [482257](https://www.matpool.com/user/job-list?task=482257) | GPU 启动通过，NAS ZIP 校验失败，未做模型前向 | Z9R4Or 已释放 |
| [482258](https://www.matpool.com/user/job-list?task=482258) | YuNet 通过校验，SFace 的 GitHub 公开文件传输读取超时 | qK4YBn 已释放 |
| [482259](https://www.matpool.com/user/job-list?task=482259) | 已投同哈希的 OpenCV 官方 Hugging Face 来源，暂未读回输出 | Z7a47K 已释放 |

[第三轮启动器](../scripts/launch_bili_identity_gpu_verified_assets_r3.sh) 支持从私有网盘中的公共资产分片重组 ZIP，并校验原始文件 SHA256。网盘备用分片队列卡住后已停止。两条人脸演示尚无 GPU 验证及成片。

```bash
#!/bin/bash
set -e
bash /mnt/AI_Video_Lab_20261209/launch_bili_identity_gpu_r1.sh
```

检查 `bili-identity-demo-20261210-r1-state/exit-code.txt`、输出目录中 `gpu-proof.txt`、每段 MP4 与 `verified-video-summary.txt`。预期输出 `Goodnight_Ojosama_Jensen_Musk_720p.mp4` 与 `Uptown_Funk_Jensen_Musk_720p.mp4`。验证出片后检查平台实际释放状态。

[上线前检查](https://github.com/HungriestFool/ai-video-detection-lab/actions/runs/48564922924) 已通过，覆盖 Python 和 Bash 语法以及两条已实测视频的来源证据。编译检查不执行模型前向。
