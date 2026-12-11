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
| [482259](https://www.matpool.com/user/job-list?task=482259) | 已读回 A2000 CUDA 通过；Hugging Face 下载 SFace 时返回 Errno 99，未进入推理 | Z7a47K 已释放 |

[第三轮启动器](../scripts/launch_bili_identity_gpu_verified_assets_r3.sh) 支持从私有网盘中的公共资产分片重组 ZIP，并校验原始文件 SHA256。网盘备用分片队列卡住后已停止。该轮结束时未生成成片。


[上线前检查](https://github.com/HungriestFool/ai-video-detection-lab/actions/runs/48564922924) 已通过，覆盖 Python 和 Bash 语法以及两条已实测视频的来源证据。编译检查不执行模型前向。

## 权重保留

统一使用持久网盘 `/mnt/AI_Video_Lab_20261209` 保存模型。新权重在实例 SSD 下载或接收后，先校验大小与 SHA256，再写持久目录并重新校验。推理直接引用已验证的持久路径。释放实例前核对持久副本和结果收据。

| 权重 | 持久网盘相对路径 | 当前证据 |
|---|---|---|
| DefakerOne2 preview | `artifacts/models-ms/20261209-ms-03/defakerone2/` | 九个文件已校验，主权重 4,426,558,864 字节 |
| Native-Scale 720p | `artifacts/models/native_scale_sharded/` | 标准分片、索引和转换收据已校验 |
| YuNet | `bili-identity-assets-20261210/face_detection_yunet_2023mar.onnx` | GPU 任务校验通过，文件仍可见 |
| SFace | `bili-identity-assets-20261210/face_recognition_sface_2021dec.onnx` | 已持久化。任务 482260 的日志确认镜像来源校验通过，网盘已观察到最终文件。大小 38,696,353 字节，SHA256 为 `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

## 2026-12-11 双目标演示结果

北京时间 00:52:11 两段 1280×720、60 FPS 成片完成。渲染器在写出最终文件前检查首尾帧解码、分辨率、帧率和总帧数。两段输出均已从网盘取回，文件大小与 GPU 运行收据一致。结果采用上表中的同作者 X 发布版本。

| 视频 | 成片帧数 / 时长 | 人脸检测帧数 | 黄仁勋命中帧 / 相似度中位数 | 马斯克命中帧 / 相似度中位数 | DefakerOne2 全片分数 | 渲染耗时 |
|---|---:|---:|---:|---:|---:|---:|
| [晚安大小姐](https://x.com/garylau_ai/status/2112026052533035156) | 7,109 / 118.48 s | 1,232 | 682 / 0.596 | 734 / 0.625 | 0.8807869099 | 60.55 s |
| [Uptown Funk](https://x.com/garylau_ai/status/2107670481155522952) | 8,581 / 143.02 s | 1,551 | 225 / 0.496 | 728 / 0.567 | 0.9859336483 | 77.31 s |

命中帧统计针对重新检测的帧，两人的计数可以重叠。相似度为各目标已命中帧的余弦相似度中位数，最小相似度 0.45，两个目标的分数差至少 0.05。顶部显示从既有逐样本预测读取的全片 DefakerOne2 分数，按输入 SHA256 与本次原片对应。上述数值适用于演示，未做概率校准。

| 成片 | 字节 | SHA256 |
|---|---:|---|
| `Goodnight_Ojosama_Jensen_Musk_720p.mp4` | 37,045,020 | `54f54fb7be623530c1b6ce09bae1fa8e45bed3cd514043af7d4b48243c2d259e` |
| `Uptown_Funk_Jensen_Musk_720p.mp4` | 64,146,100 | `027feecf3c6729b9f1dca7237c825e3c62aa42c4356ee74fe8a4bae7514bbd64` |

[任务 482260](https://www.matpool.com/user/job-list?task=482260) 从公开镜像恢复 SFace。Wikimedia 原图握手超时后，通过公开原图页下载并上传马斯克参考。任务 [482261](https://www.matpool.com/user/job-list?task=482261) 核验 YuNet、SFace 与两张参考照片，并保存 `bili-identity-assets-20261210/receipt.json`。该轮使用的镜像源缺少 ONNX Runtime GPU 1.20.1，后续固定为可用的 1.20.2。

[任务 482262](https://www.matpool.com/user/job-list?task=482262) 复用已核验的持久权重和参考图，在 RTX A2000 12GB、Torch 2.6.0+cu124 上完成两段渲染，错误 0 条。两个模型的运行记录均显示实际 CUDA 执行，YuNet 106 个、SFace 56 个分析记录中的计算节点使用 CUDAExecutionProvider。矩池云确认 [实例 wOgk0G 已释放](https://www.matpool.com/user/node-list?keywords=wOgk0G)。

### 复现与证据

在一区 PyTorch 2.6.0 CUDA 12.4 镜像中，将 [启动器](../scripts/launch_bili_identity_gpu_resume.sh) 和 [渲染器](../scripts/render_bili_identity_demo_gpu.py) 放入项目网盘根目录。启动器使用新的运行 ID，依赖安装在实例本地盘。

```bash
bash /mnt/AI_Video_Lab_20261209/launch_bili_identity_gpu_resume.sh bili-identity-demo-reproduce-01
```

本次 [网盘成片目录](https://www.matpool.com/user/matbox?path=%2FAI_Video_Lab_20261209%2Fbili-identity-demo-20261211-r6%2F) 在 `/mnt/AI_Video_Lab_20261209/bili-identity-demo-20261211-r6/`，保留两个 MP4、`*.faces.jsonl`、逐片摘要、`verified-video-summary.txt` 和 `gpu-proof.txt`。对应 `bili-identity-demo-20261211-r6-state/` 保存 `runner.log` 和 `exit-code.txt`。

## 双条叠层演示 r7

[矩池云任务 482263](https://www.matpool.com/user/job-list?task=482263) 已执行完成并读回成片。输入使用两支已核验的 720p 作者原片。渲染器按原始输入 SHA256 对齐 r6 CUDA 人脸检测和匹配记录，DefakerOne2 在新租的 RTX 3090 上重新做分段推理。

以完整画面为输入，每个 8 秒窗口按 2 FPS 采样，窗口间隔 2 秒并覆盖片尾。呈现时使用离当前帧最近的窗口中心。红条“伪造率 · 片段”随窗口更新，画面中相同时间戳的两个人脸框共用该值。绿条“匹配度”为各自对参考照的余弦相似度乘以 100。两条分数均未做概率校准。姓名使用独立颜色，分数条也有文字和图标，并在有空间时保持上方姓名、下方双条。

复现需在同一个持久网盘根目录放置 [启动器](../scripts/launch_bili_dual_bars_gpu.sh) 和 [渲染器](../scripts/render_bili_dual_bars_gpu.py)。使用矩池云一区 PyTorch 2.6.0 镜像，指定新的运行 ID。

```bash
bash /mnt/AI_Video_Lab_20261209/launch_bili_dual_bars_gpu.sh bili-identity-demo-20261211-r8
```

渲染命令原样复用原片音轨，并核验原片与输出的音频包哈希、解码、相对起点和时长。逐窗口日志、成片摘要和 GPU 证据在 `bili-identity-demo-20261211-r7/`。

两部新版在北京时间 01:47:19 完成。成片均为 1280×720、60 FPS，首尾视频帧与完整 AAC 音轨均通过解码检查。从输出重新核验了音频包 SHA256、音画相对起点和时长，两条均与原片一致。双人预览已检查。

| 影片 | 成片帧数 | 有效窗口 / 显示过的窗口 | 推理延时 P50 / P95 | 原声音轨 | 文件字节数 |
|---|---:|---:|---:|---|---:|
| 晚安大小姐 | 7,109 | 57 / 57 | 1.059 / 1.085 s | AAC 48,000 Hz，118.528 s | 37,344,623 |
| Uptown Funk | 8,581 | 69 / 64 | 1.067 / 1.096 s | AAC 44,100 Hz，143.058 s | 65,430,505 |

RTX 3090 共输出 126 条有效 DefakerOne2 分段记录，逐条核验窗口区间、帧索引、输出分数及持续覆盖到片尾。单窗口推理 P95 为 1.090 s，首个窗口用时 3.368 s，后续最大 1.239 s，峰值显存分配 4.819 GiB。耗时针对已解码且已采样的帧，包含模型输入处理与同步前向。本演示由计算完成的日志驱动回放。

成片 SHA256：

- `Goodnight_Ojosama_Jensen_Musk_DualBars_720p.mp4` · `f43fe24b8b02ef3c6d2b5c0e0f6cf28e1ba210f9f1b3802ff1fab8b8abc4719b`
- `Uptown_Funk_Jensen_Musk_DualBars_720p.mp4` · `078cef3d2df88806601c1740e2ce58edce5868d3af7fddfaadfd29d178370c1f`

[成片与证据目录](https://www.matpool.com/user/matbox?path=%2FAI_Video_Lab_20261209%2Fbili-identity-demo-20261211-r7%2F) 包含两个新版 MP4、逐窗口记录、两种人物预览、`verified-video-summary.txt` 和 `gpu-proof.txt`。矩池云在北京时间约 01:49 确认实例 [PVJkQE 已释放](https://www.matpool.com/user/node-list?keywords=PVJkQE)。

## NVIDIA 真人对照

来源为 [NVIDIA Newsroom 的 GTC 华盛顿现场录像](https://nvidianews.nvidia.com/file/nvidia-ceo-jensen-huang-gtc-dc-appearance)。浏览器确认发布方播放器输出 1920×1080，约 00:55 有黄仁勋正脸近景，约 01:19 切至舞台全景。正式任务按用户指定截取 00:50–01:20，保留讲话原声。真值来自素材出处。单片包含整段截取区间的 DefakerOne2 分数、同协议的逐窗口分数和重新推理的人脸匹配结果。

| 尝试 | 已核对状态 |
|---|---|
| [482281](https://www.matpool.com/user/job-list?task=482281) | 用户更新范围后取消，qMmlGy 已释放 |
| [482282](https://www.matpool.com/user/job-list?task=482282) | CUDA 版 ONNX Runtime 的 291.5 MB 安装包已下载，继续下载 OpenCV 时到达 150 秒期限，脚本退出码 124，PYblae 已释放 |
| [482283](https://www.matpool.com/user/job-list?task=482283) | FFmpeg 直接读取官方 HTTPS MP4 时发生段错误，任务停止，PRDlpO 已释放 |
| [482284](https://www.matpool.com/user/job-list?task=482284) | 已提交 50 秒起点、30 秒时长的任务。使用 curl 下载公开媒体到实例 SSD，再用 FFmpeg 读取本地文件。整文件 981,076,895 字节，两次下载分别在取得约 169.9 MB 和 129.0 MB 后超时，退出码 28。w0GB7Q 已释放 |

| [482286](https://www.matpool.com/user/job-list?task=482286) | 媒体服务器返回 HTTP 403，字节范围读取停止。wyme6m 已释放 |
| [482287](https://www.matpool.com/user/job-list?task=482287) | 普通顺序下载已读到前置索引并向编码器送入超过 40 MB，随后字体下载超时且软件源找不到备用包，退出码 100。q38QNe 已释放 |
| [482288](https://www.matpool.com/user/job-list?task=482288) | 顺序裁剪与 GPU 环境安装并行，原声剪辑通过校验并落盘后，才等待安装结果、加载字体并开始推理。超 40 MB 后触发 32,768 字节/秒的低速停止条件，输出未满足 30 秒，退出码 1，q1Ebz2 已释放 |

| [482289](https://www.matpool.com/user/job-list?task=482289) | 移除最低下载速率条件，停止于足以出片的约 62.39 MB。原声版已写入网盘并交付，视频与音轨各 30.000 秒，1280×720、60 FPS。实例 w2oz2x 的整段和分段检测均已完成，成片和报告已读回 |

[最新续跑输出](https://www.matpool.com/user/matbox?path=%2FAI_Video_Lab_20261209%2Freal-control-20261211-r8%2F) 和 [状态目录](https://www.matpool.com/user/matbox?path=%2FAI_Video_Lab_20261209%2Freal-control-20261211-r8-state%2F) 在一区网盘。当前 [普通下载裁剪脚本](../scripts/stage_real_control_stream.py) 对输出视频流和音轨分别检查时长。

[正式尝试的网盘输出目录](https://www.matpool.com/user/matbox?path=%2FAI_Video_Lab_20261209%2Freal-control-20261211-r4%2F) 期望写入 `official-input.mp4`、标注版 MP4、逐窗口日志、`gpu-proof.txt` 和 `real-control-summary.txt`。先读回这些证据以及 `real-control-20261211-r4-state/` 的 `excerpt.log`、`runner.log` 和 `exit-code.txt`，核对平台实例状态。复现由 [启动器](../scripts/launch_real_control_gpu.sh) 加 [处理脚本](../scripts/run_real_control_gpu.py) 与已部署的两个渲染模块执行。两脚本以仓库文件名上传至项目网盘根后，传入新的运行 ID、可选输入、裁剪起点和时长。

### 真人样本结果

北京时间 17:33:09 完成。实际输出 1,800 帧，1280×720、60 FPS，视频和 AAC 原声音轨各 30.000 秒。标注版与原声剪辑的音频包哈希相同，音画相对起点均为 0。

| 指标 | 数值 |
|---|---:|
| 整段 DefakerOne2 伪造分 | 0.0109875184 |
| 整段判定 | Real |
| 8 秒分段、2 秒步长 | 12 个窗口 |
| 窗口伪造分最小值 / 最大值 | 0.022979 / 0.377537 |
| 达到 0.5 的窗口 | 0 / 12 |
| 黄仁勋匹配 | 255 / 300 |
| 已匹配帧相似度中位数 | 0.668040 |
| 马斯克匹配 | 0 / 300 |

整段得分与分段得分使用不同窗口。整段前向在 A4000 上使用 32 个均匀采样视频帧，耗时 8.088 秒。原声处理只读入 62,391,010 字节。单条官方真人样本作为本次演示对照。

- 原声剪辑 `official-input.mp4` SHA256 `fa11a5208f51fa8912a502335e6a04b6105106ee9e6d9e639c97e352834873c9`
- 标注版 `Jensen_Huang_Real_Control_DualBars_720p.mp4` SHA256 `de5c41d8966102fd33e9827c1bdd021b1eb9431a26cc439812bf137de824562c`
- 两版 AAC 音频包 SHA256 `72781c69db434765a3b908b26ed8d2367d1979b3da7ad55380367add973a92e3`

[包含成片、窗口分数和 GPU 证据的网盘目录](https://www.matpool.com/user/matbox?path=%2FAI_Video_Lab_20261209%2Freal-control-20261211-r8%2F)。平台在北京时间约 17:35 确认实例 [w2oz2x 已释放](https://www.matpool.com/user/node-list?keywords=w2oz2x)。
