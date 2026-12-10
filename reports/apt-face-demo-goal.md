# APT 单人演示与整视频对照

用 DefakerOne2 preview 对每个视频做一次整视频推理。APT 输入为用户上传、未裁剪的原始 MP4。Sam 的身份识别单独计算人脸框和参考照相似度。界面展示「整段视频 · AI 检测分数」及「人脸相似度 · Sam」。检测分数是两类标签归一化后的模型输出，未经概率校准。

## 对照素材

| 样本 | 输入 | 素材状态 |
| --- | --- | --- |
| APT | 用户提供的完整 26.053 秒、1276×718 MP4 | 已上传到矩池云项目网盘，页面回显 2.81 MB。输入 SHA256 锁定为 `041ac9ef9ee0b822a04d68889e0dd5d7fe2598d5fb79b873525b5dfaf6755d1a`，运行脚本先核验完整字节。 |
| 真人对照 | OpenAI Podcast 第一期，13:50–14:05，共 15 秒 | [OpenAI 官方视频](https://www.youtube.com/watch?v=DB9mjd-65gw&t=830s)。[对话时间戳](https://ulisten.ai/channels/openai/sam-altman-on-agi-gpt-5-and-whats-next-the-openai-podcast-ep_DB9mjd-65gw/transcript)显示 Sam 在 13:46–14:31 发言。片段尚未导出或做画面核验。 |

真人录像与原有 TED 参考照来自不同场合。两条视频使用同一模型、设置和判定阈值，保留实际采样帧索引。以 2 FPS、最多 32 帧，从整条视频均匀采样未裁剪的画面。视频级分数每条只出一次，全程展示，不依赖 Sam 是否出框。

## 当前状态

- [x] 重用正式评测的整视频前向，更新演示和验证器。验证器核对原始视频哈希、采样首尾、视频帧数及唯一一次整视频评分。
- [x] 固定一条独立真人对照来源和 15 秒时间区间。
- [x] 核验 APT 原片字节及可读取性。真人片段尚未入库。
- [x] 保存 APT 整视频评分、实际帧索引和运行记录。
- [ ] 用同配置完成真人对照。
- [ ] 重新导出演示并核对原片音轨、尺寸和时长。
- [ ] 如使用矩池云，核验结果持久化和停机状态。

此前 APT 人脸裁剪版的 13 个窗口和全片 312 帧出框记录只保留为[历史诊断](evidence/apt-face-demo-cpu.validation.json)。此前 RTX A6000 P6R4Yn 已释放，人脸裁剪复跑草稿未提交，已被这一整视频协议取代。2026-12-10 15:16（北京时间），矩池云正式接收 `apt-whole-video-compare-r1`（编号 `482237`，列表 ID `wjR8oL`）。选用 1 张 A4000、PyTorch 2.6.0 / CUDA 12.4。通过网盘上的 [运行脚本](../scripts/run_apt_whole_video_matpool.sh) 启动。原片先评分，随后获取和评分官方真人片段。输出根为 `/mnt/AI_Video_Lab_20261209/apt-whole-video-20261210-r1/`。平台已分配实际实例 `qgy60l`，最后读到任务运行中。已下载原始启动日志，其中原片及其实例副本、r4 源码包和 DefakerOne2 主权重均通过 SHA256，实际环境报告 `Torch 2.6.0+cu124`、`TorchVision 0.21.0+cu124`、`NVIDIA RTX A4000`。内置浏览器随后断开，无法读回 `apt-scores.jsonl`、`real-scores.jsonl` 或 `exit-code.txt`，也未核验平台停机。启动器内设 13 分钟命令期限。恢复后先看任务 `482237` 和关联实例 `qgy60l`，再读该运行目录的现有结果。

### 矩池云任务进度

- r1（`482237`，实例 `qgy60l`）校验原片、代码包和模型权重 SHA256 后，在安装依赖时超时。已读回退出码 124，目录中无原片和真人评分，实例页显示已释放。
- r2（`482238`）已提交到同规格 A4000，使用 [r2 启动器](../scripts/run_apt_whole_video_matpool_r2.sh) 复用正式 r4 通过的清华 PyPI 镜像、依赖检查和镜像 Torch 2.6。新输出目录 `/mnt/AI_Video_Lab_20261209/apt-whole-video-20261210-r2/`。
- r2 使用可直接下载的 [2024 达沃斯世界经济论坛录像](https://commons.wikimedia.org/wiki/File:Human_connection_is_still_important_to_people_Sam_Altman.webm) 作为 15 秒真人对照，冻结 00:05–00:20。原定 OpenAI Podcast 片段尚未取得。r2 在 A4000 实例 `wQMkWR` 上完成 APT 推理。真人源在下载阶段发生 `curl (28) SSL connection timeout`，收到 0 字节，任务退出码为 28。

## r2 已核验的原片结果

| 项目 | 数值 |
| --- | --- |
| 整视频 AI 标签分数 | 0.010987688140719395 |
| 0.5 阈值标签 | Real |
| 采样 | 625 帧中均匀抽取 32 帧，首尾索引 0 和 624 |
| 推理耗时 | 5.414 秒 |
| PyTorch 峰值显存分配 | 4.859 GiB |
| 运行错误 | 无 |

[逐帧索引及原始预测字段](evidence/apt-whole-video-r2.prediction.json)。APT 原片按 8,388,608 视频像素预算、BF16 / SDPA 单次前向。分数是模型对真假标签的条件分数。若按用户提供的 AI 样本标签，这次判为漏检。真人 15 秒素材尚无结果。r1 实例已读回释放，r2 命令已退出，浏览器在平台释放状态的复查前断开。

## 复现命令

将 OpenAI 发布的原始录像保存为 `openai-ep1.mp4`。在项目根目录用已校验的原片和 DefakerOne2 preview 权重运行：

```bash
mkdir -p apt-whole-video-pair
ffmpeg -nostdin -n -ss 00:13:50 -i openai-ep1.mp4 -t 15 -map 0:v:0 -map '0:a:0?' \
  -c:v libx264 -crf 18 -c:a aac apt-whole-video-pair/sam-real-15s.mp4
printf '%s\n' \
  '{"sample_id":"apt-full","dataset":"sam_demo","path":"apt-original.mp4"}' \
  '{"sample_id":"sam-real-15s","dataset":"sam_demo","path":"apt-whole-video-pair/sam-real-15s.mp4","label":0}' \
  > apt-whole-video-pair/manifest.jsonl
sha256sum apt-original.mp4 openai-ep1.mp4 apt-whole-video-pair/sam-real-15s.mp4
python src/aidetect/models/defakerone2.py --manifest apt-whole-video-pair/manifest.jsonl \
  --data-root . --config configs/models/defakerone2_16gb.yaml \
  --model-path /path/to/verified/defakerone2/preview \
  --output apt-whole-video-pair/whole-video-scores.jsonl
```

演示导出入口为 `scripts/render_apt_face_demo.py`，默认采用正式的 16GB 模型配置。其参数包括 `--video`、两张已选参考照 `--sam` 和 `--dario`、YuNet/SFace 权重目录 `--assets`、完整简体中文字体 `--font`、`--defaker-model`、`--device` 和 `--outdir`。Dario 参考照用于区分原片另一张脸。最终用 `python scripts/verify_apt_face_demo.py <输出目录> <原片 MP4>` 核对视频、音轨和整视频评分记录。
