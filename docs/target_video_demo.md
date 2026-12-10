# 目标人脸与 AI 视频检测

上传一段 MP4 和一张参考照，输出带框视频。播放器在相应视频窗口结束时更新 **AI 视频检测分数（0–1）** 和阈值判定。人脸匹配和整幅视频评分相互独立。画面里没有足够相似的候选人脸时保留空框。

## 启动网页

准备 Python 3.11–3.13、FFmpeg（含 libx264）、支持当前 Defaker 配置的 CUDA 环境，以及已校验的 DefakerOne2 preview 权重。优先复用现有 DefakerOne2 环境，环境安装细节见 [DefakerOne2 适配器](defakerone2.md)。下面以已有的 r4 网盘权重为例：

```bash
source .venvs/defakerone2/bin/activate
python -m pip install -r requirements-target-demo.txt
python scripts/fetch_demo_face_models.py
python scripts/target_video_web.py \
  --defaker-model /mnt/AI_Video_Lab_20261209/artifacts/models-ms/20261209-ms-03/defakerone2
```

打开 [本地演示](http://127.0.0.1:8765)。从其他机器访问时使用可信的 SSH 端口转发。本服务监听回环地址，默认把提交的素材、逐帧框和分数保存在 `runs/target-demo-web`。进度条拖动和回放使用编码后的时间轴。照片需要只包含一张可检测的参考人脸。当前支持恒定帧率 MP4，视频上限 250 MB，照片上限 20 MB。异步分析进度完成后可以正常播放或下载结果。

## 检测方式

| 输出 | 输入和处理 |
| --- | --- |
| 目标人脸框 | YuNet 检框和五点关键点，SFace 对齐并比对参考照。参考照只提取一次特征。身份余弦相似度起始阈值 0.45，领先其他候选的起始分差 0.05。两个演示参数可从启动参数调整。 |
| AI 视频分数 | DefakerOne2 preview 对原视频画面进行前向。约 2 FPS 抽帧，每个窗口最多 8 帧，积累首窗后约每 2 秒的画面时间更新，补算尾部。分数由 Real/Fake 标签组的相对分数计算。 |
| 0/1 判定 | 现有模型配置默认阈值 0.5，判定为「倾向真实」或「疑似 AI 生成」。分数含义是当前已完成片段的模型输出，尚未做概率校准。 |

首个评分窗口的结束点通常约为 3.5 秒。播放器、角落标记和 JSONL 使用同一时间计划。视频很短时，使用可取得的帧并在末尾显示首个分数。前向报错的窗口显示分数不可用，并在输出中保留错误。

## 命令行和逐帧证据

```bash
python scripts/annotate_target_video.py \
  --video case.mp4 --reference portrait.jpg \
  --defaker-model /path/to/defakerone2 \
  --outdir runs/target-demo
```

只检查人脸框时，把 `--defaker-model ...` 改成 `--faces-only`，即可在 CPU 验证目标人物匹配。带评分时，默认读现有 16 GB 起步配置。对新配置或运行平台要单独记录吞吐和错误。

- `preview.mp4` 为 H.264 视频和第一条原始音轨（如有）。
- `faces.jsonl` 记录时间戳、参考人脸匹配状态和框位置。
- `scores.jsonl` 记录评分出现时间、窗口帧索引、分数、标签以及推理错误。
- `summary.json` 汇总有效与失败窗口、匹配帧数以及模型标识。框数和视频真假率分开观察。

## 实测记录

- [端到端集成检查](https://github.com/HungriestFool/ai-video-detection-lab/actions/runs/48484295113/job/148939238890) 使用真实 YuNet 和 SFace，核验从 HTTP 上传到逐帧匹配、目标消失后恢复、标注视频的范围读取及窗口时间。该检查使用可控的评分测试替身。
- [DefakerOne2 真实前向](https://github.com/HungriestFool/ai-video-detection-lab/actions/runs/48484295113/job/148939239048) 使用已核验 SHA256 的 preview 权重、CPU BF16 和由公开照片制成的短片。5/5 帧框出目标，实际最高且唯一窗口的分数为 0.268937，模型判定为 0，单窗前向约 4.96 秒，已导出标注视频。此试跑用于接口验证，未用于测量生成视频检测准确率。

如当前只有 CPU，可在同一 DefakerOne2 Python 环境使用 `--device cpu --dtype bfloat16` 启动。默认配置仍面向 CUDA，实际速度随处理器、分辨率和窗口而变。

## 上游来源

逐帧读图、画框和查看结果的流程参考了 [video-face-forgery-detection](https://github.com/enred233/video-face-forgery-detection/tree/389716e9970a686dfab6f0fcd789bb13ddebbed9)。其大学课程实验采用的数据集掩码和 B4 分类器属于该项目的评测实现。

本仓库直接引入的是 [OpenCV Zoo 固定提交](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7) 的 YuNet、SFace Python 代码，许可证在对应目录。SFace 增加了复用参考特征的相似度接口。两个 ONNX 文件通过脚本从同一固定提交下载，按官方 Git LFS 的 SHA256 和字节数校验。
