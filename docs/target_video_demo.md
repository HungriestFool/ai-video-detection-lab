# 指定人脸框与视频 AI 分数演示

输入一段恒定帧率 MP4 和一张只有目标人物正脸的照片。输出带目标人脸框和时间同步分数的 MP4，适用于例如「参考人物照 + 一段生成视频」的演示。代码使用自己的检测与匹配实现。

- **人脸定位**使用 OpenCV YuNet 检框和五点关键点，再用 OpenCV SFace 比较候选人脸与参考照。未达到身份阈值或前两名分数过近时留空。身份相似度只写逐帧记录。
- **AI 视频分数**复用 Native-Scale 720p CUDA 适配器，在原画面上用约 2 FPS 的抽帧形成最多 8 帧的滚动窗口。首次分数在窗口积攒完后显示，每收到约 4 张新抽帧更新，最后补算尾部。短片按可用抽帧打分。百分比是当前窗口的未校准模型分数。
- **时间同步**由预处理生成标注视频，播放时持续更新。每个窗口的结果只从窗口结束帧起显示。第一版走文件输入，不连续接收直播流。
- **使用范围**人脸框表示参考照匹配。AI 视频分数的输入是原画面，属于当前视频片段。两路结果可以独立变化。
- **运行验证**此分支使用仓库已存在的 Native-Scale 适配器。匹配精度与推理吞吐需在演示用视频上实测。0.45 和 0.05 是可调试跑参数。

## 运行

准备 [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)、[SFace 2021dec](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)、FFmpeg（含 libx264）以及 Python OpenCV 4.x。视频评分使用 [Native-Scale 的现有环境与模型配置](native_scale.md)。如使用 r4 分片权重，传入该运行生成的 `native-sharded-config.yaml`，并按其中配置准备权重目录、基础视觉配置及上游代码。

```bash
python scripts/annotate_target_video.py \
  --video case.mp4 --reference portrait.jpg \
  --yunet /path/to/face_detection_yunet_2023mar.onnx \
  --sface /path/to/face_recognition_sface_2021dec.onnx \
  --native-config /path/to/native-sharded-config.yaml \
  --outdir runs/target-demo
```

仅检查人脸框时，将 `--native-config ...` 改为 `--faces-only`，即可用 CPU 运行。输出目录须为新目录，前端可以直接播放 `preview.mp4`。窗口级推理报错会显示分数暂不可用，写入 `scores.jsonl` 并用非零码结束。

| 文件 | 内容 |
| --- | --- |
| `preview.mp4` | H.264 画框视频，保留输入的第一条音轨（如有） |
| `faces.jsonl` | 每帧时间、目标人脸框、检测分数及身份余弦相似度 |
| `scores.jsonl` | 每次更新的 0–1 AI 分数、原视频抽帧索引、窗口时间、耗时和错误 |
| `summary.json` | 匹配帧数、成功和失败窗口统计及最后一个窗口的结果 |

用多人同框、目标离场再进入的素材核查框的正确性。用帧索引核查分数出现时机。极端侧脸、低清人脸以及生成后长相偏离参考照的片段可作为定阈值的样本。
