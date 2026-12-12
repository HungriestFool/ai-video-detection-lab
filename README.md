# AI 视频检测与目标人脸标注

本项目用 GPU 检测视频是否由 AI 生成。演示支持输入 MP4 和参考照片，在播放器中框出匹配的人脸，并按播放时间显示人脸匹配度和 AI 视频检测分数。

## 检测与演示

| 功能 | 实现 |
| --- | --- |
| AI 视频检测 | DefakerOne2 preview 对整幅视频画面评分，输出全片分数和分段分数。 |
| 目标人脸标注 | YuNet 定位人脸，SFace 对比参考照，输出框坐标和余弦相似度。 |
| 前端播放 | 使用原视频和带时间戳的数据绘制叠层。已交付的演示通常每 0.1 秒更新框和匹配度，AI 分数按 8 秒窗口、2 秒步长预计算。 |

AI 检测分数对应整幅画面。人脸匹配度单独计算。两项分数均未经概率校准。

本地演示需要 Python、FFmpeg、CUDA 和 DefakerOne2 preview 权重。见 [安装、启动与输出格式](docs/target_video_demo.md)。

GPU 演示使用《晚安大小姐》《Uptown Funk》和一条 30 秒 NVIDIA GTC 真人对照片段。见 [演示结果与复现日志](https://github.com/HungriestFool/ai-video-detection-lab/blob/da69506f0f1e09c65feeb90ac0ec1ae735e82e84/reports/bilibili-ai-mv-20261210.md)。

## 基线评测

[DefakerOne2 preview](https://github.com/inclusionAI/DefakerOne2) 和 [Native-Scale 720p](https://github.com/mgiant/Qwen2.5ViT-AIGVDetection) 在 RTX A4000 上评测同一批 300 个视频。共得到 **600 条有效预测**，无错误、缺失或重复。以下结果使用固定阈值 0.5。

| 模型 | GenBuster-200K-mini 准确率 | ViF-CoT 准确率 | FilmBench AI 检出率 |
| --- | ---: | ---: | ---: |
| DefakerOne2 preview | 100% | 66% | 77% |
| Native-Scale 720p | 82% | 72% | 98% |

每个数据集取 100 条，FilmBench 子集全部为 AI 视频。漏检样本另做全帧覆盖复检，并加入真实视频对照。见 [完整评测报告与复现命令](reports/expanded300-r4-verified.md)。

## 接手项目

从 [当前进度](STATUS.md) 和 [接手说明](HANDOFF.md) 开始。仓库保存代码、配置、报告和证据索引。模型权重与原始视频存放在项目网盘。
