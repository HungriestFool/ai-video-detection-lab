# AI 视频检测与人脸匹配

输入 **一段视频和目标人物的参考照片**。播放器会框出匹配的人脸，并显示 **AI 视频检测分数**和**人脸匹配度**。

| 显示项 | 含义 |
| --- | --- |
| AI 视频检测分数 | 主模型 [DefakerOne2 preview（Qwen3.5-2B 骨干）](https://github.com/inclusionAI/DefakerOne2) 对整幅视频画面的 AI 生成评分。支持全片分数和随播放切换的分段分数。 |
| 人脸匹配度 | 视频里的人脸与参考照的相似度。匹配到目标时，播放器显示对应的人脸框。 |

演示用 **8 秒窗口、2 秒步长**预计算 AI 分数，框和匹配度通常每 **0.1 秒**更新。前端可用原视频和带时间戳的数据自行绘制叠层。两项分数均未经概率校准。

## 运行与实测

- [演示启动与输出格式](docs/target_video_demo.md)
- [三条 GPU 演示样例及复现说明](https://github.com/HungriestFool/ai-video-detection-lab/blob/da69506f0f1e09c65feeb90ac0ec1ae735e82e84/reports/bilibili-ai-mv-20261210.md)
- [固定 300 条视频的评测记录](reports/expanded300-r4-verified.md)
