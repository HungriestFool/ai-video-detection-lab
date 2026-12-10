# AI 视频检测实验

输入一段视频，输出 AI 生成分数和真假分类。当前比较两条可部署路线：多模态模型 **DefakerOne2** 与纯视觉模型 **Native-Scale**。

**当前状态：已准备模型适配器、数据脚本和评测流程；尚无 GPU 实测结果。** 不用论文中的成绩替代本项目实验结果。目标与进度见 [GOAL.md](GOAL.md)，执行顺序见 [PLAN.md](PLAN.md)。

继续开发前，先读 [当前进度](STATUS.md) 和 [接手说明](HANDOFF.md)，再核对云端最新日志。两份文件记录实际部署版本、已发现的失败、下一步和恢复命令，供其他开发者或 AI 继续推进。

## 指定人脸与视频检测演示

上传视频和参考照片，播放器显示匹配的人脸框和随播放更新的 DefakerOne2 视频检测分数。见 [演示启动和复现说明](docs/target_video_demo.md)。

## 首轮实验

| 项目 | 配置 | 首轮用途 |
| --- | --- | --- |
| [DefakerOne2](https://github.com/inclusionAI/DefakerOne2) | preview 权重；视频输入；最多 32 帧；BF16 | 多模态基线，输出 Real/Fake 相对分数 |
| [Native-Scale](https://github.com/mgiant/Qwen2.5ViT-AIGVDetection) | 720p 专用权重；视觉编码器与分类头；中心 8 帧 | 纯视觉基线，输出单 logit 的 sigmoid 分数 |
| [GenBuster-200K-mini](https://huggingface.co/datasets/l8cv/GenBuster-200K-mini) | 下载全部 4,800 真实 + 5,000 AI 视频 | 首轮固定 5 真 + 5 假；全量供后续微调准备 |
| [ViF-CoT-4K source videos](https://huggingface.co/datasets/JoeLeelyf/ViF-CoT-4K) | 下载全部 3,502 真实 + 3,502 AI 视频 | 首轮固定 5 真 + 5 假；全量供后续微调准备 |
| [FilmBench](https://huggingface.co/datasets/skylenage/FilmBench) | 全集 9,213 个生成视频，首轮仅下载 10 个剧情片段 | AI 剧情内容外部检查，只计算 AI 检出率 |

两个模型读取**同一份 30 条清单**，形成 60 条正式预测。正式运行前各模型先处理同一个视频，检查加载、解码和输出是否正常；这 2 条预检结果另存，不混入正式指标。

DefakerOne2 适配器当前是视频输入基线，未实现论文全部 entropy routing 和融合步骤。两个模型的抽帧与缩放方式不同，均写入运行记录。分数都使用 0.5 的初始阈值，但不视为已经校准的现实概率。10 条/数据集用于验证部署和发现失败案例，不能据此稳定排名。

## 准备环境和数据

建议在支持 BF16 的 CUDA GPU 上运行。两个模型使用独立虚拟环境；主脚本只依赖 Python 标准库。先在项目根目录执行：

```bash
bash scripts/setup_defakerone2.sh
bash scripts/setup_native_scale.sh

python3 scripts/prepare_datasets.py \
  --root /mnt/ai-video/data --mode full
```

`full` 下载两个完整的真假混合数据集，并下载选定的 10 条 FilmBench 视频。需要先快速跑通时可用 `--mode smoke`，仅下载首轮 30 条；后续 `full` 仍保持相同首轮样本。两个 ZIP 共约 6.75 GB，保留 ZIP 与解压视频约需其两倍空间，另计模型和缓存。

模型下载命令和固定 revision 见 [DefakerOne2 部署说明](docs/defakerone2.md) 与 [Native-Scale 部署说明](docs/native_scale.md)。默认 Native-Scale 下载入口为：

```bash
.venvs/native-scale/bin/python scripts/fetch_cv_weights.py \
  --variant 720p \
  --output-dir /mnt/ai-video/models/native_scale \
  --base-output-dir /mnt/ai-video/models/Qwen2.5-VL-3B-Instruct
```

## 运行两个模型

权重准备好后执行：

```bash
bash scripts/run_baselines.sh \
  --manifest /mnt/ai-video/data/manifests/smoke.jsonl \
  --outdir /mnt/ai-video/runs/first-baseline \
  --defaker-model /mnt/ai-video/models/defakerone2/preview \
  --native-checkpoint /mnt/ai-video/models/native_scale/Qwen2.5ViT-720p.pth \
  --native-base /mnt/ai-video/models/Qwen2.5-VL-3B-Instruct
```

默认使用项目下 `.venvs/defakerone2` 和 `.venvs/native-scale`；也可设置 `DEFAKER_VENV`、`NATIVE_SCALE_VENV`，或传 `--defaker-python` / `--native-python`。`--data-root` 改变清单中相对视频路径的解析基准；已生成的数据清单使用绝对路径。全部参数见 `bash scripts/run_baselines.sh --help`。

脚本顺序执行两个预检，再运行通过预检的模型。某模型失败时保存日志、已有预测及失败状态，继续检查另一模型。没有成功生成的预测不会被补成真假分数。报告同时显示成功数、错误数和缺失数；有失败时返回非零状态。每次须使用新的输出目录。

输出目录包含锁定的输入清单、预检结果、两份正式 JSONL、`status.json`、日志，以及 `evaluation/report.md`、`metrics.csv`、`predictions.csv` 和 `results.json`。

## 数据与指标约定

清单每行至少包含：

```json
{"sample_id":"example-0001","path":"/mnt/ai-video/data/example.mp4","dataset":"example","label":1}
```

0 表示真实，1 表示 AI。预测文件的 `label` 与 `pred_label` 是预测，`true_label` 是真值；评测脚本始终以输入清单的真值为准。混合数据集报告准确率、平衡准确率、误报率、AI 检出率及混淆计数。FilmBench 只有 AI 样本，只报告检出率、漏检与失败情况。

详细数据版本、许可、抽样方法、分组划分和已知来源限制见 [数据说明](docs/datasets.md)。微调前须保留测试样本，核对视频来源与重复内容，使用独立验证集选阈值；不得用首轮 30 条结果反过来挑更容易的样本。

## 仓库内容

仓库保存自有适配代码、固定配置和实验说明。模型、原视频、上游源码、缓存、账号凭据与原始运行日志由 `.gitignore` 排除。Native-Scale 上游代码和权重虽可公开下载，当前核对未找到明确 LICENSE；各数据集还可能附带原始视频来源条款，详见对应文档。

本地检查：

```bash
python3 -m unittest discover -s tests
python3 -m compileall -q src scripts
bash -n scripts/run_baselines.sh
```

这些检查不替代真实 GPU 加载和视频推理。
