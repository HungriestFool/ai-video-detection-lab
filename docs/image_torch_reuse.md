# 可选：复用镜像内的 Torch

当所选镜像确实提供可运行的 Python 3.11-3.13、Torch 2.6.x、TorchVision 0.21.x 和 CUDA/BF16 时，可设置 `AIV_REUSE_IMAGE_TORCH=1`。默认不设置时，两套 setup 的原安装流程保持不变。

```bash
AIV_REUSE_IMAGE_TORCH=1 \
DEFAKER_PYTHON=/root/miniconda3/bin/python \
DEFAKER_VENV=/root/ai-video-runtime/venvs/defakerone2 \
bash scripts/setup_defakerone2.sh

AIV_REUSE_IMAGE_TORCH=1 \
NATIVE_SCALE_PYTHON=/root/miniconda3/bin/python \
NATIVE_SCALE_VENV=/root/ai-video-runtime/venvs/native-scale \
bash scripts/setup_native_scale.sh
```

这些是目标云机上的命令。本地只做了语法和模拟元数据验证，没有用下载一套 Torch 的方式声称验证了目标 GPU。

## 具体行为

两个环境均由**实际带有预装 Torch 的同一个基础 Python**创建，使用 `venv --system-site-packages`。它们复用基础环境的 Torch/TorchVision 代码与动态库，分别在各自环境内安装 Transformers、huggingface-hub 和 tokenizers。不能用一个独立的 Python 3.12 环境通过 PYTHONPATH 借用 Python 3.11 的二进制包。

两套 Hugging Face 依赖不能合并：Transformers 5.2.0 需要 Hub >=1.3,<2 和 tokenizers >=0.22,<=0.23.0；5.27.0 需要 Hub >=2.4,<3 和 tokenizers >=0.23.1,<0.24。setup 会让三者都实际位于对应 venv 中，检查模块导入路径，并检查所需依赖的完整闭包。

准备阶段验证基础包的模块版本与分发元数据、CUDA 可见性、BF16 小矩阵运算和 TorchVision 的 CPU 编译算子。基础环境不符合要求会停止，**不会自动退回下载另一套大型 Torch**。脚本生成约束，锁定基础 Torch、TorchVision 和已存在的 NVIDIA/Triton 包版本；安装前检查 pip dry-run 计划，若计划包含 Torch、TorchVision、Torchaudio、Triton 或 NVIDIA 二进制包则拒绝继续。完成后再次确认 Torch/TorchVision 的模块路径和版本与基础环境一致。

复用环境不接受一个已经使用普通隔离方式安装过包的旧 venv。遇到该情况应明确选择一个新 venv 路径，不能靠更改 `pyvenv.cfg` 掩盖已有 Torch。复用模式也不无条件升级 pip；使用标准库自带 ensurepip，要求 pip >=22.2，以支持安装计划检查。

## 限制与结果记录

`--system-site-packages` 会暴露基础环境的其他包，因此不是完整的依赖隔离。无关应用的旧依赖可能让全局 `pip check` 报错。复用模式会核验模型所需包及其递归依赖，当前 Hugging Face 栈的冲突仍然失败；它不会把所有 `pip check` 失败一律忽略。可见的旧版科学计算或音频包仍可能影响自动导入，因此最终的模型类导入、处理器与真实视频前向仍必须通过。不要把元数据兼容等同于模型已运行成功。

每个 venv 保存 `image-torch-base.json`、`image-torch-constraints.txt`、安装计划/报告和 `image-torch-validation.json`；关键验证内容同时输出到任务日志。模型实际读取的 Transformers/Hub/tokenizers 来自本 venv，Torch/TorchVision 来自记录中的基础环境。

复用 Torch 可以省去重复安装大型 CUDA 依赖，但不能解决其他下载源的网络故障。应先在目标云机使用已有 Python、pip 或 curl 测试真实文件下载，确认候选源的可达性与吞吐，再安装小依赖、下载权重和数据。不要把本地网络测试当成云端测速，也不要先下载 uv 才开始探测已有 Python。

## 原始依据

- [PyTorch 2.6.0 与 TorchVision 0.21.0 官方安装配对，包括 CUDA 12.4](https://pytorch.org/get-started/previous-versions/)
- [Python 的 venv 包可见性与优先级](https://peps.python.org/pep-0405/)
- [Transformers 5.2.0 发布依赖元数据](https://pypi.org/pypi/transformers/5.2.0/json)
- [Transformers 5.27.0 发布依赖元数据](https://pypi.org/pypi/transformers/5.27.0/json)
- [pip install 的 dry-run、report、constraints 和 no-deps 选项](https://pip.pypa.io/en/stable/cli/pip_install/)
