# 在 GPU 实例上先测速，再选择下载渠道

本工具可以独立运行，也已由 `cloud_job.sh` 通过可选开关接入。测速脚本本身不安装依赖、不启动模型、不修改 pip 全局配置、不读取账号凭据。

## 最小调用

在实际租用的 GPU 实例中，用镜像已有的 Python 3.8 或更新版本运行即可，不需要 pip：

```bash
python3 scripts/probe_download_sources.py \
  --groups pypi \
  --output /mnt/AI_Video_Lab_20261209/download-probe-pypi.json
```

比较 PyPI 三个渠道，并分别测公开 HF 数据、Defaker 模型的官方与第三方镜像：

```bash
python3 scripts/probe_download_sources.py \
  --groups pypi hf hf_model --include-hf-mirror \
  --label matpool-zone1 \
  --output /mnt/AI_Video_Lab_20261209/download-probe-all.json
```

每次使用新的输出文件名，保留已有测速证据。同组各渠道请求同一文件、相同长度的开头字节，并使用相同限时；各源串行测试，避免并发竞争同一张网卡。

| 组 | 默认样本 | 每源墙钟及 socket 限时 | 调整参数 |
| --- | --- | --- | --- |
| `pypi`、`hf` 数据集 | 2,000,000 字节 | 12 秒 | `--sample-bytes`、`--timeout-seconds` |
| `hf_model` 模型 | 262,144 字节（256 KiB） | 30 秒 | `--model-sample-bytes`、`--model-timeout-seconds` |

两类样本范围均为 65,536–4,000,000 字节，限时范围均为 1–60 秒。模型组采用更小样本和较长限时，以容纳实际测得的首字节等待及较慢传输。socket 不再另设隐藏的 6 秒上限；父进程的墙钟限时仍覆盖整个请求。增加模型限时不会改变其他组，也不会放宽内容校验。

真实测速前必须检测到 `nvidia-smi` 和可见 GPU，防止把开发环境的网络速度当作租用机器的速度。GPU 仅用于确认执行位置；测速不进行 GPU 计算。本地只做以下离线检查：

```bash
python3 scripts/probe_download_sources.py --self-test
python3 scripts/probe_download_sources.py --groups pypi hf hf_model --include-hf-mirror --list-sources
```

只有目标实例实际生成的 JSON 可以支持渠道选择。下文保留第一次实测及其局限；v5 后续已按新版 256 KiB / 30 秒规则完成模型样本测试，约 12.2 秒取得完整样本。新旧规则的证据分别记录，不能把旧测量改写成新结果；最新部署状态见 [STATUS.md](../STATUS.md)。

## 2026-12-09 实例实测与调整原因

证据为 `deployment_evidence/network-diagnosis-20261209-01/network.json` 与 `download-probe.json`。旧吞吐探针统一使用 2,000,000 字节 / 12 秒，实际结果如下（MB/s 按 1,000,000 字节计算）：

| 路线 | 实际观察 | 可作出的判断 |
| --- | --- | --- |
| PyPI 官方、TUNA、USTC | 均为 206，完整样本总体速率分别约 0.711、0.561、1.130 MB/s；USTC 重定向至 TUNA | 该次 PyPI 样本选择 USTC 入口；不代表两个独立下载网络或持续大文件速度 |
| HF-Mirror 数据集 | 206，2,000,000 字节在 6.316 秒完成 | 该次数据集样本合格 |
| HF-Mirror 模型 | 小诊断完整读取 65,536 字节；旧吞吐探针 206，12 秒内读到 674,669 / 2,000,000 字节 | 已观察到可达和数据传输，旧预算不足以完成排名样本；不能称其不可下载 |
| Hugging Face 官方 | 吞吐探针报 `Errno 99: Cannot assign requested address`；独立 HTTPS 诊断达到 12 秒限时 | 该实例、该时刻未成功建立这一下载路线；这些记录不足以单独定位 DNS 或其他网络根因 |
| GitHub、Google Drive 页面 | 独立诊断达到 12 秒限时 | 尚无成功连通证据；不能把 PyPI 或 HF-Mirror 的结果套用到这两条路线 |

这次收到的相关下载响应均为 206，因此调整针对模型样本预算与超时诊断，不是绕过 Range 或 TLS 检查。新默认 256 KiB / 30 秒及 v5 的样本成功都不能保证模型全文件可在某个时间内下载完成。没有修改系统 DNS、代理或网络路由。

## 已核实的来源与文件

2026-12-09 使用常规搜索与 DeepSeek 补充检索交叉核对，并阅读原始官方来源。测速代码固定以下公开入口。

| 组 | 渠道 | 固定文件/身份确认 | 来源说明 |
| --- | --- | --- | --- |
| PyPI | 官方 `files.pythonhosted.org` | uv 0.9.4 的 Linux x86_64 wheel，21,308,444 字节 | [官方版本 JSON](https://pypi.org/pypi/uv/0.9.4/json) |
| PyPI | 清华 TUNA | 同一文件名、大小和 SHA256，实际 PEP 691 索引给出同一路径 | [镜像官方说明](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)、[实际项目索引](https://pypi.tuna.tsinghua.edu.cn/simple/uv/) |
| PyPI | 中国科大 USTC | 同一文件名、大小和 SHA256，实际 PEP 691 索引给出同一路径 | [镜像官方说明](https://mirrors.ustc.edu.cn/help/pypi.html)、[实际项目索引](https://mirrors.ustc.edu.cn/pypi/simple/uv/) |
| HF | Hugging Face 官方 | ViF-CoT-4K `source_videos.zip`，固定 commit 与 LFS SHA256 | [固定版本目录](https://huggingface.co/datasets/JoeLeelyf/ViF-CoT-4K/tree/c9e9b30e47e216f72c50664c43750674a79c0ded) |
| HF | HF-Mirror，显式可选 | 使用相同 repo、commit 和文件路径；完整下载必须匹配官方 SHA256 | [站方说明](https://hf-mirror.com/)；属于第三方，不是 Hugging Face 官方服务或高校镜像 |
| HF 模型 | 官方与显式可选的 HF-Mirror | DefakerOne2 preview 的固定 safetensors 文件，独立于数据集组测速和排名 | [固定模型文件](https://huggingface.co/qcf568/DefakerOne2/blob/00111bb17f534a42fa66ccd07bb82390a0019174/preview/model.safetensors) |

uv 文件：

```text
uv-0.9.4-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
SHA256: d89f88df09d571f6d06228b32a6a71100905eb64343247317d363bcd774ee870
```

两个高校索引的实际 `url` 均为 `../../packages/fa/8a/.../<上述文件名>`，已根据各自索引 URL 解析并固定在代码中。它们的完整 uv 项目索引约 2.49 MB / 2.85 MB，因此每次小测速直接请求已经核验的固定文件 URL，避免反复下载整个索引。若以后镜像搬迁，旧 URL 会明确失败，需要重新核查索引后更新，不会猜测一个替代域名。

索引确认遵循 [PEP 691](https://peps.python.org/pep-0691/) 的文件名、URL、hash 字段。脚本另固定了 uv 前 65,536 字节的 SHA256，该值来自已通过完整官方 SHA256 核验的文件，用于排除错误页或错误内容；它不能代替完整文件校验。

`hf` 数据集组的测速对象固定为：

```text
repo: JoeLeelyf/ViF-CoT-4K
revision: c9e9b30e47e216f72c50664c43750674a79c0ded
file: source_videos.zip
size: 1294907616 bytes
SHA256: 6f47fc9935c6545c7c237a6d15ef8c0e7e26a6826160bb54a6f2f5e83d2c6fae
```

`hf_model` 模型组独立测试：

```text
repo: qcf568/DefakerOne2
revision: 00111bb17f534a42fa66ccd07bb82390a0019174
file: preview/model.safetensors
size: 4426558864 bytes
SHA256: 1e89b8add074c082746481b080cfd079ff801b826e2397bf96ed6ed0b3ac3b7c
```

模型前缀按照 safetensors 的 8 字节小端头长度及 JSON 对象起始检查；若完整头部落在所保留的 65,536 字节前缀中，再解析 JSON。模型文件不会使用 ZIP magic 校验。

这里测公开数据文件，不请求私有或 gated 仓库。不会读取 `HF_TOKEN`、其他环境中的账号密钥、netrc、cookie 或带认证的代理配置，也不会向第三方转发它们。

## 有限流量、限时及结果字段

每次请求都发送精确 `Range`，要求 HTTP 206，以及与固定完整文件大小匹配的 `Content-Range`。如果服务器忽略 Range 返回 200，脚本关闭响应并记录失败，不继续读取一个大型完整对象。重定向响应体不被整体读取；最多允许六次 HTTPS 重定向。所有 TLS 连接保持系统默认的证书与主机名验证，不使用 `--trusted-host` 或关闭验证。

独立工作进程实施每源墙钟限时，覆盖 DNS、连接、TLS、重定向和读取。读取的响应体受上限控制；网络协议头与 TLS/TCP 开销不属于文件响应体计数。只有完整读到相同长度、内容检查通过的样本才有资格参与选择。

JSON 包含：

- `source_id`、来源类型、固定原始 URL 与来源证据。
- `success`、`http_status`、`bytes_read`、`ttfb_s`。
- `sampling_by_group` 给出各组的实际采样字节数及限时；旧的顶层 `sample_bytes_per_source`、`timeout_seconds_per_source` 保留为 PyPI / 数据组配置。逐源结果另记录实际 `requested_bytes`、`timeout_seconds` 与 `socket_timeout_seconds`。
- `http_response_received`、`range_validated`、`sample_complete`、`probe_outcome` 区分完整合格样本、已可达但只传输部分样本、内容校验失败、未建立连接。`reachable_partial_sample` 不参与排名，速率字段保持 null；它表示本次预算内未完成，不能解释成整条渠道不可下载。
- `elapsed_s`、`bytes_per_second`：从请求开始到读完样本的总体速率，包含连接与首字节等待。
- `transfer_bytes_per_second`：扣除首字节等待后的读流速率，作为补充。
- 最终域名、重定向链、样本 SHA256、错误类型。
- 执行时间、可见 GPU 名称和驱动版本、Python 版本；不收集主机名、IP、GPU UUID、账户信息。

最终 URL 与重定向的 query 全部脱敏，避免把 CDN 临时签名放入证据。所有请求的域名限制在已列出的来源及常见官方分发域；出现新的 CDN 域名会明确失败并要求来源审查，而不会自动放宽条件。

同组成功样本的 SHA256 还会互相比较。若有差异，优先以成功的官方响应为参照排除不一致镜像；若官方不可用且成功镜像内容相互冲突，该组不会选择一个赢家。

`selected.pypi`、`selected.hf`、`selected.hf_model` 分别给出依赖、数据集、模型对应渠道的初步赢家，以及后续完整下载必须验证的大小与 SHA256。两个 HF 组都有独立的 `endpoint`，不能把一个组的排名套给另一个组，也不能直接比较不同采样长度的组间速度。`full_file_sha256_verified` 始终为 false：测速只取小前缀，没有下载和验证整个文件。没有合格渠道时该组为 null，脚本返回 1。若原因是部分传输超时，可为该组所有渠道统一减小样本或增加限时，再保留新的测量；不能把未完成的样本伪装成测速成功。没有额外的最低速率门槛，慢但完整且校验通过的样本仍可被选中。

小文件前缀会受到连接延迟、缓存、瞬时抖动影响，不能保证持续下载十几 GB 时仍保持相同排名。渠道重定向到相同最终域名的情况也会保留在证据中。

## 与部署流程的接入建议

这是独立测速入口，不会自行启动完整实验。统一部署脚本可以按以下契约读取结果：

1. 在目标实例创建日志目录后、安装依赖前运行测速，把 JSON 保存到 `/mnt`。
2. 要下载 uv 时读取 `selected.pypi.download_url`，仍使用代码中的固定完整 SHA256 和大小校验。保留原有下载来源和 hash 收据；不要执行只下载了前缀的文件。
3. 普通 PyPI 依赖可在一次安装命令中指定该组的 `index_url`。固定已选版本，避免为这次实验永久修改整台机器的全局镜像设置。
4. 数据集下载读取 `selected.hf`，Defaker 模型下载读取 `selected.hf_model`，各自保持官方 repo、commit、文件路径、大小和 SHA256。第三方镜像仅传输这些公开文件，不携带访问令牌。
5. CUDA 专用 PyTorch wheel、GitHub 上的 Python 构建包和 Google Drive 模型权重是独立路线。PyPI 测速赢家不能直接作为它们的测速结论；需要各自固定文件后再测。

数据准备脚本已提供入口：

```bash
python3 scripts/prepare_datasets.py --root /mnt/AI_Video_Lab_20261209/artifacts/data \
  --mode full --hf-endpoint https://hf-mirror.com
```

`--hf-endpoint` 也可由 `AIV_HF_ENDPOINT` 给出，默认保持官方源。参数严格只接受 `https://huggingface.co` 或 `https://hf-mirror.com`，不接受额外路径、端口、认证或 query。ZIP、视频和 FilmBench CSV 的 resolve 下载地址使用选定端点；CSV 保持预先核实的完整 SHA256。逐视频 SHA 默认由官方 `paths-info` 获取；指定下面的 `--filmbench-catalog` 时改用已核验的官方离线目录，不从第三方传输源取得唯一校验依据。固定 revision 与校验值不变。清单中的 `download_endpoint` 记录本次配置；复用已经校验的本地文件时，不意味着文件在本次重新通过该渠道下载。

### FilmBench 官方元数据离线目录：本地实现完成，尚未部署到 v5

`prepare_datasets.py` 已加入 `--filmbench-catalog`，随本地项目提供 `configs/filmbench-smoke10.catalog.json`。它来自固定 revision 的官方 `paths-info` 响应，获取时间为 **2026-12-09 10:22:54 UTC**；不以第三方镜像提供的内容作为唯一校验基准。

| 项目 | 固定信息 |
| --- | --- |
| 目录文件 | 2,380 字节，仅包含 JSON 元数据 |
| 目录 SHA256 | `ed61b75b03167f7743c40379377b0aaac376e62d5cd4a2aab17b8b144c4163f4` |
| 数据集版本 | `skylenage/FilmBench` / `1ac4811a5553935c8c4ac56a55ecb2e3c9ee99b8` |
| 覆盖内容 | 固定 seed 2026 的 10 条预选视频，逐项记录 `path`、`size_bytes`、`sha256` |
| 登记的视频总大小 | **150,029,032 字节**；这是待下载视频的大小，不是已经下载的内容 |

加载器先验证目录的固定 hash、schema、repo/revision、官方来源和 CSV 指纹，再检查路径安全性、条目大小/hash、重复项和所选样本覆盖。目录只覆盖这 10 条，不能直接服务 `--full-filmbench` 或其他未覆盖的样本选择。通过后按已选 endpoint 下载视频，仍须逐个核对完整大小和 SHA256，清单保存目录来源信息。

以下命令适用于包含这项新增实现的本地/后续部署源码：

```bash
python3 scripts/prepare_datasets.py \
  --root /mnt/AI_Video_Lab_20261209/artifacts/data \
  --datasets filmbench --mode smoke \
  --hf-endpoint https://hf-mirror.com \
  --filmbench-catalog configs/filmbench-smoke10.catalog.json
```

**截至 2026-12-09 10:32 UTC，这项实现尚未部署到正在运行的 v5，所选 10 条 FilmBench 视频没有下载。** 当前继续优先完成已校验 GenBuster 10 条的 Defaker 首轮，不等待 FilmBench。

原有 FilmBench CSV 仍可复用：12,978,024 字节，SHA256 `6a474f3082ef503709af1d7e9b7336936d46a58a2fac28b05efcb6be5f577ce5`。CSV 用于样本选择；离线目录补充逐视频的官方 SHA256，两者作用不同。

## 矩池云官方提供的换源方式

[矩池云 FAQ](https://matpool.com/supports/reference/faqs) 说明可执行镜像中的 `/public/script/switch_pip_source.sh` 交互换源，也可使用 `pip install ... -i <索引>` 临时指定。FAQ 描述了部分镜像预设国内源，但这不能证明自定义容器入口已经激活同样的 Python、conda 或 pip 配置，更不能证明某源在当前区域最快。

[矩池云官方 Matools 仓库](https://github.com/matpool/matools) 也提供 pip、conda、apt 换源脚本。本工具仅核实这些官方操作入口，不自动执行全局换源脚本；实际渠道选择以 GPU 实例的测量证据为准。
