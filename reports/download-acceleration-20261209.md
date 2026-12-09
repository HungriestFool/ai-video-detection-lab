# 本次下载瓶颈、候选办法与实测结果

更新：2026-12-09 13:04 UTC。此文件记录数据传输实验，不代表模型效果。

## 已确认的问题

原来的固定样本准备器从 ZIP 中提取一个视频时，依次请求 local header、文件名、压缩正文。本批 GenBuster 和 ViF 选中成员均小于 4 MiB，未扣缓存及重试时共需至少 600 次 Range 操作。每次使用 `urllib.request.urlopen`；Python 官方说明这种客户端会发送 `Connection: close`。实际 GPU 日志出现 TimeoutError、URLError 和 RemoteDisconnected 重试，因此频繁的小请求是可优化因素。尚未分别测量 DNS、TLS、重定向和正文等待的占比，不把全部耗时归因于一个网络设置。

GenBuster 100 条与 ViF 100 条的完整视频合计 74,443,336 字节；两套完整 ZIP 合计 6,753,232,758 字节。直接改为整包下载会显著增加字节量。FilmBench 100 条为 1,636,604,076 字节，占固定 300 条视频总字节数约 95.65%，需要另看大文件持续吞吐。

## 已实际采用的加速

新脚本 `scripts/stage_selected_data_fast.py` 把一个 ZIP 成员合并为一个有界 Range，严格核对 HTTP 206、Content-Range、完整成员 CRC32、已知 SHA256，并记录完整文件 SHA256。文件先在本地 SSD 验证，再复制到独立 NAS 临时文件、复核并原子发布。它与原下载器使用不同临时文件名，固定样本与标签保持一致。

通过矩池云正常容器启动入口运行独立 CPU 任务，1 区 4 vCPU / 16 GB RAM / 40 GB SSD，标价 0.40 元/小时。运行 ID 为 `20261209-fastdata-01`；源包 SHA256 为 `52e4b5a89a4e46a49a24bc3ef4542a9f5b6abcc39541e9408863593966b2e8fc`。该任务不连接或修改原 GPU 进程。

### 同节点、同视频的渠道探测

探测直接调用网络读取，不使用已下载文件的命中耗时；两种来源同时测试相同固定样本，每个数据集一个样本。

| 数据集 | HF-Mirror | Hugging Face 官方直连 |
| --- | --- | --- |
| GenBuster | 成功，6.923 秒，253,906 响应字节 | 38.014 秒内未完成，URLError |
| ViF | 成功，5.432 秒，226,169 响应字节 | 38.012 秒内未完成，URLError |

这只是两个小样本的节点实测，不能外推整个互联网的最快来源或大文件峰值速率。两个数据集随后都选择镜像源，每集 4 个线程，总计最多 8 个。

### 实际完成量

| 数据集 | 校验完成 | 真正新增原子发布 | 已有文件复用 | 与主任务同时完成后复用 | 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GenBuster | 100/100，0 错误 | 0 | 100 | 0 | 1.485 秒，仅复核已有文件 |
| ViF | 100/100，0 错误 | 30 | 68 | 2 | 84.802 秒 |

ViF 成功响应字节共 8,030,074；不包含失败尝试的传输字节，也不是全套 100 条视频的下载字节数。CPU 任务总耗时 128.18 秒（包含渠道探测），13:01:52 UTC 两子任务退出码均为 0。随后已在实例界面确认临时 CPU `PYbkNV` 释放，原 GPU `Zrm7EN` 保持运行。

13:02 UTC 回读原任务日志：212/300 已验证、0 终止错误，进入 FilmBench 下载。该时刻尚未确认 300 视频完成，也尚无新 600 条基线结果。

## 其他方法的适用范围

| 办法 | 对本次任务的判断 |
| --- | --- |
| HF-Mirror + hfd / aria2 | 官方提供并行和续传工具，适合下载仓库中的完整文件。不能直接指定 ZIP 内的成员；整包方案先测持续速率再决定。 |
| HF 官方 hf_xet 高性能模式 | 仅在真正经过 hf_xet 的 SDK 路径上有效，不能改变本项目自定义 urllib Range 代码的行为。旧 `HF_HUB_ENABLE_HF_TRANSFER` 已废弃。 |
| 受控文件中转后由服务器拉取 | 已用于 Native 权重：四份标准 safetensors、索引和证明全部在 GPU 侧校验并持久化。不同文件仍需实际测速。 |
| ModelScope 同一官方版本 | Defaker 的官方同版本权重已经通过此渠道取得；未确认本次三套数据均存在同内容的官方 ModelScope 镜像，不能擅自换成其他数据。 |
| 矩池云新版客户端 HTTP/S3 导入 | 官方支持直接导入网盘、断点续传和 1–5 个传输任务并发；本会话没有连接桌面客户端，因此没有宣称已启用。旧版 Hugging Face / ModelScope 专用导入入口已下线。 |
| 浏览器网盘线路切换 | 官方建议优先专线/专线2；本轮浏览器原 1.34 GB 上传仍很慢，3% 时取消，不能以小文件 100% 进度代替完整上传确认。 |

尚未改动代理、防火墙或用户 VPN。公开入口可达并不等于实际文件 CDN 或 Xet 路径可达；提升线程数不会修复无法建立的连接。下一步只根据完整成功文件、实际传输字节和超时情况选择渠道。

## 原始资料

- [Python 3.11 urllib.request：Connection: close](https://docs.python.org/3.11/library/urllib.request.html)
- [Requests：Session 连接复用](https://requests.readthedocs.io/en/latest/user/advanced/)
- [HF-Mirror 使用说明](https://hf-mirror.com/)
- [hfd 作者工具说明](https://gist.github.com/padeoe/697678ab8e528b85a2a7bddafea1fa4f)
- [Hugging Face 环境变量及 hf_xet](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)
- [矩池云新版客户端导入与传输](https://www.matpool.com/supports/use-matpool-desktop)
- [矩池云线路选择 FAQ](https://www.matpool.com/supports/reference/faqs)

具体节点证据保存在 `deployment_evidence/fastdata-ms03/`；源码、固定目录和收据可用于复核上述数字。

## FilmBench 独立文件加速（13:20 UTC 更新）

主任务 13:06 为 226/300，13:11 回读为 227/300，零终止错误，仍有 URLError 重试；不能再外推早期完成速率。为后段固定 Film 文件新增普通 CPU 下载批次，未中断主 GPU。

- 节点 `wLge4J`，1 区 4 vCPU / 16 GB RAM / 40 GB SSD，标价 0.40 元/小时；任务实际启动时间为 13:18:41.940281 UTC。
- `stage_filmbench_fast.py`：12 个文件线程，先写独立 SSD 临时目录，完整官方 SHA256 校验后复制到 NAS 独立临时文件并原子发布；初轮推迟原下载器已有 `.part` 的视频。与原任务共用冻结目录，未更换任何样本。
- 包 `fastfilm-20261209-01.zip` 为 60,922 B，SHA256 `4f07b98b63bd79d35a5d9d28aa54c1e1f55172440c2a42cc700529b27d4ab387`；内层 900 秒、外层 960 秒期限。
- 13:20:02 UTC 初次实际回执：6/100 已验证、0 错误，已验证视频及成功请求正文均为 100,210,058 B，任务经过 80.36 秒。此时任务仍在运行，未宣称 100 条完成或量化全部新增发布数。

### 同一节点的 Film 四 MiB 前缀探测

| 来源 | 实际结果 |
| --- | --- |
| HF 官方 | 12.125 秒，0 字节，URLError / Errno 99 Cannot assign requested address。 |
| HF-Mirror | 25.011 秒，收到 4,119,199 / 4,194,304 字节后超时；206 与完整 Content-Range 匹配，首字节约 6.938 秒，最终主机为 cas-bridge.xethub.hf.co。 |

两次短探测均未完整成功，因此依据主任务已证实镜像可用而继续镜像，并没有把超时探测标为成功。镜像解析入口仍可能跳转到海外 Xet/CDN；镜像域名可达不能证明实际文件全程在国内。

本地执行环境同一个文件前缀，两路各约 11.7 秒完整收到四 MiB，但这不是矩池云 GPU 的测量，不能拿来宣称服务器提速比例。Film 最终收据会分别记录网络下载与 NAS 发布耗时，以便区分瓶颈。

代码检查覆盖完整下载、续传、Range 不匹配拒绝、探测有界读取；独立审查通过。状态、测速在 `deployment_evidence/fastfilm-ms03/`；最终速度和完成情况待回读。原主任务的数据阶段期限为 13:29:57 UTC，如超时不能用不完整样本集代替正式 300 条。

另外，只读检查矩池云界面提供的官方 `matpool-machine-provider.zip` 后确认，该技能的 `matcli node exec` 仍通过 SSH 工作；没有确认到可以替代当前 SSH 的独立 HTTPS 命令执行通道。本轮未安装该 CLI、读取凭据或修改 VPN/代理。

## FilmBench 最终结果与尾部五条补齐（14:05 UTC 更新）

CPU 加速任务在 2026-12-09 13:33:41.971 UTC（上海时间 21:33:41.971）达到 900 秒期限，最终状态为 `partial`。它实际验证了 **95/100** 条，其中 **40 条新下载并原子发布，55 条复用了已有且校验通过的文件**。另有 3 条因原任务正在写入而延期，2 条发生 `TimeoutError`；不能把 95 条全部计作新增下载，也不能称为 100 条完成。

| 最终指标 | 实测值 |
| --- | ---: |
| 任务运行时长 | 900.030 秒 |
| 文件线程数 | 12 |
| 完整校验通过的视频 | 95/100 |
| 新下载并发布 / 已有文件复用 | 40 / 55 |
| 延期 / 超时 | 3 / 2 |
| 95 条已验证视频的总大小 | 1,507,737,091 B |
| 成功请求记录的网络正文 | 694,916,785 B |

上述成功网络正文不包含失败尝试已收到的部分字节，不能用作精确的总流量或计费流量。原始证据为 `deployment_evidence/fastfilm-ms03/receipt-final.json`，SHA256 `726cea19f1c2648ef49be6991cd2a4b18d3dd73326e94cc63f2997cc13742b52`；冻结目录 SHA256 为 `e2b1dd25e4e427cc57e0e70840db96ffdd0d9ee62fa7ec90dd541758459540af`。

### 网络阶段与 NAS 发布阶段

只对本次 40 条新下载成功的视频计算，收据中的时间中位数如下。这里的 NAS 发布阶段包含复制、校验和原子发布，并非磁盘裸读写测试。

| 阶段 | 样本数 | 时间中位数 |
| --- | ---: | ---: |
| 网络下载 `download_elapsed_s` | 40 | 107.222 秒 |
| NAS 发布 `publish_elapsed_s` | 40 | 0.987 秒 |
| 单文件下载及发布合计 `elapsed_s` | 40 | 107.930 秒 |

这批已成功文件的网络阶段耗时远高于 NAS 发布阶段，证据支持优先改进文件到达服务器的渠道。它不证明所有文件或所有时刻的 NAS 均无瓶颈；12 个线程的阶段时间互相重叠，不能将其总和作为任务墙钟时间，也不能据这些中位数推出一个统一带宽。

### 本地从官方固定来源取得余下五条

根据最终收据与同一冻结目录的差集，另在本地执行环境下载以下五条官方文件。五条均完成全文件 SHA256 校验，总计 **128,866,985 B**，并行批次实际耗时 **27.195 秒**。这是本地网络的测量，不能替代矩池云节点的速度测试。

| 固定 sample_id | 文件名 | 大小 / B | SHA256 |
| --- | --- | ---: | --- |
| `filmbench:2ac85b2cc0af2b33d57e` | `KlingV3_t2v-512.mp4` | 23,459,660 | `f127895685776f4e9fbe0f3f623e1e4e9ad89d669cae5f6dd7668cdff9e2dca7` |
| `filmbench:f8627c25d67893186f67` | `KlingV3_t2v-475.mp4` | 26,323,903 | `bb401d8d9e28269324984adaa579a6c09c620ddf5273ad244c7c954fe278cb07` |
| `filmbench:0327daf07e05d9d38066` | `Seedance2-0_t2v-482.mp4` | 15,552,740 | `94fa747cb800248ab5ae8a386f746b524253b175ff17e52129e6ca916b8b8d0e` |
| `filmbench:603adab02a44b31f13e4` | `KlingV3_t2v-219.mp4` | 23,746,550 | `318e28b9154787cc3f32447ea8fe63ae49f165bd8845e4eb0acdb23d9fad90f6` |
| `filmbench:0d8c9743d43de449d01f` | `KlingV3_t2v-362.mp4` | 39,784,132 | `d8e466c1de79580c7ecb1f5da146249fa6b73f3ab0dd39e49535ac07442d2a84` |

本地收据为项目相邻目录 `film-tail-local/local-download-receipt.json`，SHA256 `00d843c442b82715713cf91f82774cb96e893a276942c759a8f114d48101f604`。五条已经准备好用户授权的文件交付，但**截至本节时间尚未取得云端完整接收、SHA 校验和 NAS 发布成功的回执**；不能因此把云端数据量改写为 300/300。交付对象、临时签名及凭据不进入仓库。视频内容、样本 ID、标签和冻结目录均保持不变。

### 对本轮评测状态的影响

原 GPU 数据阶段在 13:29:59 UTC 以退出码 124 结束，新的 300 条/模型评测尚未产生预测。其后的 CPU 最终结果不会追溯改变这次失败状态。下一次冷恢复又在环境探针阶段遇到 Triton/setuptools/distutils 导入冲突；初步怀疑的 `pip` 导入顺序并非已证明的唯一根因，R3 移除该导入后仍在 torchvision 导入阶段复现；这一失败发生在模型前向和可选五条交付之前，不能视为模型准确率或 GPU 计算能力的问题。

R3 修补仅取消探针对 `pip` API 的直接导入，使用 `find_spec` 检查其存在，并保留 Torch、torchvision、CUDA 和 BF16 运算验证。启动器针对已确认失败的 R2 记录加独占锁，保留原项目备份后恢复新源码；未覆盖模型或旧评测结果。本地导入顺序回归测试和 shell 语法检查通过，**尚不是云端运行成功证据；本节截止时新 600 条基线仍为 0 条**。先前已经完成的 Defaker 小样本实验与本次扩大评测分别记录。

Hugging Face 的[当前官方环境变量文档](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)还明确：`HF_XET_NUM_CONCURRENT_RANGE_GETS` 在较新 hf_xet 中已由自适应并发替代，`HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY` 已过时，`HF_HUB_ENABLE_HF_TRANSFER` 已废弃。因此本报告不把这些旧变量作为通用提速建议；`HF_XET_HIGH_PERFORMANCE` 也仅影响实际调用 hf_xet 的下载路径，不影响这里的自定义 urllib 下载器。


## 14:19 UTC 恢复检查点

R3 失败记录表明 Torch 2.6.0+cu124 可导入，torchvision 触发同类 distutils 断言，尚未执行 GPU 检查。R4 保留真实 CUDA/BF16 验证，并仅对该 Python3.11 断言测试任务局部兼容环境；成功设置将传递给所有环境安装和推理子进程。平台正常暂停创建了临时快照，再按原环境恢复为 `w0GMk4`，价位仍为每小时1.35元；旧 `wnmgWA` 不再运行。R4 于14:17:42左右实际开始，14:19:42回执为 `running / film_tail_library`，持续120.10秒。尾部五视频云端交付尚未完成，不能将本地27.20秒说成端到端耗时；新增基线仍为0条。


## 14:26 UTC 已核验覆盖与观察中断

将固定目录与 Film CPU 的95个成功样本、尾部交付的4个成功样本按sample_id去重并核对size/SHA，得到FilmBench99/100。结合已完成的GenBuster100和ViF100，共299/300条有完整文件核验回执；最终300条统一清单尚未回读。最后缺回执的是KlingV3_t2v-362.mp4，39,784,132字节。尾部交付4条中，512/219为已有文件复用，475和Seedance482为中转新发布，分别9.245秒与17.251秒；不能称4条都是新传输。

最后一条还提交了网盘原生上传，未确认完成。随后浏览器读取先超时，正常刷新被浏览器URL安全策略明确拒绝（当前请求协议不允许）；已停止控制该受限页面，没有切换接口或网络绕过。云端任务没有收到停止命令，但14:19:42之后的实际状态无法确认。当前最后已知实例为w0GMk4，新600条基线仍没有已读取的结果；需要用户查看交接页面。证据：`deployment_evidence/browser-observation-block-20261209.json`、`deployment_evidence/resume-r4/combined-film-receipts.json`。
