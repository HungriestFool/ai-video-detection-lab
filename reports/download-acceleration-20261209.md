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
