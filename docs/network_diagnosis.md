# 独立下载网络诊断

这个脚本只诊断网络，不启动训练或推理，不需要 GPU、pip、venv 或完整项目，也不读取 cloud_job 的任务锁。它不修改代理、DNS、路由、证书或系统配置。

## 最小运行命令

把单个脚本放到正常的实例入口能够读取的位置，使用镜像已有 Python 3.8+：

```bash
python3 /mnt/AI_Video_Lab_20261209/diagnose_download_network.py \
  --output /mnt/AI_Video_Lab_20261209/network-diagnosis.json
```

每次使用新输出文件名。默认最多并发 4 项；DNS 各自限时 4 秒，HTTPS 各自限时 12 秒，总预算 90 秒。每个 HTTPS 请求只读取最多 65,536 字节；参数硬上限为 262,144 字节。重定向响应体不整体读取，最多跟随五次、只允许经过已审核的公开 HTTPS 服务域。

固定目标包括 PyPI 元数据、官方 wheel 存储、TUNA、USTC、Hugging Face 模型文件、HF-Mirror 同一公开文件、矩池云官方 GitHub 仓库页面和作者公开的 Google Drive 模型页面。请求是无凭据的直接 HTTPS，不使用环境中的认证代理，不自动登录，不创建转发通道。系统代理的原始值不会发送给这些目标。

这是连通性诊断，不是吞吐排名或完整性校验。它接受并记录 HTTP 200；如果 Range 被忽略，会注明 `range_request_honored=false`，不会把它说成完全不能下载。HTTP 206、403、429 等保留实际状态码。所有响应，包括错误页，都受相同读取上限约束。

## 如何看 JSON

| 字段／现象 | 可支持的解释 | 不能直接推断 |
| --- | --- | --- |
| `dns[].success=false, category=dns` | 当次域名解析报错 | 整台机器永远不能出网 |
| DNS 成功，HTTPS `category=timeout` | 连接、TLS 或读取阶段在预算内未完成；结合是否已有 headers 定位 | 必然需要 VPN |
| `category=tls` | TLS 或证书验证问题；查看 verify_code、系统时间、CA 信息 | 应关闭证书验证 |
| `http_status=403/429` | 已收到 HTTP 响应，可能是访问策略、限制或反自动化 | DNS 不通或完全没有外网 |
| `http_status=200` | 已收到页面或普通文件响应；Range 可能未被采用 | 大模型一定可完整高速下载 |
| `http_status=206` | 收到了部分内容响应，保存 Content-Range 供核对 | 全文件 SHA256 已经通过 |
| TUNA/USTC 可响应，其他目标失败 | 当前机器到不同服务的路径表现不同 | 所有境外服务都被同一种原因阻断 |

HTTPS 会重新进行系统解析，因此独立 DNS 探针与 HTTPS 偶尔可能因瞬时变化得到不同结果。`http_response_received=true` 应保留为事实，即使后续读取超时。

报告只保存代理变量是否存在、解析出的主机和端口、是否包含认证字段，不保存用户名、密码、URL query 或 NO_PROXY 的内部域名列表。`/etc/resolv.conf` 只提取 nameserver 地址，不读取 search 域。系统信息仅包含时间、Python/OpenSSL 版本、CA 存储统计及证书环境变量是否存在。它们只写入本地 JSON，没有上传给探测站点。

URL 查询参数统一脱敏。日志不保存响应正文、cookie、完整环境或私有凭据。`request_mode=direct_https_no_credentials` 表明这些是直接连接结果，不能声称已经测试了环境代理的可用性。代理地址若是 `127.0.0.1`，指的是远程实例自身，不会自动指向用户电脑上的 VPN。

退出码 0 表示诊断报告完成，不代表所有网络目标成功；1 表示触及总预算且有项目未完成；2 是参数或启动错误。网络失败本身会写入报告，避免把有效的失败证据丢掉。

## 官方资料说明了什么

2026-12-09 已按中文网页偏好完成常规检索和 DeepSeek 补充检索，并交叉核对原始来源。

- [矩池云官方 FAQ](https://matpool.com/supports/reference/faqs) 提供 pip 外部安装、国内源切换和 GitHub 下载的说明。查阅这些页面，没有找到“普通实例全面禁止访问外网”的声明。因此，不能仅凭某次下载失败认定平台只能访问内网；具体实例和具体域名仍需实测。
- [矩池云网络集群说明](https://matpool.com/network-cluster) 的集群内网 IP 指同一区域节点之间的通信网络。这种内网组网描述，不等同于宣布实例无法访问外部下载服务。
- [矩池云入门教程](https://matpool.com/supports/doc-quick-start) 区分区域网盘、挂载与上传线路。[客户端说明](https://matpool.com/supports/use-matpool-desktop) 描述外部 HTTP 数据导入网盘。用户电脑到网盘的线路和 GPU 实例到 PyPI/HF 的线路应分别诊断。

本地电脑开着 VPN，并不能据此认定远程 GPU 实例也走同一网络。当前先保存直接连接的证据，再判断是换用已经核验的国内镜像、修复实例自身的 DNS/证书配置，还是请平台核实区域出口；本脚本不搭建代理或 VPN 转发。

缺少 pip、任务锁残留、入口命令提前退出都是部署流程问题，本身不是“外网不通”的测试证据。该独立脚本绕开部署流程依赖，但不绕过网络访问控制，也不涉及 Jupyter 访问。

## 本地验证边界

```bash
python3 diagnose_download_network.py --self-test
```

自检只验证脱敏和错误分类，不发网络请求。交付时未在目标矩池云实例实测；真实 DNS/HTTPS 状态必须以实例运行后生成的 JSON 为准。
