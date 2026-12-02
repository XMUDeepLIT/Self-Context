# 执行环境

[English](../execution-environments.md) | **简体中文**

Self-Context 负责管理面向模型的关键历史（$F_t$）与可编辑工作图（$G_t$），而原生运行框架（harness）则在独立的沙箱执行环境中运行任务工具。切换底层沙箱执行后端不会改变**历史管理**（$\mathcal{T}$）或**图管理**（$\mathcal{G}$）的算法语义：整轮可逆折叠（`fold`）在 $F_t$ 中将选定交互轮次 $(h_i, a_i, o_i)$ 替换为简短摘要说明，而按需无损展开（`unfold`）直接从原生历史 $H_t$ 恢复原始轮次，无需重新执行任何外部工具。

## AgentENV

Terminal-Bench 2.1 与 QwenClawBench v1.1 默认通过 E2B SDK 使用 AgentENV 沙箱。

客户端需要可连通的 API 与沙箱端点、有效凭据、显式的归属标识（`owner`）以及预构建的任务模板。在本地部署 AgentENV 0.2.4 服务端还额外要求 Linux 6.8+ 内核并支持 KVM/ublk（较低内核版本的宿主机仍可作为客户端连接远端 AgentENV 服务）。

推荐按以下顺序完成就绪核验：

1. 验证客户端与服务端版本兼容性及 API 鉴权连通性。
2. 确认所有待测任务 ID 均已映射到就绪的预构建模板。
3. 启动最小测试沙箱，执行测试命令并验证文件上传与下载完整性。
4. 核验任务运行时依赖、验证器脚本及并发沙箱配额。

配置档案格式、SHA-256 资产清单及 E2B 环境变量说明详见 [AgentENV 配置](agentenv.md)。

## Docker-in-Docker（DinD）

DinD 在外层容器内部运行独立的 Docker 守护进程，拥有隔离的镜像存储、容器与网络命名空间。请将运行框架显式连接到内层守护进程套接字（若直接从宿主机挂载 `/var/run/docker.sock`，实际访问的是宿主机守护进程而非 DinD）。正式运行任务前请逐项验证内层守护进程启动、资源配额、进程退出码、文件往返传输、容器网络与镜像加载。

## 宿主机直连 Docker（Direct Host Docker）

直连 Docker 直接访问宿主机已有的 Docker 守护进程，无需嵌套虚拟化。请仅向受信控制器开放守护进程套接字，为容器分配唯一的运行专属名称与资源限额（CPU、内存、PID 上限），并确保清理阶段仅删除本次运行自己创建的容器。

BrowseComp-Plus CLM 原生支持宿主机 Docker 及可选的 AgentENV 后端。对于 Terminal-Bench 2.1 或 QwenClawBench v1.1 上的 Self-Context，保持 AgentENV 为默认后端的同时，可通过显式设置 `NATIVE_BACKEND=docker` 切换至本地宿主机 Docker 后端。详细配置与单任务冒烟命令请参阅[原生 Docker 后端说明](../../benchmarks/configs/provenance/native-docker-backend.md)，Terminal-Bench 行动体固件核验请参阅[行动体输入固件说明](../../benchmarks/configs/provenance/tb-actor-fixtures.md)。

离线导入 Terminal-Bench 容器镜像归档时，请在加载前严格校验归档字节数、SHA-256 摘要以及 OCI 清单与配置标识，并将站点私有镜像归档与凭据保存在代码仓库外部。
