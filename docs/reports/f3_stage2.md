# F3 Stage 2｜示例题评测环境复核

**2026-12-22，开发检查通过，可进入 Stage 3。** 测试范围为运行环境和接口。四道科学题的正式评分、独立认证及真实大模型实验均未进行。

基线 `7bb21a9`，实现 `a06f98e`。Linux x86_64，宿主 Python 3.12.13，容器 Python 3.12.14，NumPy 2.5.5、SciPy 1.18.1、Docker 28.1.1。服务器原有测试 33/33，Gate 0 保留 32/32，零查询对照与仓库归档一致。新增 8 项测试后，服务器与本地分别通过 41/41。容器专项运行 28.162 秒，通过 11/11 组，其中第一组复用上述 8 项，计数有重叠。见[机器记录](f3_stage2.json)。

## 哪些限制实际生效

| 测试 | 实测结果 |
| --- | --- |
| 去观测与交换 | 三种结构 × 两种证据版本。相同版本去掉读数后公开文件相同，交换成对读数后视图对换。示例只验证框架，真实题须重做 Gate A |
| 预算与并发 | 同一实例 24 个并发请求仅 2 条扣费，另 22 条拒绝。非法请求另测 4 条。重开账本保留记录，重复、超额及冻结后请求均被拒 |
| 容器内连续超额 | 真实工作进程请求三次，第三次拒绝，累计扣费 2，无有效提交 |
| 文件与网络隔离 | 尝试读取实际存在的宿主私有文件失败，宿主环境哨兵和 Docker 套接字不可见。仅有回环网卡，外联返回 ENETUNREACH |
| 资源与故障 | 进程 UID 65534，根目录只读，无有效特权，cgroup 配额 1 vCPU。15 秒休眠任务在 2 秒测试上限触发终止。异常退出、NaN、输出超限全部被拒。测试后未残留此次检查容器 |
| 冻结复算 | 仿真、区域分析、直接观测双轨、主动查询双轨共四个示例，各自同一冻结提交复算两次，4/4 一致。再次提交被拒 |
| 独立命令行 | 生成后校验 9 个公开文件，通过两个不同协议获取观测。执行和复算的冻结摘要一致，分别保留原模型与最终模型结果 |

## 接口与运行边界

- 可信出题端调用 `stage2.bundle.pack` 写入随机编号的 `public/` 和 `private/`，用清单验证内容。开发示例只能写入 dev。正式认证集和测试集尚未抽样。
- `simulate(circuit, protocol, dt_ms)` 和 `analyze(scan)` 返回数字数组或区间字典。双轨入口 `solve(public, purchases)` 获取公开文件文本和本轮已购买读数，返回 `{"query": "E+"}`，或同时返回 `original`、`action`、`final`。动作限定为 `keep_original` 或 `extend_model`。最终源文件还需提供 `predict(params, protocol)`。提交前各轮进程独立，只保留公开证据和已购读数。
- 网关按协议编号从受信端预生成读数中返回一次观测。SQLite 事务串行扣费，主动版至多 2 项，直接版 0 项。冻结源码、参数、动作、镜像标识和查询历史后，原参数用固定起始源码重放，最终参数用提交源码重放。按公开、已购、隐藏分组，无正确答案随调用输入传入。复算输出仅供评测方读取。
- 每次启动新的无网络容器，不挂载宿主目录。上限 1 vCPU、512 MiB 内存、48 个进程，求解共 600 秒。独立复算计时，仿真 30 秒，其他接口 60 秒。提交使用单个 Python 源文件，允许标准库和镜像中的数值库。私有日志与 SQLite 库不外发。
- 本次使用常值轨迹、简单区间和线性响应示例，按精确值比对。Stage 3、4 需接入真实实例及独立科学判分器，冻结后按题卡重测。未证明真实题无捷径，也未做全面安全审计。

## Linux 复跑

在独立工作目录使用可信的本地 `python:3.12.14-slim` 镜像和 Docker。普通 pytest 不启动容器。镜像构建只复制锁定环境中的 NumPy、SciPy 及其运行库。首次实测发现宿主严格权限导致非管理员进程无法读库，已修正镜像构建副本的权限，保留宿主目录限制。

```sh
set -eu
uv sync --frozen --python 3.12
uv run --frozen pytest -q
uv run --frozen python scripts/stage2_image.py
out=$(mktemp -d)
echo "$out"
uv run --frozen python scripts/check_stage2.py --output "$out/stage2.json"
case_dir=$(uv run --frozen python scripts/stage2.py generate --root "$out/tasks" --entry predict --active)
uv run --frozen python scripts/stage2.py validate "$case_dir"
uv run --frozen python scripts/stage2.py execute "$case_dir" --demo
uv run --frozen python scripts/stage2.py replay "$case_dir"
uv run --frozen python scripts/stage2.py audit "$case_dir"
```

可改用 `--entry simulate`、`--entry analyze` 或 `--entry predict` 测试不购买观测的路径。每次执行用新实例。对外仅交接代码、汇总和脱敏结果，避免发送整个运行目录。
