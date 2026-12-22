# F3 R10 · Stage 6 真实试跑预登记

## 选择和预算

本轮沿用 R09 通过的功能范围，基于用户指定网关的模型标识选择 A `gpt-6.3-astra`、B `gpt-6.2-sol`，C `gpt-5.6-sol` 作为较早版本标签的对照。A、B 覆盖两条命名线，B、C 同为 sol。未独立核验后端权重、版本或强弱。三者各用一道与测试无关的加法函数题验证 Responses 接口和返回标识，不计入试跑。选择前未看测试数据。

本次列表还包括 `codex-auto-review`、`gpt-5.6-luna`、`gpt-5.6-terra`、`gpt-6-astra`、`gpt-6-luna`、`gpt-6-sol`、`gpt-6.1-sol`、`gpt-6.1-terra`、`gpt-6.2-astra`、`gpt-reserve`。列表未提供可验证单价，只报用量。

- 每格 5 个系统，ND01、ND09 各 5 个，H0、HP、HE 各 5 个，各结构配对呈现直接与主动证据。合计 25 个独立系统、40 份题面。ND22 在 H0 的原结构轨上单独计分，ND28 在六格最终轨计分。
- 每份题面每个模型两次独立作答，每次上下文隔离，按题轮换顺序，共 240 次。主动题先选一次刺激，收到读数后再选一次，均有效才提交代码。其余题直接提交代码。最多 420 次网关请求，最多 180 次模拟器测量。每次只发公开文件、统一说明和该轮已获读数。无实例编号、结构类别、评测代码、真值、私密配置、其他题历史或外部工具。
- 统一网关默认采样。选刺激、ND01、ND09、联合题的单次输出分别限 192、2048、3584、4096 tokens。合计输出上限 940800 tokens。并发至多 4，单次限 180 秒，不重试。鉴权、额度拒绝、返回模型标识不符或连续三次传输或限流错误后停止。失败保留在分母中并区分原因。中断恢复只复用同批收据，已发却无法确认的请求计失败。
- 只去除单层代码围栏，不修模型答案。真实代码只在 Stage 2 隔离容器中运行。两次重放须稳定且通过。联合题同时核对提交预测及其参数所代表的功能。原结构轨由统一起始模型使用提交参数。阻断测量仅作诊断。主指标为每格两次独立作答都通过的系统数，列双侧精确 95% 区间。单次结果、耗时、选择、同系统两种证据之差仅作描述。不给模型能力排名，不由选择频数推断适应性，也不以功能通过证明唯一机制。

## 运行

在具备 R09 私有历史、原镜像、uv 锁定环境和单线程 BLAS 的隔离主机使用干净的冻结提交。B 位于仓库外 `$F3ROOT/evidence/stage6/<新批次>`。先执行隔离验收和抽题。每次全新试跑都需要单独授权 API 成本。

```sh
umask 077
mkdir -p "$F3ROOT/evidence/stage6"
mkdir "$B"
uv run --frozen python scripts/check_stage2.py --output "$B/preflight.json"
uv run --frozen python scripts/run_stage6.py draw "$B"
```

本地在同一提交运行下列入口。仅在隐藏提示中输入密钥，保留私有缓存用于防止重复计费。主机密钥必须已验证。不要共享缓存和原始试卷。

```sh
.venv/bin/python -B scripts/run_stage6_api.py --host "$HOST" --port "$PORT" --project "$F3ROOT" --batch "${B##*/}" --out "$PRIVATE_CACHE"
```

服务器封存全部回答后执行。已有报告只执行最后一行，核对题面、调用、选刺激账本、隔离重放记录及汇总，不重新收费。

```sh
uv run --frozen python scripts/run_stage6.py evaluate "$B" --workers 5
uv run --frozen python scripts/run_stage6.py report "$B"
uv run --frozen python scripts/run_stage6.py verify "$B"
```
