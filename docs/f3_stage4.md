# F3 Stage 4 开发方案 v1

仅使用 dev。以 [ND22](task_cards/ND22.md) 与 [ND28](task_cards/ND28.md) 为准。沿用 Gate 0 的工作点和权重分布，三层各独立生成 50 个新系统，每系统直接、主动两个版本各独立跑两次。直接版含 E+、PV+，主动版每次付 1，限 2 次，菜单三通道各 ±0.12。两版另有免费 E +0.04，给定精确静息，稳态与 10 ms 四舍五入至 0.01 Hz。不同视图分别装包、计费、封存、复算。唯一分母是每层 50 个系统。解算、数值异常中止并记录，禁止补抽替代。

- 统一参考程序从公开读数选择相容结构，优先原结构，再单路，再双路。主动版按候选读数加权离散度选择两次。只传公开文件和已购买的读数。提交冻结后才在独立容器中分别复算原模型和最终模型，每条轨道将公开、购得和隐藏输入批量重放。两次独立运行的查询、提交和两条轨道数值须相同。
- 隐藏验证用 PV、SOM 各 ±0.12 的四种组合，每个组合评估三个率、共同增益及弛豫时间。使用题卡的容差和最大归一化误差。功能通过要求同时满足可见数据与上述 20 个目标。特异性另要求保持 E +0.04 的外驱，分别关闭 PV→SOM 与 E→SOM，两个 SOM 稳态变化的误差均不超过 0.05 Hz，非零效应方向正确。结构、功能、特异性分报。零查询组只用免费读数，对照使用相同的拟合算法。按题卡报告各层功能通过的单侧 Clopper–Pearson 95% 下限。45/50 仅为开发参照。
- ND22 的 15 个组合在另抽的 24 个 H0 开发系统上按平均误差选优。七组策略在同一批 H0 上用相同拟合器，两个核心策略共享首测并各花 2 单位。主对比为一次选择误差减反馈误差，按独立系统配对重采 10,000 次，单侧 95% 下限须大于 0.1。固定首测消融另报。代理风险和信息分叉不能替代实际效果。
- Gate D 在每份实际证据上重拟合原结构、两种单路和双路模型，均从八个起点搜索。封存提交后才用生成参数补充审计见证。对同一证据的不同相容模型核对每个目标的接受区间交集、跨目标共同模型及两项阻断效应，保留参数和独立复核记录。搜索不到不等于证明。出现冲突即暂停相关评分，修题另立版本、另采开发样本。不据此启动独立认证或测试。

## 补充开发审计

在本地开发检查中观察到同一读数对应不相容的联合干预预测。主实验方案与提交不变，另取互不重叠的 24 个新系统/结构，独立试验提高读数精度的修题方案。每系统使用 E+、PV+ 或 E+、SOM+ 两种固定组合和免费读数，同一组精确输出各自量化为 0.01、0.001 Hz。对各精度独立重拟合四种假设。精细版在相同多起点算法后增做至多 16 轮收紧，并按 ±0.0005 Hz 核对，记录搜索范围、冲突、共同模型、未使用真值的拟合可行性。两版隐藏容差相同。只作 20 项联合预测的敏感性检查，不作为精度因果效应、特异性认证或统一求解器成绩。阻断项与机理仍需独立验证。

## 精度修订候选版

补充审计采用两种固定组合，在 0.001 Hz 下各 72 个系统未找出联合预测冲突。该结果只适用于当次有限搜索。为检查能否真正完成作答，用另 8 个新系统/结构，各独立进行一次直接版和一次主动版容器求解与双轨复算。使用更精细的测量与公开求解器，公开接受阈值为 0.00051 Hz。隐藏目标、刺激与预算不变。固定拟合后对本次实际选择的读数重复联合预测审计。该候选版只考查功能预测可行性，不更改原开发结果，不评价自适应设计、唯一机理或参数恢复，不据此放行。

## 复现方法

在 Stage 2 的 Linux 环境，使用同一隔离镜像。运行时限制 BLAS 为单线程，使用仓库虚拟环境和全新输出目录。新运行将用独立抽样流，重复统计方法，不能期望恰好得到相同计数。

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077
D=$(mktemp -d ../stage4-dev.XXXXXXXX)
uv run --frozen pytest -q
uv run --frozen python scripts/check_stage2.py --output "$D/preflight.json"
uv run --frozen python scripts/run_stage4.py "$D/run" --workers 6
uv run --frozen python scripts/audit_stage4.py "$D/run" "$D/precision" --precision
uv run --frozen python scripts/audit_stage4.py "$D/run" "$D/analysis"
uv run --frozen python scripts/verify_stage4.py "$D/run" "$D/analysis" "$D/precision"
uv run --frozen python scripts/check_stage4_candidate.py "$D/run" "$D/precision" "$D/candidate"
uv run --frozen python scripts/verify_stage4_candidate.py "$D/run" "$D/precision" "$D/candidate"
```

仅复核 R06 原批次时，在服务器的项目仓库执行以下命令。两个命令以只读方式打开账本，不重新发放查询。主审计复核另做事后理想选择对照，不能作为公开求解器的成绩。

```sh
D=../evidence/stage4
uv run --frozen python scripts/verify_stage4.py "$D/6fbdfeb" "$D/7eebef0" "$D/precision-ef6a4a3"
uv run --frozen python scripts/verify_stage4_candidate.py "$D/6fbdfeb" "$D/precision-ef6a4a3" "$D/candidate-05afde7"
```

原始抽样流、每次提交、查询账本、干预结果与反例参数留在服务器的受限目录。主审计的三位序号文件按证据组合存放 fits、witnesses、prediction.targets 和 recheck。目标的 left_id 与 right_id 索引使下界最大、上界最小的相容模型。精度候选同样保留审计及独立验证数据。只有 release 汇总、测试结果和隔离检查摘要进入交接。
