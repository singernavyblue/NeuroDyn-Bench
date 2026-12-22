<img src="assets/icon.svg" width="64" height="64" alt="">

# NeuroDyn-Bench

当前只开发 F3 三群体微环路。参见 [v2.2 目标](north_star.md)、[试点顺序](docs/task_outline.md)、[认证规则](docs/task_authoring_guide.md) 和 [题卡模板](docs/task_card_template.md)。

## F3 试点

Stage 0、1 已完成。[Gate 0 开发复核](docs/reports/f3_gate0.md)通过。[Stage 2 示例题复核](docs/reports/f3_stage2.md)覆盖计费、容器隔离和冻结复算。[Stage 3 首轮认证](docs/reports/f3_stage3.md)已完成，ND01、ND09 的公开参考程序各通过 50/50。ND09 有一个系统未进入评分。[Stage 4 开发对照](docs/reports/f3_stage4.md)已完成，ND22 的反馈收益未达标，ND28 的免费规则能判断生成标签。[P07 修题](docs/reports/f3_p07.md)后，包含 PV 的跨群体版本在开发集通过预测相容性复核，特定机理与参数唯一性仍冻结。进度与待办见[进度记录](docs/reports/f3_pilot_status.md)。[预注册方案](docs/f3_gate0.md)包含方程、抽样域、文献锚点和退回条件。

**[Stage 5 新一轮独立认证](docs/reports/f3_certification_r09.md)四题通过。** P08 修复后 ND22 的原结构检查达到 400/400。ND09 在保留系统上达到 49/50。结论限于所测合成任务，详见[验收预案](docs/f3_stage5.md)和[旧版暂缓记录](docs/reports/f3_certification.md)。运行 `uv run --frozen python scripts/check_stage5_public.py --root docs/reports/stage5-r09` 可核对本轮统计。

**[Stage 6 三模型试跑](docs/reports/f3_smoke_eval.md)已完成。** 25 个独立系统、40 份题面、240 次作答。ND01 存在容器计时差异，见[试点结论](docs/reports/f3_pilot_final.md)和[运行方案](docs/f3_stage6.md)。在仓库根目录运行 `uv run --frozen python scripts/check_stage6_public.py` 可核对汇总，无需模型 API。

- [ND01](docs/task_cards/ND01.md) 实现三群体动力学
- [ND09](docs/task_cards/ND09.md) 定位四类动力学区域
- [ND22](docs/task_cards/ND22.md) 检验原结构在补测后的功能预测
- [ND28](docs/task_cards/ND28.md) 检验跨结构的联合干预预测

## 本地开发

使用 Python 3.11 或更高版本。项目仅依赖 NumPy 和 SciPy，测试使用 pytest。

```sh
uv sync --frozen --python 3.12
uv run --frozen pytest -q
uv run --frozen python scripts/run_gate0.py --output /tmp/f3_gate0.json
uv run --frozen python scripts/check_f3_baseline.py
```

前一个脚本执行登记的检查，后一个脚本单独复算零查询对照。后者不参与放行。

## Stage 2 检查

普通 pytest 不启动 Docker。Linux 下用 Python 3.12 同步锁定环境，确认本机已有可信的 `python:3.12.14-slim` 镜像，再从仓库根目录运行以下两条命令。第二条命令使用全新临时目录，缺少容器运行环境时会失败。

```sh
uv run --frozen python scripts/stage2_image.py
uv run --frozen python scripts/check_stage2.py --output "$(mktemp -d)/stage2.json"
```

## 工程边界

从[上游工程](https://github.com/wsuli615/NeuroDyn-Bench/tree/954896f13441744c83c71d3f1e05944d4097e488)仅借鉴 SimulatorGateway、BudgetLedger 及隔离执行协议。F3 不编译 F1/F2、不导入上游模拟器或特权求解器。后续私有探针按次收费，本地计算单独限制 CPU 与墙钟。

开发调整只在 `tasks/dev/` 进行。冻结后才生成独立的 `tasks/cert/`，最终评测用 `tasks/test/`。所有任务的 `private/` 由 Git 排除。此规则只避免误提交。运行时使用无宿主机目录挂载的断网容器。Stage 2 仅用开发示例测试工程流程。每个正式题型仍需在冻结配置下复核 Gate E。
