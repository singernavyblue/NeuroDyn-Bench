<img src="assets/icon.svg" width="64" height="64" alt="">

# NeuroDyn-Bench

当前只开发 F3 三群体微环路。参见 [v2.2 目标](north_star.md)、[试点顺序](docs/task_outline.md)、[认证规则](docs/task_authoring_guide.md) 和 [题卡模板](docs/task_card_template.md)。

## F3 试点

Stage 0、1 已完成。[Gate 0 开发复核](docs/reports/f3_gate0.md)通过，尚未进行评测隔离或独立认证。[预注册方案](docs/f3_gate0.md)包含方程、抽样域、文献锚点和退回条件。

- [ND01](docs/task_cards/ND01.md) 实现三群体动力学
- [ND09](docs/task_cards/ND09.md) 定位四类动力学区域
- [ND22](docs/task_cards/ND22.md) 检验首轮反馈是否改善实验选择
- [ND28](docs/task_cards/ND28.md) 诊断和修复竞争反馈通路

## 本地开发

使用 Python 3.11 或更高版本。项目仅依赖 NumPy 和 SciPy，测试使用 pytest。

```sh
uv sync --frozen --python 3.12
uv run --frozen pytest -q
uv run --frozen python scripts/run_gate0.py --output /tmp/f3_gate0.json
uv run --frozen python scripts/check_f3_baseline.py
```

前一个脚本执行登记的检查，后一个脚本单独复算零查询对照。后者不参与放行。

## 工程边界

从[上游工程](https://github.com/wsuli615/NeuroDyn-Bench/tree/954896f13441744c83c71d3f1e05944d4097e488)仅借鉴 SimulatorGateway、BudgetLedger 及隔离执行协议。F3 不编译 F1/F2、不导入上游模拟器或特权求解器。后续私有探针按次收费，本地计算单独限制 CPU 与墙钟。

开发调整只在 `tasks/dev/` 进行。冻结后才生成独立的 `tasks/cert/`，最终评测用 `tasks/test/`。所有任务的 `private/` 由 Git 排除。此规则只避免误提交。运行时隔离和计费仍须在 Stage 2 通过 Gate E 验证。当前仅运行本项目的受信参考实现。
