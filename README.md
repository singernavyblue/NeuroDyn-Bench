<img src="assets/icon.svg" width="64" height="64" alt="">

# NeuroDyn-Bench

当前只开发 F3 三群体微环路。参见 [v2.2 目标](north_star.md)、[试点顺序](docs/task_outline.md)、[认证规则](docs/task_authoring_guide.md) 和 [题卡模板](docs/task_card_template.md)。

## 本地开发

使用 Python 3.11 或更高版本。项目仅依赖 NumPy 和 SciPy，测试使用 pytest。

```sh
uv sync --frozen --python 3.12
uv run --frozen pytest -q
```

## 工程边界

从[上游工程](https://github.com/wsuli615/NeuroDyn-Bench/tree/954896f13441744c83c71d3f1e05944d4097e488)仅借鉴 SimulatorGateway、BudgetLedger 及隔离执行协议。F3 不编译 F1/F2、不导入上游模拟器或特权求解器。后续私有探针按次收费，本地计算单独限制 CPU 与墙钟。

开发调整只在 `tasks/dev/` 进行。冻结后才生成独立的 `tasks/cert/`，最终评测用 `tasks/test/`。所有任务的 `private/` 由 Git 排除。此规则只避免误提交。运行时隔离和计费仍须在 Stage 2 通过 Gate E 验证。当前仅运行本项目的受信参考实现。
