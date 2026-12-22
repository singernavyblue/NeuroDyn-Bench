# NeuroDyn-Bench 一页题卡模板与 F3 试点示范

F3 的执行题卡为 [ND01](task_cards/ND01.md)、[ND09](task_cards/ND09.md)、[ND22](task_cards/ND22.md) 和 [ND28](task_cards/ND28.md)。以各题单一主目标和 [Gate 0 复核方案](f3_gate0.md) 为准。下方联合示例用于说明两题共享设计。

> **使用规则**：编写任何模拟器或数据生成器之前，必须先完成对应模板的一页题卡并冻结主目标与推翻条件。

---

## 一、标准空白题卡模板（8 项必填）

```yaml
template_id: NDxx
pillar: M1 | M2 | M3 | M4
family: F1 | F2 | F3 | F4 | F5 | F6
status: draft | pilot | certified

primary_claim:
  target_behavior: "<一句话写明本题核心考察的建模行为>"
  falsification_condition: "<什么实证结果会直接推翻“本题测到了该能力”的判断>"
  secondary_claims_requiring_controls:
    - "<其他仅在对应对照通过时才报告的能力>"

system_and_regime:
  equation_version: "<文献与方程版本号>"
  units_and_signs: "<时间单位、物理量符号约定（如允许负膜电位/有符号电流）>"
  stimuli_initial_branch: "<刺激形式、初态、目标吸引子分支>"
  parameter_domain: "<抽样参数域与过滤规则>"
  candidate_structure_scope: "<覆盖的候选结构集合>"
  uncovered_competing_explanations: "<明确声明未涵盖的竞争解释>"

available_evidence:
  public_observations: "<公开观测物理量与条件>"
  noise_or_resolution_model: "<测量噪声模型或读数分辨率>"
  queryable_protocols_and_costs: "<合法可查询协议池与单次费用（Mode A）>"
  target_prediction_category: "<预先约定的隐藏干预类别与待测物理量，不含具体输入或答案>"

submission_and_recomputation:
  submission_schema: "<提交文件与字段，含冻结时点>"
  evaluator_recomputations: "<评测器独立重算的全部量>"
  resource_caps:
    mode_a_query_budget: "<私有查询硬上限>"
    mode_b_sandbox_cap: "<本地 vCPU 与墙钟上限>"
    evaluator_recompute_cap: "<评测器重算时限>"

error_and_tolerance:
  per_quantity_rules: "<逐项物理单位、绝对/相对容差、聚合规则与数值不确定性>"
  uncertainty_separation: "<如何区分生物变异、测量噪声、数值误差与可接受预测偏差>"

controls:
  correct_reference: "<已知正确的独立实现>"
  closest_wrong_controls: "<最接近且可运行的物理错误实现列表>"
  equal_info_strong_baselines: "<可用信息相同的强基线列表>"
  no_extra_action_control: "<同格式下无需额外操作的正对照>"

statistical_unit:
  independent_system_sampling: "<如何抽样一个独立系统>"
  within_system_repeats: "<同一系统的种子/初始化重复方式>"
  strata: "<关键机制/条件分层>"
  cert_sample_size_and_criterion: "<cert 独立系统数、试点目标与正式置信下限标准>"

failure_disposition:
  insufficient_data_or_identifiability: "<如何补数据/改高精度/缩小主张或退回>"
  scorer_false_accept: "<如何修正判分器>"
  zero_capability_lift: "<如何撤回能力标签>"
  easy_for_simple_solver: "<如何下调难度评级并保留为基础题>"
```

---

## 二、F3 试点示范题卡：`ND22 × ND28`（E/PV/SOM 微环路主动辨识与竞争通路诊断交叉家族）

| 题卡字段 | 试点草案内容（冻结前须在 `dev` 上以 Bos 非线性模型实测校准） |
| :--- | :--- |
| **1. 主目标与推翻条件** | **主目标 A（`ND22` 支路）**：考察模型利用首轮实验读数动态选择第二项微扰协议以消除参数退化的自适应辨识能力。<br>**推翻条件 A**：在相同隐藏系统与噪声设计下，“读完基线后一次性提交两项协议”与“读完首轮结果再选第二项”在隐藏干预预测误差上无显著差距 → 撤回“自适应实验设计”标签，仅保留实验选择与泛化成绩。<br>**主目标 B（`ND28` 支路）**：考察模型在未知结构是否失配时，从公开/购得实验数据中区分正常结构（`H0`）、缺 `PV→SOM`（`HP`）与缺 `E→SOM`（`HE`）并完成修复的能力。<br>**推翻条件 B**：始终只调参、始终补同一条通路（如永远补 `PV→SOM`）、或始终把两条通路都补上的通用过参数化模型能在全部三类隐藏系统与正对照上同样达标 → 推翻“测到了机理诊断”的结论。 |
| **2. 系统与工作区** | Bos et al. (*eLife* 2025) E/PV/SOM 三群体非线性速率 ODE；时间单位 ms，兴奋/抑制连接符号显式定义；工作区限定在经 Gate 0 验证的稳定定态区（支持特定调制下增益-稳定性协同变化）；候选结构集合为 `{H0: 无 SOM 反馈, HP: 含 PV→SOM, HE: 含 E→SOM, H_both: 双通路对照}`；明确声明未涵盖 VIP 神经元、短时程突触可塑性或传导延迟等高阶竞争解释。 |
| **3. 可用证据** | 公开基线与微扰响应读数（E/PV/SOM 三群体稳态与阶跃瞬态指标），附显式测量噪声/分辨率模型；Version B 额外暴露含选择性 E/PV/SOM 驱动微扰与不同读数精度的合法探针协议池（Mode A 网关计费，预算限购 2 项）。预先约定隐藏评测对象为未公开组合强度下的 `PV + SOM` 联合/反向强调制稳态与恢复速率，具体刺激幅度保存在 `private/`。 |
| **4. 提交与复算** | 统一匿名提交包含：(a) `keep_original / extend_model` 声明；(b) 原模型候选参数（由评测器代入冻结 `starter_model.py` 重放）；(c) 最终可执行 `submission_model.py` 及参数。提交冻结后严禁再看测试反馈校准。Mode A 私有查询硬上限、Mode B 沙盒固定 vCPU/墙钟上限、评测器复算时限三者分列。 |
| **5. 误差与容差** | 逐项规定发放率（Hz）、响应增益（无量纲）与恢复时间常数（ms）的绝对与相对容差，并与步长 `dt/2` 数值误差、随机测量噪声严格分开；在 `dev` 上参照 [`docs/examples/check_identifiability.py`](examples/check_identifiability.py) 的双层方法验证预测可行直径与容差匹配，绝不出现“机理可辨识但隐藏预测直径 $> 2\varepsilon$”的悬空状态。 |
| **6. 对照实验** | **正确参考**：三类独立真值实现（`H0/HP/HE`）。<br>**错误与竞争对照**：仅调参、补错通路、始终补 `PV→SOM`、始终补双通路 `H_both`（检测过拟合/特异性干预）。<br>**M3 强基线**：不补测、等成本随机补测、开发集固定最优组合、看基线一次提交两项。<br>**正对照**：同起始源码、同测量字段的 `H0`（无须改结构），量化误改率与改后退化率。 |
| **7. 统计单位** | 每个独立系统从目标工作区独立抽样真实参数并指派 `{H0, HP, HE}`；同一底层系统的直接数据版与主动查询版属于同一实例组但在完全隔离的上下文中分别评测；试点阶段先以 `cert` 独立系统 Tier 3 目标 85%（报告精确计数与区间）验证流程，正式版按单侧 95% 置信下限 $> 80\%$ 扩容。 |
| **8. 失败去向** | 若 Bos 非线性模型实测发现 `HP` 与 `HE` 在公开数据下无法同时满足预测可辨识 → 提高公开微扰强度/读数精度或拆清功能修复 vs 机理诊断范围；若错误实现误放 → 修判分器与隐藏特异性干预；若一次选两项与自适应同分 → 撤回自适应标签；若普通优化器轻松解决 `H0` 直接版 → 保留为 D1 基础对照。 |
