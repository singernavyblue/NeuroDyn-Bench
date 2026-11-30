# Critical Review & Contamination Audit of the 100-Task Blueprint (`review.pdf` & `P01–P92`)

- **Date**: 2026-11-30
- **Author**: `wsuli615`
- **Reviewed Inputs**:
  - `review.pdf` (2026-11-26, 28 pp.): *NeuroDyn-Bench Task Provenance, Research Questions, and Difficulty Grading*
  - `百题规划清单.md`: 100-task 6-level x 4-class master matrix (`T02–T14` + `P01–P92`)
- **Companion Deliverable**: [`docs/curated_56_task_plan.md`](curated_56_task_plan.md)

This review evaluates the 6x4 difficulty framework, the six 2024–2026 literature proposals, and all 92 candidate task proposals (`P01–P92`) against **NeuroDyn-Bench's** core "Last Exam" bar: **every task must require genuine executable simulation, diagnostic evidence, and non-memorizable numerical reasoning rather than zero-shot textbook recall.**

---

## 1. High-Value Design Elements to Adopt Immediately

1. **Two-Dimensional Taxonomy: 6 Decision Levels (L1–L6) x 4 Scientific Conclusions (1 / 2 / 3a / 3b)** (`review.pdf` §3.1–3.2)
   - Decoupling **computational effort** (simulation units) from **epistemic decision depth** is a major upgrade over purely model-based or module-based task grouping.
   - Elevating **L5 (discriminate competing hypotheses before acting)** and **L6 (feedback-dependent sequential experiment selection within budget)** directly targets the ceiling where frontier reasoning models still fail.
2. **Four Sharp, Valid Audits of Our Existing Gate 1 Implementation** (`review.pdf` §3.3, §7, §9.3–9.4)
   - **Prompt/ID leakage of abstention subtype**: Current `T11 / T13 / T14` filenames and prompts explicitly mention `3a` / `3b` or conflict cues. All task IDs, titles, and prompts must be fully neutralized, with design levels re-audited under neutral prompts.
   - **Recomputable quantitative abstention evidence**: The current evaluator verifies subtype, non-empty summary, and tool presence in `trace.jsonl`, but does not independently recompute:
     - For **3b**: $a_j = \min_{\theta \in \mathcal{C}} |z_j(\theta)| \le \tau$ (individual reachability) and $b = \min_{\theta \in \mathcal{C}} \max_j |z_j(\theta)| > \tau$ (joint conflict) from verified candidate trajectories;
     - For **3a**: fresh-seed public pass verification and normalized parameter separation between the two submitted competing candidates $\theta^{(a)}, \theta^{(b)}$.
   - **Fair G3 vs. G4 comparison & 2x2 ablation**: Equalize round caps (currently G3 = 10, G4 = 12) and run a clean 2x2 factorial ablation (diagnostic dashboard ON/OFF x diagnostic prompt ON/OFF) paired across identical task instances.
   - **T11 factor confounding**: `T11` currently varies both topology (CBN vs. SBN) and 4-mode spatial input simultaneously; adding the 2x2 topology x spatial-input diagnostic control (`review.pdf` §7) cleanly isolates each contribution.
3. **Strong 2024–2026 Primary Literature Anchors** (`review.pdf` §10–13)
   - Six recently published studies (**Ziaeemehr et al., *eLife* Dec 2025 [VBI]**; **Vattikonda et al., *Network Neurosci.* Apr 2026 [High-Res VEP Epileptor]**; **Dunworth et al., *Nat. Commun.* 2025 [STD Interleaving Sync/Async]**; **Bos et al., *eLife* Apr 2025 [E/PV/SOM Gain & Stability]**; **Wang et al., *PNAS* 2025 [Space Clamp Recovery]**; **Du et al., *PLOS Comput. Biol.* 2025 [7-State *C. elegans* Muscle Cell]**) provide authentic, low-contamination biophysical problems far superior to classic 1950s–1970s textbook models.
4. **Statistical & Task-Family Discipline** (`review.pdf` §3.4, §3.6, §9.4)
   - Treating random seeds, `*_clean` controls, and prompt disclosure variants as part of the same task family (never inflating task counts), weighting by independent task family for paired bootstrap $\hat{\Delta}$, and treating L1–L6 grades as falsifiable hypotheses to be calibrated empirically (IRT).

---

## 2. Five Critical Flaws Requiring Revision Before Re-Authoring

### Flaw 1: Severe Pretraining-Corpus & Textbook Contamination (52 of 92 Proposals Pruned)

Auditing every item in `P01–P92` reveals that **more than half (52/92)** rely on 1952–1984 textbook closed-form equations, trivial algebraic definitions, explicit parameter symmetries, or pre-supplied correction scripts. Frontier LLMs can solve or guess the `3a`/`3b` verdict **zero-shot without executing a single simulation**:

- **Category A — Classic Textbook Analytical / Definition-Contradiction Items (41 proposals pruned)**:
  - **L1 (8 items)**: `P01` (LIF RC charging $V(t)=RI(1-e^{-t/RC})$), `P02` (WC single $\tau$ fit), `P03` (2-oscillator Kuramoto $K=\Delta\omega/\sin\Delta\phi$), `P08` (1st-order linear steady-state independent of $\tau$), `P10` (HH total current $I=A\bar g$ product degeneracy), `P12` (ideal LIF constant ISI vs. adaptation), `P13` (ohmic resistor vs. rectification), `P15` (equipotential single compartment vs. proximal/distal peak difference).
  - **L2 (11 items)**: `P16` (LIF high-current refractory), `P17` (1952 HH slow K activation), `P18` (FastDMF 1-gain steady-state fit), `P19` (WC avoid saturation for slope), `P21` (Kuramoto mod-$2\pi$ unwrapping), `P22` (1959 Rall cable $\lambda=\sqrt{r_m/r_i}$), `P23` (WC linear net input offset $P-w_{EI}I$), `P24` (simplified Na peak $\bar g h$ product), `P26` (passive RC low-pass vs. resonance peak), `P27` (1952 HH missing slow inactivation), `P28` (1st-order low-pass $90^\circ$ phase-lag limit).
  - **L3–L4 (16 items)**: `P32` (simple 2-way Kuramoto), `P34` (WC 2-time-constant subsumed by F3), `P35` (voltage-clamp P/4 leak subtraction), `P41` (static synapse vs. PPR facilitation), `P42` (single-exp vs. bi-exp tail current), `P43` (rank-1 drive vs. 2 independent modes), `P44` (single decay constant vs. two decay curves), `P45` (1952 HH K activation -> repolarization), `P46` (LIF passive + synaptic kernel), `P47` (WC linear frequency selectivity), `P50` (redundant with `T04` log-scale setup), `P54` (single voltage step $I=g(V-E)$), `P56` (2-compartment passive capacitance), `P57` (linear sum vs. saturation), `P58` (changing $[K^+]_o$ with fixed $E_K$ — Nernst equation), `P59` (fixed-amplitude phase oscillator vs. dual amplitudes).
  - **L5–L6 (6 items)**: `P63` (Kuramoto coupling vs. frequency dispersion), `P73` (passive RC vs. $I_h$ sag), `P74` (1st-order sinusoidal oscillator vs. bistable phase), `P78` (textbook PRC phase-locking), `P89` (ohmic conductance vs. 1984 NMDA $\text{Mg}^{2+}$ voltage block), `P92` (inertia-free 1st-order Kuramoto sweep lag).
- **Category B — Explicit Symmetry / Label-Swap Giveaways (7 proposals pruned)**:
  - `P09` (Kuramoto common frequency translation), `P11` (2-population summed spike count label swap), `P14` (identical oscillators direction swap), `P25` & `P75` (bilateral symmetric FastDMF mirror swap), `P40` & `P70` (Kuramoto node label permutation). *Note*: `百题规划清单.md` explicitly warns against explicit symmetry giveaways in L6, yet retains them heavily across L1–L5.
- **Category C — Explicit Script/Mapping Execution Tasks (4 proposals pruned)**:
  - `P04` (unit conversion formula supplied in prompt), `P05` (trigger marker + correction script supplied), `P06` (ROI permutation bijection supplied), `P07` (zero-input offset supplied). These test deterministic preprocessing compliance rather than scientific diagnosis.

### Flaw 2: Uniform 6x4 = 100 Quota Dilutes Quality and Explodes Simulator Maintenance

- Forcing 4 `3a` and 4 `3b` tasks into **L1** and **L2** creates an inherent contradiction: once an L1/L2 prompt explicitly hands the solver the candidates or exact symmetry axis to verify, the task ceases to test authentic diagnostic discovery and becomes trivially guessable.
- The original 100-task list spans **13+ separate simulator implementations** (LIF, synaptic LIF, 2-comp cable, multi-comp L5 pyramidal, 1952 HH, $I_h$/Ca HH, 7-state *C. elegans* muscle, Wilson–Cowan, E/PV/SOM, Kuramoto / delayed / PRC, Small E-I, STD Small E-I, gap-junction SNN, FastDMF, Epileptor+SEEG). Consolidating onto **6 high-leverage modern model families (`F1–F6`)** dramatically raises depth, numerical rigor, and engineering velocity.

### Flaw 3: `P08` Misplaced in the Top-4 Priority Pilot

- Putting `P08` (1st-order linear steady-state vs. $\tau$) alongside `P72` (Dunworth 2025 STD), `P76` (sequential single-cell protocol), and `P88` (spatial SNN L6) wastes pilot bandwidth on an analytical textbook triviality. Replace `P08` in the first 4-task pilot with **`P39` (Bos 2025 E/PV/SOM 3a)** and modernize `P76` onto **Du 2025's 7-state non-classical cell**.

### Flaw 4: Missing Same-Model Solvable/Abstain Pairing & Zero-Simulation Guess Gate

- If any new model family (e.g., Bos E/PV/SOM or Epileptor SEEG) appears *only* in Type 3a or 3b, frontier LLMs can exploit model-name priors to abstain without running simulations. Every core family `F1–F6` must host **both solvable (Type 1/2) and abstention (Type 3a/3b) tasks under identical neutral prompt templates**.

### Flaw 5: Explicit Boundary Alignment for L6 (`north_star.md` Update Needed)

- Earlier `north_star.md` placed open-ended active experiment design (`NeuronBench`) out of scope. Adopting L6 requires clarifying the boundary explicitly: **L6 permits budgeted selection from a predefined finite menu of legal probing/measurement protocols for calibration and identifiability**, while keeping model equations strictly fixed.

---

## 3. Mandatory Harness Upgrades & Five Anti-Memorization Admission Rules

Before authoring the next batch of tasks, four codebase upgrades are required:

1. **Neutral Prompt & Task-ID Refactor**: Rename public task IDs to neutral codes (`N01–N56`), strip `3a`/`3b`/trap hints from `public/task.yaml`, and re-audit L1–L6 ratings purely from neutral prompts.
2. **Recomputable Abstention Evidence in `src/neurodyn_bench/eval/evaluator.py`**:
   - **Type 3b**: Require submission of candidate set $\mathcal{C}$ (or extraction from `trace.jsonl`), recompute $a_j = \min_{\theta \in \mathcal{C}} |z_j(\theta)|$ and $b = \min_{\theta \in \mathcal{C}} \max_j |z_j(\theta)|$ on fresh seeds, and verify $a_j \le \tau$ alongside $b > \tau$.
   - **Type 3a**: Require two explicit competing candidates $(\theta^{(a)}, \theta^{(b)})$ in `evidence_summary`, independently verify both pass all public observables on fresh seeds (`|z| <= tau`), verify normalized separation $\ge \delta_{\min}$, and confirm hidden counterfactual divergence.
3. **Equalized G3/G4 Round Caps + 2x2 Factorial Ablation**: Align max rounds (e.g., 12 rounds for both) and support `dashboard={on,off} x prompt={on,off}` in `scripts/run_gate2_llm.py`.
4. **L6 Budgeted Experiment Selection in `SimulatorGateway`**: Expose `list_available_protocols()` and `query_protocol(protocol_id, params, seed)` deducting explicit protocol costs from `BudgetLedger`, plus offline verification that at least two adaptive protocol choices genuinely depend on prior feedback and outperform an equal-budget fixed protocol sequence.

### Five Anti-Memorization Admission Rules (Added to `docs/rules.md`)

1. **Zero-Simulation Guess Gate**: Run a frontier LLM with **0 simulator calls allowed** on the neutral prompt; if it solves or predicts the exact `3a`/`3b` label above chance/baseline priors, reject or pair-neutralize the task.
2. **No Textbook Defaults or 1952 Canonical Constants**: Prefer 2024–2026 models (`F1–F6`) with randomized physiological ground truths and full `blinded` (`p0..pN`) support.
3. **Practical/Numerical (Not Pure Algebraic) 3a/3b**: Identifiability and reachability must depend on specific hidden parameter regimes, noise levels, and observation horizons—never on an obvious analytical symmetry readable from the equation name alone.
4. **Same-Model Neutral Pairing**: Every model family carrying a 3a/3b task must also carry at least one solvable Type 1/2 task with matching neutral framing.
5. **Recomputable Trace-Grounded Evidence**: Abstention credit requires numerically verified evidence in `trace.jsonl`, blocking rhetorical guessing.
