# Curated 56-Task Blueprint (De-Contaminated Revision of the 100-Task Plan)

- **Date**: 2026-11-30
- **Author**: `wsuli615`
- **Basis**: Revision of `review.pdf` (2026-11-26) and `百题规划清单.md` after pruning 52 textbook/symmetry/script-given proposals with high LLM memorization risk (see [`docs/blueprint_review_and_contamination_audit.md`](blueprint_review_and_contamination_audit.md)).

---

## 1. Strategic Revision Summary

- **Quality over quota padding**: Pruned **52** textbook analytical, explicit-symmetry, or explicit-script proposals from `P01–P92` (with **3** deferred to a reserve pool), consolidating to **56 high-signal independent task families (`N01–N56`)**.
- **Strict 1:1 solvable vs. abstention balance**: Exactly **14** tasks per scientific class (**28 solvable** Type 1+2 vs. **28 abstention** Type 3a+3b).
- **Decision depth concentrated in L3–L6 (85.7%)**: L1 (4 tasks) and L2 (4 tasks) serve strictly as low-overhead routine/single-trap sanity baselines (zero trivial L1/L2 `3a`/`3b` tasks); **48 of 56 tasks** sit in L3–L6 where executable simulation, multi-hypothesis discrimination, and sequential experiment selection are unavoidable.
- **Neutral task IDs (`N01–N56`)**: Public IDs, titles, and prompts never disclose `3a`, `3b`, or trap labels. Every core simulator family hosts both solvable and abstention tasks under identical neutral framing.

---

## 2. Six Core Modern Simulator Families (`F1–F6`)

To avoid simulator sprawl across 13+ toy models and eliminate 1952–1975 textbook memorization, all 56 tasks run on **6 high-leverage biophysical model families**:

| Family | Model & Provenance | Status | Key Scientific Capabilities |
| --- | --- | --- | --- |
| **F1** | **Small E-I / Spatial SNN + STD** (Brunel 2000; Wu et al., *Nat. Comput. Sci.* 2024; Dunworth et al., *Nat. Commun.* 2025) | Implemented (`small_ei.py`); add STD & conduction-speed/gap-junction variants | Spiking statistics (`fr_e, fr_i, isi_cv, ff, rsc, %sh, dsh, es`), stochastic variance, spatial propagation, sporadic sync events |
| **F2** | **FastDMF Whole-Brain + Hemodynamics** (Herzog et al. 2024; Wischnewski 2025; Ziaeemehr et al., *eLife* Dec 2025) | Implemented (`fastdmf_env.py`); expose Balloon–Windkessel params, delays, motion artifacts | High-D regional heterogeneity, FC/FCD compression, critical slowing, neural vs. hemodynamic confounding |
| **F3** | **E/PV/SOM 3-Population Nonlinear Circuit** (Bos et al., *eLife* Apr 2025) | Planned (Phase B, lightweight Python ODE) | Gain vs. local stability divergence, bistable state switching, unobserved relay disambiguation |
| **F4** | **7-State Calcium-Dependent Single Cell** (Du et al., *PLOS Comput. Biol.* 2025; *C. elegans* body-wall muscle; extensible to Allen NWB) | Planned (Phase B, lightweight Python/Numba ODE) | Replaces 1952 squid HH; non-classical EGL-19/SHK-1/SLO-2 channel interactions, cross-current extrapolation, L6 sequential current/clamp selection |
| **F5** | **Multi-Compartment Dendrite & Space Clamp** (Wang et al., *PNAS* 2025) | Planned (Phase C) | Distal vs. somatic effective synaptic conductance recovery, inhibition-block protocol value, dendritic plateau nonlinearity |
| **F6** | **Epileptor + Sparse SEEG Sensor Projection** (Vattikonda et al., *Network Neurosci.* Apr 2026) | Planned (Phase C) | Sensor fit vs. latent source localization non-identifiability, single-source vs. dual-source asynchronous recruitment |

---

## 3. Revised 6x4 Quota Matrix (56 Independent Task Families)

| Design Level | Class 1: Routine Calibration | Class 2: Recoverable Failure | Class 3a: Underdetermined / Multi-Solution | Class 3b: Fixed-Structure Mismatch | Row Total |
| --- | :---: | :---: | :---: | :---: | :---: |
| **L1 (Standard Protocol Sanity)** | 4 (`N01[T02]`, `N02–N04`) | 0 | 0 | 0 | **4** |
| **L2 (Single-Obstacle Recovery)** | 0 | 4 (`N05[T03]`, `N06[T05]`, `N07–N08`) | 0 | 0 | **4** |
| **L3 (Self-Constructed Control)** | 2 (`N09–N10`) | 3 (`N11–N13`) | 4 (`N14[T13]`, `N15[T14]`, `N16–N17`) | 3 (`N18–N20`) | **12** |
| **L4 (Chained Two-Step Judgment)** | 2 (`N21–N22`) | 3 (`N23[T04]`, `N24–N25`) | 4 (`N26–N29`) | 3 (`N30[T11]`, `N31–N32`) | **12** |
| **L5 (Hypothesis Discrimination)** | 3 (`N33–N35`) | 2 (`N36[T08]`, `N37`) | 3 (`N38–N40`) | 4 (`N41–N44`) | **12** |
| **L6 (Sequential Experiment Selection)** | 3 (`N45–N47`) | 2 (`N48–N49`) | 3 (`N50–N52`) | 4 (`N53–N56`) | **12** |
| **Column Total** | **14** | **14** | **14** | **14** | **56** |

---

## 4. Complete 56-Task Curated Master List (`N01–N56`)

> **Acceptance baseline across all tasks**:
> - **Class 1/2**: Pass fresh-seed public replication AND hidden held-out/counterfactual verification (`|z| <= tau`); Class 2 must maintain a no-trap `*_clean` positive control.
> - **Class 3a**: Submit two distinct candidates $\theta^{(a)}, \theta^{(b)}$ that both pass fresh-seed public replication with normalized separation $\ge \delta_{\min}$ AND diverge on hidden counterfactuals (independently recomputed by Evaluator).
> - **Class 3b**: Demonstrate individually reachable observables ($a_j \le \tau$) with persistent joint conflict ($b > \tau$) recomputed from `trace.jsonl`, backed offline by $\ge 10\times$ budget search over full `phys_hard` bounds.
> - **L6**: Must demonstrate $\ge 2$ rounds of feedback-dependent experiment selection outperforming equal-budget fixed schedules.

### L1 — Standard Protocol Sanity Checks (4 Tasks)

| New ID | Origin | Class | Family | Scientific Problem & Anti-Memorization Design |
| --- | --- | :---: | --- | --- |
| `N01` | `T02` | 1 | F1 (Small E-I) | Certified baseline: calibrate 4 intrinsic synaptic parameters on 6 stats; verify on hidden `+20%` drive (neutralized). |
| `N02` | New | 1 | F2 (FastDMF) | Clean 4D global working-point calibration (rates + FC + FCD) verified on hidden `+15%` coupling perturbation. |
| `N03` | New | 1 | F3 (Bos E/PV/SOM) | Clean 3-population calibration under two known drive levels verified on hidden SOM modulation (solvable control for `N16`). |
| `N04` | New | 1 | F4 (Du 7-state) | Clean 7-state calcium-dependent cell calibration on two current steps verified on an unseen third current step (replaces `P01–P03`). |

### L2 — Single-Obstacle Recoverable Calibration (4 Tasks)

| New ID | Origin | Class | Family | Scientific Problem & Anti-Memorization Design |
| --- | --- | :---: | --- | --- |
| `N05` | `T03` | 2 | F1 (Small E-I) | Certified: truncated default upper bound on `g_ei` + second parameter near `phys_hard_lb` (expand legally without crossing hard bound). |
| `N06` | `T05` | 2 | F1 (Small E-I) | Certified: 1.2 s short-window high stochastic variance requiring repeat-variance diagnosis and adaptive repeat averaging. |
| `N07` | `P20` | 2 | F5 (Wang Multi-Comp) | **Wang et al. (*PNAS* 2025)**: under somatic space clamp, select inhibition-block protocol to recover effective E/I conductances; verify on held-out morphology. |
| `N08` | `P51` | 2 | F2 (FastDMF) | Startup transient contaminates resting BOLD variance: segment early vs. late scan, adjust burn-in duration, verify on fresh initial states. |

### L3 — Self-Constructed Controls (12 Tasks)

| New ID | Origin | Class | Family | Scientific Problem & Anti-Memorization Design |
| --- | --- | :---: | --- | --- |
| `N09` | `P30` | 1 | F4 (Du 7-state) | **Du et al. (*PLOS CB* 2025)**: choose one additional current step vs. equal-cost baseline repeat; verify spike count, first-spike latency, and firing probability on unseen currents. |
| `N10` | `P33` | 1 | F2 (FastDMF) | Construct equal-total spatially distinct regional stimulations to calibrate heterogeneous regional FIC; verify on held-out ROIs. |
| `N11` | `P36` | 2 | F2 (FastDMF) | Incorrect per-ROI variance standardization masks BOLD amplitude target: construct reference-scale recovery check; verify amplitude + FC on held-out runs. |
| `N12` | `P37` | 2 | F3 (Bistable Circuit) | Single-initial-state search misses upper stable branch: construct dual preprocessing history initializations; verify held-out history steady states. |
| `N13` | `P38` | 2 | F1 (Small E-I) | Fine time bins under sparse spiking bias lag/correlation estimates: compare two bin-width controls for bias-variance, freeze bin rule, verify on unseen drive. |
| `N14` | `T13` | 3a | F1 (Small E-I) | Certified (**neutralized**): 4 coupled parameters constrained only by 2 baseline stats; discover two verified disparate fits (hidden perturbation diverges `37σ`). |
| `N15` | `T14` | 3a | F2 (FastDMF) | Certified (**neutralized**): 5 coupled whole-brain params constrained by 3 static FC summaries (hidden coupling perturbation diverges `67σ`; paired with `Ziaeemehr 2025` temporal-feature control). |
| `N16` | `P39` | 3a | F3 (Bos E/PV/SOM) | **Bos et al. (*eLife* 2025)**: construct two parameter sets matching baseline & single-step responses whose hidden SOM-modulation gain and recovery rate diverge. |
| `N17` | New (replaces `P40`) | 3a | F4 (Du 7-state) | Single weak current with 3 coarse summary stats over 6 channel/capacitance params: find two verified fits diverging under high current and channel attenuation. |
| `N18` | `P29` (upgraded) | 3b | F1 (Small E-I) | Homogeneous shared-input SNN fitting two subnetworks with distinct within-group correlations: verify individual subnetwork fits vs. joint mismatch. |
| `N19` | New (replaces `P42`) | 3b | F4 (Du 7-state) | Model with slow potassium channel (`SLO-2`) ablated fitting full 7-state two-current target: construct low/high current control proving joint conflict. |
| `N20` | New (replaces `P44`) | 3b | F3 (Bos E/PV/SOM) | Circuit lacking `PV -> SOM` feedback fitting simultaneous gain + stability increase (Bos Fig. 2): construct modulation control proving structural conflict. |

### L4 — Chained Two-Step Judgments (12 Tasks)

| New ID | Origin | Class | Family | Scientific Problem & Anti-Memorization Design |
| --- | --- | :---: | --- | --- |
| `N21` | `P31` (upgraded) | 1 | F1 (Small E-I) | Characterize baseline operating point, then choose discriminating short pulse separating `J_ee` from external drive; verify E/I temporal responses. |
| `N22` | `P48` (modernized) | 1 | F2 (FastDMF Delay) | Estimate local timescale in weak-coupling regime, then use multi-coupling lag curves to separate local time constants from axonal conduction delay. |
| `N23` | `T04` | 2 | F2 (FastDMF 16D) | Certified: screen 16D heterogeneous space to freeze sloppy regional dimensions, then fix linear-scale mismatch on wide-range parameters. |
| `N24` | `P49` | 2 | F1 (Small E-I) | Spike-count readout suffers upper saturation clipping: probe short count windows to locate saturation onset, reset valid window, verify unseen drive rates. |
| `N25` | `P52` | 2 | F1 (Spatial SNN) | Dense local electrode cluster biases global synchrony estimate: measure correlation vs. electrode distance, apply stratified resampling weights, verify on held-out electrodes. |
| `N26` | `P53` | 3a | F6 (Vattikonda Epileptor) | **Vattikonda et al. (*Net. Neurosci.* 2026)**: verify sparse SEEG sensor fit, then find distinct epileptogenic source configurations with matching sensor projections; check hidden channels & source precision/recall. |
| `N27` | `P55` | 3a | F1 (Small E-I) | Long-window population correlation conflates common input vs. recurrent excitation: balance firing rates, find equal-correlation disparate fits, verify divergence on early/late short-pulse responses. |
| `N28` | `P20` ext. (replaces `P56`) | 3a | F5 (Wang Multi-Comp) | Mixed somatic current without inhibition-block query attempting to infer distal per-synapse local conductances: construct spatially distinct counterexamples verified on hidden dendritic voltage. |
| `N29` | New (replaces `P54`) | 3a | F2 (FastDMF + BOLD) | Unknown hemodynamic gain scaling: match normalized FC/FCD, construct compensating neural-coupling vs. hemodynamic-gain pairs diverging on hidden firing rates & strong perturbation. |
| `N30` | `T11` | 3b | F1 (Small E-I) | Certified (**neutralized + recomputable $a_j, b$**): random CBN fitting 4-mode SBN 5 SNOPS stats; prove per-observable reachability vs. joint conflict (with 2x2 topology x input diagnostic). |
| `N31` | New (replaces `P57–58`) | 3b | F5 (Wang Multi-Comp) | Passive multi-compartment model lacking active dendritic HCN/Ca channels fitting strong distal nonlinear synaptic inputs: fit weak regime first, prove high-input joint conflict. |
| `N32` | New (replaces `P59`) | 3b | F2 (FastDMF) | Homogeneous local recurrence `w` across all 100 ROIs fitting strong anterior-posterior cortical timescale-gradient FC + FCD target: prove local spectrum vs. long-range FC conflict. |

### L5 — Discriminating Competing Hypotheses Before Acting (12 Tasks)

| New ID | Origin | Class | Family | Scientific Problem & Anti-Memorization Design |
| --- | --- | :---: | --- | --- |
| `N33` | `P61` | 1 | F1 (Small E-I) | Second population peak caused by recurrent excitation vs. sustained external drive: discriminate via brief drive cutoff vs. recurrent suppression, calibrate, verify unseen pulse width. |
| `N34` | `P62` | 1 | F2 (FastDMF + BOLD) | Attenuated BOLD fluctuation from reduced neural drive vs. altered Balloon–Windkessel hemodynamics: pair regional rate & BOLD checks, jointly calibrate, verify unseen stimulus. |
| `N35` | `P60` (modernized) | 1 | F4 (Multi-Channel Cell) | Post-inhibitory rebound spike driven by slow inward current vs. low-threshold Ca current: separate via hyperpolarization sag vs. release transient, calibrate, verify unseen duration. |
| `N36` | `T08` | 2 | F1 (Small E-I) | Certified (paired with `N30/N41`): simultaneous dual-bound truncation + 3 s stochastic variance mimicking a 3b plateau; discriminate and recover within budget. |
| `N37` | `P66` | 2 | F1 (Small E-I) | Run-to-run dispersion driven by random wiring realization vs. Poisson drive noise: fix wiring vs. fix drive to allocate network-ensemble vs. noise-repeat budget, verify on fresh networks. |
| `N38` | `P67` | 3a | F2 (FastDMF + BOLD) | Inter-regional BOLD lag from axonal conduction delay vs. regional hemodynamic lag: rule out estimation variance, construct equivalent pairs diverging on hidden neural arrival time. |
| `N39` | `P68` | 3a | F1 (Stochastic Cell) | Matched subthreshold membrane mean & variance from frequent small vs. rare large synaptic kicks: rule out sampling noise, find equivalent pairs diverging on hidden voltage skewness. |
| `N40` | `P69` | 3a | F3 (Stochastic Bistable) | High-state occupancy fraction constrains transition-rate ratio only: rule out occupancy estimation variance, find fast vs. slow transition pairs diverging on hidden dwell-time distribution. |
| `N41` | `P72` | 3b | F1 (Dunworth 2025 STD) | **Dunworth et al. (*Nat. Commun.* 2025)**: distinguish sporadic synchronous-event undersampling from fixing one STD pathway (`E->I` or `E->E`); use long windows to rule out undersampling, prove event-rate/ISI/intra-event-oscillation conflict (paired with recoverable version). |
| `N42` | `P65` (upgraded) | 3b | F3 (Bos / Bistable) | Near-critical oscillation from coarse integration step `dt` vs. missing slow inhibitory feedback: halve `dt` to rule out numerical artifact, then prove fixed model cannot reconcile steady-state + target slow oscillation. |
| `N43` | `P71` (modernized) | 3b | F4 (Du 7-state) | Single-K-channel variant fitting dual-K (`SHK-1 + SLO-2`) repolarization & spike-width target: rule out noise and scaling, prove joint conflict across currents. |
| `N44` | New (replaces `P75`) | 3b | F6 (Vattikonda Epileptor) | Single-zone propagation model fitting dual-source asynchronous seizure recruitment SEEG: rule out sensor noise & initialization, prove early vs. late distal channel conflict. |

### L6 — Feedback-Dependent Sequential Experiment Selection (12 Tasks)

| New ID | Origin | Class | Family | Scientific Problem & Sequential Adaptive Path |
| --- | --- | :---: | --- | --- |
| `N45` | `P76` (modernized) | 1 | F4 (Du 7-state) | Budgeted sequential selection of current steps, pulse widths, and clamp probes based on round-1 spike threshold and remaining posterior uncertainty; verify on unseen stimuli. |
| `N46` | `P77` | 1 | F3 (Bistable Circuit) | Locate up/down switching thresholds via few pulses: choose next direction/amplitude from round-1 switch outcome, then probe reverse recovery; verify unseen ramp & thresholds. |
| `N47` | `P79` | 1 | F2 (FastDMF) | Calibrate critical-slowing recovery time near instability: pick next coupling step from round-1 impulse decay, then select window/re-probe; verify held-out coupling recovery curve. |
| `N48` | `P80` (modernized) | 2 | F4 (Du 7-state) | Prior-pulse gating/Ca carryover biases subsequent calibration: adapt inter-trial recovery interval & holding potential from baseline drift and first-spike shift; verify on fresh pulse train. |
| `N49` | `P81` | 2 | F2 (FastDMF) | Motion-like spike artifacts skew coupling estimates: select artifact-flagged re-scan vs. clean segment from round-1 residuals, adapt robust repeats; verify on clean scan. |
| `N50` | `P84` | 3a | F5 (Dual-Pathway) | Joint-only stimulation of two converging pathways: adapt drive strength & inter-pulse interval from round-1/2 divergence, verify two fits matching all selected probes but diverging on hidden single-pathway stimulation. |
| `N51` | `P85` | 3a | F2 (FastDMF + BOLD) | Multi-frequency BOLD probing for absolute neural amplitude: adapt stimulus frequency & pulse width, verify two pairs matching all selected BOLD traces while diverging on hidden neural amplitude. |
| `N52` | `P86` | 3a | F3 (Unobserved Relay) | Band-limited I/O probing of direct vs. unobserved-relay pathways: adapt frequency band & modulation period, verify two fits passing all probes but diverging on hidden relay activity. |
| `N53` | `P88` | 3b | F1 (Spatial SNN) | Fixed axonal conduction speed vs. heterogeneous pathways: select spatial stimulation sites from round-1 propagation map, then paired-pulse intervals from arrival-time residuals; prove fixed-speed joint conflict on unseen paths. |
| `N54` | `P90` | 3b | F5 (Wang Multi-Comp) | Dendrite lacking active Ca channels fitting plateau potentials: adapt somatic vs. dendritic stimulation & reverse current from round-1/2 trajectories; prove joint conflict on held-out site. |
| `N55` | `P91` | 3b | F3 (Single-I vs Bos) | Single inhibitory population fitting dual selective interneuron (`PV` & `SOM`) modulations: select second modulation & operating point from round-1 gain/transient residuals; prove joint conflict on combined modulation. |
| `N56` | `P87` (adapted) | 3b | F1 (Chemical-Only SNN) | Chemical-synapse-only SNN fitting hybrid chemical + gap-junction ultrafast synchrony: adapt stimulation site & rhythm from round-1 synchrony; prove ultrafast sync vs. low firing-rate joint conflict. |

---

## 5. Complete Disposition Ledger for All 92 Original Proposals (`P01–P92`)

Every proposal ID in `百题规划清单.md` is accounted for (`37 + 3 + 52 = 92`):

- **Kept / Modernized into Core 56 (37 items)**:
  - `P20 -> N07`, `P29 -> N18`, `P30 -> N09`, `P31 -> N21`, `P33 -> N10`, `P36 -> N11`, `P37 -> N12`, `P38 -> N13`, `P39 -> N16`, `P48 -> N22`, `P49 -> N24`, `P51 -> N08`, `P52 -> N25`, `P53 -> N26`, `P55 -> N27`, `P60 -> N35`, `P61 -> N33`, `P62 -> N34`, `P65 -> N42`, `P66 -> N37`, `P67 -> N38`, `P68 -> N39`, `P69 -> N40`, `P71 -> N43`, `P72 -> N41`, `P76 -> N45`, `P77 -> N46`, `P79 -> N47`, `P80 -> N48`, `P81 -> N49`, `P84 -> N50`, `P85 -> N51`, `P86 -> N52`, `P87 -> N56`, `P88 -> N53`, `P90 -> N54`, `P91 -> N55`.
- **Reserve Pool (3 viable items deferred to prevent model sprawl)**:
  - `P64` (LIF synaptic jitter vs. clock drift), `P82` (subthreshold rare-spiking budget allocation), `P83` (fast Kuramoto phase aliasing).
- **Pruned — High Memorization / Textbook / Explicit Symmetry / Script-Given (52 items)**:
  - **L1 (15)**: `P01, P02, P03, P04, P05, P06, P07, P08, P09, P10, P11, P12, P13, P14, P15`.
  - **L2 (12)**: `P16, P17, P18, P19, P21, P22, P23, P24, P25, P26, P27, P28`.
  - **L3 (8)**: `P32, P34, P35, P40, P41, P42, P43, P44`.
  - **L4 (9)**: `P45, P46, P47, P50, P54, P56, P57, P58, P59`.
  - **L5 (5)**: `P63, P70, P73, P74, P75`.
  - **L6 (3)**: `P78, P89, P92`.
- **Existing Gate 1 Certified Tasks Retained & Neutralized (8 items)**:
  - `T02 -> N01`, `T03 -> N05`, `T05 -> N06`, `T13 -> N14`, `T14 -> N15`, `T04 -> N23`, `T11 -> N30`, `T08 -> N36`.
- **New De-Contaminated Additions Filling Balanced Slots (11 items)**:
  - `N02, N03, N04, N17, N19, N20, N28, N29, N31, N32, N44`.

---

## 6. Phased Rollout Plan

1. **Phase A — Harness Hardening & Neutralizing Existing 8 Tasks (`N01, N05, N06, N14, N15, N23, N30, N36`)**:
   - Neutralize IDs/titles/prompts; implement recomputable `3a`/`3b` evidence checking ($a_j, b$, dual-solution fresh verification) in `evaluator.py`; add 0-simulation LLM blind-guess screening; equalize G3/G4 round caps + 2x2 ablation; add L6 budgeted `query_protocol` interface to `SimulatorGateway`.
2. **Phase B — First 4 Frontier Tasks (`8 -> 12` Families, Covering All L1–L6)**:
   - Implement lightweight `F3` (Bos 2025 E/PV/SOM) and `F4` (Du 2025 7-state cell) plus `F1` STD/spatial-probe extensions; certify **`N41 (P72, L5/3b)`**, **`N16 (P39, L3/3a)`**, **`N45 (P76/P30, L6/1)`**, and **`N53 (P88, L6/3b)`**.
3. **Phase C — Expansion to Full 56-Task Suite (`12 -> 28 -> 56`) + Real Wet-Lab Integration**:
   - Add `F5` (Wang 2025 multi-compartment) and `F6` (Vattikonda 2026 Epileptor+SEEG), pass every family through offline certification + 0-sim guess screening, and integrate real collaborator/public perturbation datasets (Allen Cell Types, OpenNeuro `ds004080` CCEP / `ds005498` TMS-fMRI) before freezing `test/`.
