# Four-Pillar Physics-Informed Dual Kalman Filtering for Multi-Chemistry Lithium-Ion Battery State-of-Charge Estimation Across Aging and Sub-Zero Regimes

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Embedded: ARMv7E-M](https://img.shields.io/badge/Architecture-ARM%20Cortex--M4F%2FM7-0091BD.svg)](https://developer.arm.com/Processors/Cortex-M4)

---

## 📌 Overview

This repository provides the complete, self-contained, reproducible codebase, ANSI-C99 embedded kernels, and two-tier validation benchmark for the research article:

> **"Four-Pillar Physics-Informed Dual Kalman Filtering for Multi-Chemistry Lithium-Ion Battery State-of-Charge Estimation Across Aging and Sub-Zero Regimes"**  
> *Huy Hoang Le, Kim-Anh Nguyen*  
> Submitted to **Applied Energy** (Elsevier).

Every observer initializes blindly from fresh room-temperature calibration ($100\%$ SOH, $25^\circ\text{C}$) without oracle aging or target-cell telemetry leakage, undergoing systematic validation across **nine estimators** (`EKF`, `AEKF`, `UKF`, `DEKF`, `SMO`, `BiLSTM-Attn`, `PINN-SOC`, `MLP (Unconstrained)`, and the proposed **Canonical Four-Pillar PIDKF**) spanning:

- **Tier 2 Calibrated Electro-Thermal-Aging Co-Simulation** (INR18650-20R NMC & A123 ANR26650M1-B LFP, 5-seed Mean$\pm$SD):
  - Nominal tracking ($25^\circ\text{C}$, $100\%$ SOH) & progressive capacity/impedance fade ($100\% \to 80\%$ SOH)
  - Wide thermal regimes ($0^\circ\text{C}$, $25^\circ\text{C}$, $45^\circ\text{C}$) & $-40\%$ initialization shock recovery
  - Hall current bias ($+0.25\;\text{A}$) + $25\;\text{mV}$ EMI sensor corruption & Mode II biphasic LFP plateau hysteresis
  - Five-seed stepwise Four-Pillar ablation ($85\%$ SOH @ $25^\circ\text{C}$ and $0^\circ\text{C}$), 8S series pack cell inconsistency & SOP safety, and ARMv7E-M profiling
- **Tier 1 Held-Out Public Laboratory Cycler Benchmarks** (17 held-out runs across 3 chemistries + EIS diagnostics):
  - **XJTU Batch-5** (NMC532 dynamic Random Walk, fresh & $\sim 86\text{--}87\%$ aged)
  - **NASA Ames PCoE** ($\text{LiCoO}_2$ aging, $43^\circ\text{C}$ high-rate, $4^\circ\text{C}$ cold discharge, and \texttt{B0006} broadband EIS diagnostics)
  - **UCCS Commercial \texttt{A123 ANR26650M1-B}** (EV LFP across $12\text{C}$ UDDS regen, FSAE, HwyCol, NYCC, reduced-capacity `A003`, and $-15^\circ\text{C}\text{--}35^\circ\text{C}$ thermal extremes)
  - **Multi-Cycle KACU Extension:** Causal Knee-Anchored Capacity Update (`PIDKFKACU`, opt-in `use_kacu=True`) evaluated on sequential `A003`/`A004` UCCS runs and $12$-cycle progressive LFP fade ($100\% \to 78\%$ SOH at $25^\circ\text{C}$ and $0^\circ\text{C}$)

---

## 🔬 Key Scientific Findings

- **Exact Nominal Precision Paired with Sub-Zero and Aging Generalization:** Smooth $[19^\circ\text{C}, 31^\circ\text{C}]$ regime gating eliminates the nominal hybrid accuracy penalty—achieving **$0.046\%$ NMC RMSE** (`0.036%` MAE, `0.255%` MaxE) and **$0.045\%$ LFP RMSE** ($8.9\times$ lower than No-Hysteresis EKF at `0.401%`)—while sustaining **$0.682\pm 0.086\%$ RMSE at $80\%$ SOH** (vs.\ `3.745%` EKF [$55.9\times$ surge] and `2.073%` DEKF) and **$0.647\pm 0.078\%$ RMSE at $0^\circ\text{C}$** (`0.133 ± 0.024%` at $45^\circ\text{C}$).
- **Rapid Startup Shock Recovery & Mode III Jacobian Shielding:** Empirical-Bayes startup variance inflation paired with conservative Secant OCV linearization slashes $-40\%$ SOC initialization recovery from **$966\;\mathrm{s}$ (DEKF)** to **$8.0\;\mathrm{s}$** ($1.0\;\mathrm{s}$ permanent $5\%$ settling, `0.829%` RMSE). Single-phase Clarke subgradient coupling enriches state updates $\mathbf{C}_{x,k}$ inside passive interiors while shielding physical parameter sensitivity $\mathbf{C}_{\theta,k}$, preserving ISS/UUB stability.
- **Triple-Chemistry Tier 1 Laboratory Leadership & EIS Root-Cause Diagnosis:** PIDKF ranks first in **14 of 17 held-out public laboratory runs** (`1.18%` 17-run geomean vs.\ `3.80%` DEKF) and wins **10 of 12** balanced cross-chemistry synthesis benchmarks at **$1.13\%$ geometric-mean RMSE** (vs.\ `3.22%` DEKF):
  - **XJTU NMC532:** Leads all $4/4$ held-out runs (**$0.233\%\text{--}1.602\%$**).
  - **NASA Ames $\text{LiCoO}_2$:** Cuts $4^\circ\text{C}$ cold collapse error $11.7\times\text{--}14.5\times$ (**$1.344\%\text{--}1.346\%$** vs.\ `15.752%–19.545%` DEKF), explained physically by $+73.8\%$ $R_{\text{ct}}$ escalation (`22.37 -> 38.89 mOhm`) in \texttt{B0006} Randles--CPE+L EIS fits.
  - **UCCS Commercial LFP:** Leads $6/8$ profiles (`0.398%` at $+15^\circ\text{C}$, `0.729%` at $+35^\circ\text{C}$) and cuts **$-15^\circ\text{C}$ deep-freeze error $38\times$** vs.\ DEKF (**$0.635\pm 0.027\%$** vs.\ `24.354%`).
- **Multi-Cycle KACU Resolution on Aged LFP:** Activating the causal Knee-Anchored Capacity Update (`PIDKFKACU`, `use_kacu=True`) cuts Cycle-2 `78.2%`-capacity `A003` error $3.7\times$ (**`6.139% -> 1.663%`**, $\hat{Q} = 2.062\;\mathrm{Ah}$ vs.\ `2.015 Ah` true), slashes sequential `A004` $30^\circ\text{C}$ errors to **`0.210%` (`HwyCol`) / `0.365%` (`NYCC`)**, and maintains **$\le 0.772\%$ RMSE** across $12$ progressive fade cycles ($100\% \to 78\%$ SOH at $25^\circ\text{C}$; `1.801%` vs.\ `6.291%` reset at $0^\circ\text{C}$).
- **Pack SOP Safety & Bare-Metal ANSI-C99 MCU Readiness:** Distributed 8S PIDKF protects weakest cell `#4` above anode copper dissolution (**$2.735\;\mathrm{V} > 2.50\;\mathrm{V}$** vs.\ `2.257 V` lumped over-dispatch, `0.423%` mean pack RMSE). Static zero-heap ANSI-C99 kernels execute in **$21.90\;\mu\mathrm{s}$** on $168\;\mathrm{MHz}$ Cortex-M4F (**$5.29\;\mu\mathrm{s}$** on Cortex-M7) with **$448\;\mathrm{B}$ RAM**, **$8,228\;\mathrm{B}$ ($8.04\;\mathrm{KB}$) Flash**, **$2,000$ FLOPs/step** ($0.35\%$ CPU load for 16 cells @ $10\;\mathrm{Hz}$), and $\le 0.00009\%$ 3,600-step `float32` parity.

---

## 🖼️ Architectural & Synthesis Overview

### 1. Paradigm Timeline, Multi-Physics Observability, & Canonical Four-Pillar PIDKF Architecture
| Evolution & Bottleneck Timeline | Coupled Multi-Physics Observability | Canonical Four-Pillar PIDKF |
| :---: | :---: | :---: |
| ![Timeline](results/fig1.png) | ![Observability](results/fig2.png) | ![Framework](results/fig3.png) |

### 2. Multi-Cycle LFP Capacity Tracking (`KACU`) & Cross-Chemistry Deployment Synthesis
| Tier 2 Multi-Cycle Aging (`PIDKFKACU`) | Cross-Chemistry Tier 1 & Pack Synthesis |
| :---: | :---: |
| ![KACU Multi-Cycle](results/fig13.png) | ![Cross-Chemistry Synthesis](results/fig17.png) |

---

## 📂 Repository Structure

```text
.
├── README.md                                    # Project documentation and reproducibility guide
├── LICENSE                                      # MIT Open-Source License
├── requirements.txt                             # Python package dependencies
├── environment.yml                              # Conda environment definition
├── run_all_benchmarks.py                        # Dynamic CSV-backed verification & summary runner
│
├── src/                                         # Modular Python benchmark & Tier 1 runners
│   ├── battery_model.py                         # 2-RC ECM with Arrhenius, LFP hysteresis & degradation
│   ├── drive_cycles.py                          # Standardized drive profiles (UDDS, US06, FUDS, DST)
│   ├── models_model_based.py                    # EKF, AEKF (Sage-Husa), UKF, DEKF, SMO
│   ├── models_data_driven.py                    # BiLSTM with temporal self-attention
│   ├── models_physics_informed.py               # Shift-invariant PINN-SOC & matched Unconstrained MLP
│   ├── pidkf_hybrid.py                          # Canonical Four-Pillar PIDKF & passivity-projected SyncMLP
│   ├── kacu.py                                  # Opt-in Multi-Cycle Knee-Anchored Capacity Update (PIDKFKACU)
│   ├── kacu_multicycle_tier2.py                 # 12-cycle LFP aging benchmark (25 C & 0 C, 100% -> 78% SOH)
│   ├── kacu_uccs_lfp.py                         # Tier 1 causal sequential UCCS LFP KACU validation (A003/A004)
│   ├── export_c_weights.py                      # Exports Seed-42 C weights, checks float32 parity, table8 CSV
│   ├── pack_model.py                            # 8S series pack SOP & weakest-cell inconsistency benchmark
│   ├── eis_analyzer.py                          # Randles-CPE+L fitting on real NASA B0006 EIS spectra
│   ├── benchmark_engine.py                      # Automated zero-leakage multi-phase evaluation engine
│   ├── nasa_data.py                             # NASA Ames PCoE loader & EIS spectrum parser
│   ├── real_experiments.py                      # Tier 1 XJTU Batch-5 & NASA PCoE experiment runner
│   ├── uccs_lfp_tier1.py                        # Tier 1 UCCS commercial A123 ANR26650M1-B LFP runner
│   ├── pub_style.py                             # Publication plotting styles & dual PDF/PNG exporter
│   ├── run_experiment.py                        # Phases 1-5 orchestrator
│   ├── run_advanced_benchmarks.py               # Phases 6, 7 & 10 orchestrator
│   ├── generate_applied_energy_schematics.py    # Vector architectural & observability schematics
│   ├── generate_etransportation_fig15.py        # Tier 1 cross-chemistry & 8S pack SOP synthesis figure
│   └── upgrade_etransportation_figures.py       # High-resolution vector/PNG benchmark plotting suite
│
├── embedded_c/                                  # Static zero-heap ANSI-C99 reference kernels
│   ├── README.md                                # Analytical ARMv7E-M resource audit basis
│   ├── ekf.h / ekf.c                            # 3-state EKF with stabilized Joseph form
│   ├── dekf.h / dekf.c                          # Dual EKF with total derivative & rest gating
│   └── pidkf.h / pidkf.c / pidkf_weights.h      # Canonical Four-Pillar PIDKF + exported float32 weights
│
├── data/                                        # Arbin format utilities & synthetic sample trajectory
│   ├── dataset_loader.py                        # Generic parser & synthetic CALCE-format quickstart CSV
│   └── calce_sample_udds_25c.csv                # Synthetic UDDS compatibility test file
│
└── results/                                     # Verified CSVs, pure-vector PDFs & 600-DPI PNGs
    ├── table1_dynamic_udds.csv ... table9_pidkf_ablation.csv
    ├── tier1_xjtu_random_walk.csv, tier1_nasa_thermal_aging.csv, tier1_uccs_lfp_ev.csv
    ├── eis_nasa_b0006_fit.csv, pack_sop_safety_summary.csv, kacu_tier2_multicycle.csv, kacu_uccs_lfp.csv
    └── fig1.pdf/.png ... fig17.pdf/.png
```

---

## 🚀 Reproducibility Commands

```bash
# 1. Verify all 17 synced figures & summarize all 17 verified CSV tables:
python -u run_all_benchmarks.py

# 2. Re-run Tier 1 XJTU Batch-5, NASA PCoE, & UCCS A123 LFP laboratory experiments:
python -u src/real_experiments.py
python -u src/uccs_lfp_tier1.py

# 3. Re-run Phases 1-7 & 10 Tier 2 co-simulations (5-seed Mean+/-SD):
python -u src/run_experiment.py
python -u src/run_advanced_benchmarks.py

# 4. Export Seed-42 weights to embedded_c/pidkf_weights.h, verify C99 float32 parity & table8 CSV:
python -u src/export_c_weights.py

# 5. Re-run NASA B0006 EIS Randles-CPE+L fit & 8S series pack SOP benchmark:
python -u src/eis_analyzer.py
# 6. Re-run optional Multi-Cycle KACU LFP validation (Tier 1 UCCS & Tier 2 12-cycle fade):
python -u src/kacu_uccs_lfp.py
python -u src/kacu_multicycle_tier2.py
```

---

## 📊 Summary Benchmark Results

### Table 1: Nominal & Thermal UDDS Benchmark ($100\%$ SOH, Tier 2 NMC Plant, 5-Seed Mean$\pm$SD)

| Algorithm | $25^\circ\text{C}$ RMSE (%) | $25^\circ\text{C}$ MAE (%) | $25^\circ\text{C}$ MaxE (%) | $0^\circ\text{C}$ RMSE (%) | $45^\circ\text{C}$ RMSE (%) | M4F Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EKF** | 0.067 | 0.049 | 0.556 | 9.566 | 1.467 | $3.69\;\mu\mathrm{s}$ |
| **AEKF** | 0.161 | 0.130 | 0.432 | 8.455 | 1.623 | $4.82\;\mu\mathrm{s}$ |
| **UKF** | 0.069 | 0.055 | 0.572 | 9.673 | 1.454 | $12.98\;\mu\mathrm{s}$ |
| **DEKF** | 0.073 | 0.052 | 0.531 | 3.806 | 1.034 | $8.39\;\mu\mathrm{s}$ |
| **SMO** | 1.222 | 0.975 | 4.527 | 10.258 | 3.402 | **$1.55\;\mu\mathrm{s}$** |
| **BiLSTM-Attn** | $4.250\pm0.653$ | 3.595 | 9.632 | $7.360\pm5.435$ | $6.158\pm1.227$ | $16,964.29\;\mu\mathrm{s}$ |
| **PINN-SOC** | $3.625\pm0.851$ | 3.098 | 8.744 | $8.402\pm4.749$ | $6.853\pm2.281$ | $140.48\;\mu\mathrm{s}$ |
| **MLP (Unconstrained)** | $3.201\pm0.518$ | 2.649 | 8.625 | $5.972\pm1.670$ | $4.489\pm0.982$ | --- |
| **PIDKF (Proposed)** | **$0.046\pm0.000$** | **0.036** | **0.255** | **$0.647\pm0.078$** | **$0.133\pm0.024$** | **$21.90\;\mu\mathrm{s}$** |

### Table 2: Progressive Capacity Fade ($100\% \to 80\%$ SOH, Tier 2 Unseen UDDS)

| Algorithm | SOH 100% | SOH 95% | SOH 90% | SOH 85% | SOH 80% | Aging Sens. Factor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EKF** | 0.067% | 0.701% | 1.534% | 2.578% | 3.745% | +5489.6% (**55.9x surge**) |
| **AEKF** | 0.161% | 0.760% | 1.963% | 3.847% | 6.020% | +3639.1% |
| **UKF** | 0.069% | 0.712% | 1.555% | 2.609% | 3.772% | +5366.7% |
| **DEKF** | 0.073% | 0.503% | 1.012% | 1.576% | 2.073% | +2739.7% |
| **SMO** | 1.222% | 2.046% | 3.315% | 4.575% | 5.805% | +375.0% |
| **BiLSTM-Attn** | 4.250% | 4.185% | 4.152% | 4.150% | $4.193\pm0.558\%$ | -1.3% |
| **PINN-SOC** | 3.625% | 3.800% | 4.102% | 4.508% | $5.026\pm0.766\%$ | +38.6% |
| **MLP (Unconstrained)** | 3.201% | 3.247% | 3.418% | 3.707% | $4.118\pm0.257\%$ | +28.6% |
| **PIDKF (Proposed)** | **0.046%** | **0.244%** | **0.444%** | **0.577%** | **$0.682\pm0.086\%$** | **+1382.6% (Sub-0.7%)** |

---

## 🛠️ Embedded C Compilation Syntax Check

The reference kernels in `embedded_c/` use pure zero-heap ANSI-C99 (`ekf.c`, `dekf.c`, `pidkf.c`) plus exported neural weights in `pidkf_weights.h`, compilable directly with any standard ARM Cortex-M4F toolchain:

```bash
cd embedded_c
arm-none-eabi-gcc -std=c99 -c -O3 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard ekf.c -o ekf.o
arm-none-eabi-gcc -std=c99 -c -O3 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard dekf.c -o dekf.o
arm-none-eabi-gcc -std=c99 -c -O3 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard pidkf.c -o pidkf.o -lm
```

*(Note: Hardware `DWT->CYCCNT` timer capture on physical STM32 silicon is left for future HIL validation; `results/table8_embedded_profiling.csv` cycle counts and latencies reflect analytical instruction-level ARMv7E-M operation accounting.)*

---

## 📄 Citation

```bibtex
@article{Le2026PIDKF,
  author  = {Le, Huy Hoang and Nguyen, Kim-Anh},
  title   = {Four-Pillar Physics-Informed Dual Kalman Filtering for Multi-Chemistry Lithium-Ion Battery State-of-Charge Estimation Across Aging and Sub-Zero Regimes},
  journal = {Applied Energy},
  year    = {2026},
  url     = {https://github.com/HuyHoangLe0201/SOC-Observer-PINN-Benchmark},
  note    = {Submitted}
}
```

---

## ⚖️ License & Contact

Distributed under the **MIT License**. See `LICENSE` for details.
- **Huy Hoang Le** - R&D Department, PowerMore Ltd., Vietnam (`hoang.le@powermore.vn`)
- **Kim-Anh Nguyen, Ph.D.** *(Corresponding Author)* - Faculty of Electrical Engineering, University of Science and Technology, The University of Danang, Vietnam (`nkanh@dut.udn.vn`)
