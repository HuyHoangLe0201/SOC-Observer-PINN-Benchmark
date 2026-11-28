# Bare-Metal ANSI-C99 Reference Implementations for Embedded BMS

This directory provides static-memory, dynamic-allocation-free ANSI-C99 reference kernels for state-of-charge estimation on 32-bit FPU microcontrollers (ARMv7E-M Cortex-M4F / Cortex-M7):

- **EKF** (`ekf.h`, `ekf.c`): 3-state Extended Kalman Filter with stabilized Joseph covariance update.
- **DEKF** (`dekf.h`, `dekf.c`): Dual EKF with Plett (2004) recurrent total-derivative sensitivity (`dx_dtheta`), immutable nominal capacity anchor `Q_init`, and rest-period innovation gating (`|I| < 10 mA`).
- **Four-Pillar PIDKF** (`pidkf.h`, `pidkf.c`, `pidkf_weights.h`): Canonical Four-Pillar Physics-Informed Dual Kalman Filter coupling online scale & Faradaic capacity tracking with Batch-A Arrhenius priors, Empirical-Bayes startup shock + conservative Secant OCV linearization, symmetric `[19 °C, 31 °C]` regime-gated `[6 -> 16 -> 8 -> 1]` erf-GELU MLP (257 `float32` parameters = 1,028 B), and analytical Clarke subgradient Jacobian (`jac_lam = 0.5f`) in `C_x` while anchoring `C_theta` to physical `C_{x,phys}`.

---

## 1. Analytical Resource & Instruction-Level Profiling Basis

- **Target ISA:** ARMv7E-M (STM32F407VG Cortex-M4F @ 168 MHz with FPv4-SP-D16 single-precision hardware FPU; projected Cortex-M7 @ 480 MHz via 1.45x dual-issue IPC scaling).
- **Methodology:** Static RAM and Flash figures are computed directly from C `struct` field sizes (`sizeof(PIDKF_Handle_t)` + stack frames + LUTs) and exact `float32` weight arrays (`pidkf_weights.h`, PINN-SOC 6,690 params, BiLSTM-Attn 13,698 params). Arithmetic FLOPs/step and ARMv7E-M cycle estimates count exact FPv4-SP-D16 MAC (`VMLA`), multiply/add, hardware `VDIV`/`VSQRT`, and `expf`/`erff`/`tanhf` calls.

---

## 2. Reproducing Exported Weights, Parity Verification & Analytical Profiling

Run from the repository root:

```bash
python -u src/export_c_weights.py
```

This script trains the Seed-42 closed-loop `SyncMLP` compensator, exports `embedded_c/pidkf_weights.h`, verifies both single-step `ForwardGrad` and 3,600-step closed-loop Python-vs-C `float32` trajectory parity across nominal, cold, aged, and `-40%` startup shock regimes, and outputs `results/table8_embedded_profiling.csv`.
