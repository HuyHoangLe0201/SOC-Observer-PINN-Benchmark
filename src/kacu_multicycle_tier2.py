"""
Tier-2 Multi-Cycle Progressive Aging Benchmark for KACU-PIDKF (BatteryCellLFP, 25 C & 0 C).

Simulates 12 consecutive full cycles (UDDS-repeated discharge to ~5% SOC + CC-CV C/2 charge
to 3.60 V) with linear SOH fade 100% -> 78%, comparing:
  1. EKF (4-State Hysteresis)
  2. DEKF (4-State Hysteresis, carried across cycles)
  3. PIDKF (Reset theta per cycle — matches paper single-cycle protocol)
  4. PIDKF + Carry (carried theta, no KACU)
  5. PIDKF + KACU + Carry (carried theta + causal knee-anchored capacity update)

Outputs:
  - results/kacu_tier2_multicycle.csv
  - results/kacu_tier2_multicycle.pdf / .png
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from battery_model import BatteryCellLFP
from drive_cycles import DriveCycles
from models_model_based import ExtendedKalmanFilter, DualExtendedKalmanFilter
from pidkf_hybrid import PhysicsInformedDualKalmanFilter, calibrate_tier2_arrhenius, extract_fast_mlp_with_grad, train_residual_compensator
from kacu import PIDKFKACU
from pub_style import PALETTE, apply_pub_style, style_legend


def simulate_multicycle_lfp(temp_c=25.0, n_cycles=12, seed=42):
    """Simulate n_cycles consecutive UDDS discharge + CC-CV charge cycles with 100%->78% fade."""
    rng = np.random.default_rng(seed)
    base_udds = DriveCycles.generate_udds(duration_sec=1370, dt=1.0)
    udds_scaled = np.maximum(base_udds, -1.5)  # peak regen capped at safe LFP rate
    # Fast dynamic net-discharge (~2.2 Ah in ~3200 steps) + 1C CC-CV charge
    dis_unit = udds_scaled + 1.50

    soh_list = np.linspace(1.00, 0.78, n_cycles)
    cycles = []

    soc_carry = 1.0
    up1_carry, up2_carry, vh_carry = 0.0, 0.0, 0.0

    for cyc_idx, soh in enumerate(soh_list, 1):
        plant = BatteryCellLFP(nominal_capacity_ah=2.30, soh=float(soh), temperature_c=float(temp_c), dt=1.0)
        plant.reset_state(initial_soc=soc_carry)
        plant.up1, plant.up2, plant.v_hyst = up1_carry, up2_carry, vh_carry

        ik_c, vk_c, zk_c, tk_c = [], [], [], []
        # 1. Dynamic discharge down to SOC <= 0.03 or V_t <= 2.30 V
        step_i = 0
        while plant.soc > 0.03 and len(ik_c) < 12000:
            cur = float(dis_unit[step_i % len(dis_unit)])
            vt, zt = plant.step(cur)
            ik_c.append(cur)
            vk_c.append(vt)
            zk_c.append(zt)
            tk_c.append(float(temp_c))
            step_i += 1
            if vt <= 2.30 and cur > 0.0:
                break

        # Brief 15s rest
        for _ in range(15):
            vt, zt = plant.step(0.0)
            ik_c.append(0.0); vk_c.append(vt); zk_c.append(zt); tk_c.append(float(temp_c))

        # 2. CC-CV charge at 1C (-2.30 A) to V_max = 3.60 V, CV taper down to |I| <= 0.03 C (0.069 A)
        i_cc = -2.30
        v_max = 3.60
        cv_mode = False
        for _ in range(15000):
            if not cv_mode:
                cur = i_cc
                vt, zt = plant.step(cur)
                if vt >= v_max:
                    cv_mode = True
            else:
                # Solve instantaneous CV current keeping V_t = v_max
                ocv_now = plant.get_ocv(plant.soc)
                cur = -max(0.02, (v_max - (ocv_now - plant.v_hyst - plant.up1 - plant.up2)) / max(plant.r0, 1e-3))
                cur = max(i_cc, min(-0.02, cur))
                vt, zt = plant.step(cur)
                if abs(cur) <= 0.069 and plant.soc >= 0.992:
                    ik_c.append(cur); vk_c.append(vt); zk_c.append(zt); tk_c.append(float(temp_c))
                    break
            ik_c.append(cur); vk_c.append(vt); zk_c.append(zt); tk_c.append(float(temp_c))

        # Brief 10s top rest
        for _ in range(10):
            vt, zt = plant.step(0.0)
            ik_c.append(0.0); vk_c.append(vt); zk_c.append(zt); tk_c.append(float(temp_c))

        ik_arr = np.array(ik_c, dtype=float)
        vk_arr = np.array(vk_c, dtype=float)
        zk_arr = np.array(zk_c, dtype=float)
        tk_arr = np.array(tk_c, dtype=float)

        i_sens = ik_arr + rng.normal(0.0, 0.010, len(ik_arr))
        v_sens = vk_arr + rng.normal(0.0, 0.005, len(vk_arr))

        soc_carry, up1_carry, up2_carry, vh_carry = plant.soc, plant.up1, plant.up2, plant.v_hyst
        cycles.append({
            "cycle": cyc_idx,
            "soh": float(soh),
            "q_true": float(plant.q_actual),
            "i_sensed": i_sens,
            "v_noisy": v_sens,
            "soc_true": zk_arr,
            "temp_c": tk_arr,
        })
    return cycles


def run_tier2_kacu():
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results_dir = os.path.join(ws_root, "results")
    os.makedirs(results_dir, exist_ok=True)

    seeds = [42, 43, 44, 45, 46]
    lfp_nns = [extract_fast_mlp_with_grad(train_residual_compensator("LFP", seed=s)[0], hard_passivity=True) for s in seeds]
    gr_cold, gr_hot, gq = calibrate_tier2_arrhenius("LFP", dt=1.0)

    def mk_pid(nn_fwd=None, use_kacu=False):
        nom = BatteryCellLFP(nominal_capacity_ah=2.30, soh=1.0, temperature_c=25.0, dt=1.0)
        return PIDKFKACU(
            nom,
            nn_fwd=nn_fwd,
            use_kacu=use_kacu,
            gamma_r_cold=gr_cold,
            gamma_r_hot=gr_hot,
            gamma_q=gq,
            t_ref_c=25.0,
            stoich_cold_lam=0.0,
            cold_thresh_c=14.0,
            hot_thresh_c=34.0,
            p0_z_25=1e-3,
            p0_z_cold=1e-3,
            q_z_25=1e-6,
            q_z_cold=1e-6,
            r_v=1e-3,
            sigma_nn=0.008,
            p0_theta=np.diag([0.5, 5e-3]),
            q_theta=np.diag([1e-5, 2e-7]),
            r_theta=1e-2,
            qz_2p_25=2e-7,
            qz_2p_cold=2.5e-8,
            kappa_2p=2.2,
            k_dep=2.5,
            z_dep=0.05,
            rth_dep_mult=4.0,
            kacu_kwargs={"v_top": 3.55, "v_bot": 2.50, "debounce_k": 5, "min_dz": 0.60},
        )

    rows = []
    for temp_c in (25.0, 0.0):
        cycles = simulate_multicycle_lfp(temp_c=temp_c, n_cycles=12, seed=101 + int(temp_c))
        nom_e = BatteryCellLFP(nominal_capacity_ah=2.30, soh=1.0, temperature_c=25.0, dt=1.0)
        ekf = ExtendedKalmanFilter(nom_e, use_hysteresis=True)
        dekf = DualExtendedKalmanFilter(nom_e, use_hysteresis=True, p0_theta=np.diag([1e-3, 1e-2]), q_theta=np.diag([1e-7, 1e-6]))
        ekf.reset(cycles[0]["soc_true"][0])
        dekf.reset(cycles[0]["soc_true"][0])

        # PIDKF (reset per cycle), PIDKF+Carry, PIDKF+KACU+Carry across 5 seeds
        pid_rst = [mk_pid(nn, use_kacu=False) for nn in lfp_nns]
        pid_cry = [mk_pid(nn, use_kacu=False) for nn in lfp_nns]
        pid_kac = [mk_pid(nn, use_kacu=True) for nn in lfp_nns]
        for o in pid_cry + pid_kac:
            o.reset(cycles[0]["soc_true"][0], t0_c=float(cycles[0]["temp_c"][0]))

        for c in cycles:
            t_cyc = time.time()
            ik, vk, zk, tk = c["i_sensed"], c["v_noisy"], c["soc_true"], c["temp_c"]
            n = len(ik)

            # EKF & DEKF carry continuously across the 12 cycles
            z_ekf = np.array([ekf.step(ik[k], vk[k])[0] for k in range(n)])
            z_dekf = np.array([dekf.step(ik[k], vk[k])[0] for k in range(n)])
            q_dekf = float(1.0 / dekf.theta[1, 0])

            # PIDKF Reset: fresh reset each cycle (paper single-cycle protocol)
            rm_rst, q_rst = [], []
            for o in pid_rst:
                o.reset(zk[0], t0_c=float(tk[0]), keep_theta=False)
                zp = np.array([o.step(ik[k], vk[k], float(tk[k]))[0] for k in range(n)])
                rm_rst.append(float(np.sqrt(np.mean(((zp - zk) * 100.0) ** 2))))
                q_rst.append(o.q_est)

            # PIDKF Carry & PIDKF+KACU+Carry: preserve state/parameters continuously across cycles
            rm_cry, q_cry = [], []
            for o in pid_cry:
                zp = np.array([o.step(ik[k], vk[k], float(tk[k]))[0] for k in range(n)])
                rm_cry.append(float(np.sqrt(np.mean(((zp - zk) * 100.0) ** 2))))
                q_cry.append(o.q_est)

            rm_kac, q_kac = [], []
            for o in pid_kac:
                zp = np.array([o.step(ik[k], vk[k], float(tk[k]))[0] for k in range(n)])
                rm_kac.append(float(np.sqrt(np.mean(((zp - zk) * 100.0) ** 2))))
                q_kac.append(o.q_est)

            for m_name, rms_l, q_l in [
                ("EKF (4-St.)", [float(np.sqrt(np.mean(((z_ekf - zk) * 100.0) ** 2)))], [2.300]),
                ("DEKF (4-St. Carry)", [float(np.sqrt(np.mean(((z_dekf - zk) * 100.0) ** 2)))], [q_dekf]),
                ("PIDKF (Reset)", rm_rst, q_rst),
                ("PIDKF+Carry", rm_cry, q_cry),
                ("PIDKF+KACU+Carry", rm_kac, q_kac),
            ]:
                rows.append({
                    "Temp (C)": int(temp_c),
                    "Cycle": c["cycle"],
                    "SOH (%)": round(c["soh"] * 100.0, 1),
                    "True_Q (Ah)": round(c["q_true"], 3),
                    "Method": m_name,
                    "RMSE Mean (%)": round(float(np.mean(rms_l)), 3),
                    "RMSE SD (%)": round(float(np.std(rms_l)), 3),
                    "Q_est_end (Ah)": round(float(np.mean(q_l)), 3),
                })
            print(
                f"  [T={int(temp_c):2d}C] Cycle {c['cycle']:2d}/12 (SOH={c['soh']*100:.0f}%, n={n}s, {time.time()-t_cyc:.1f}s): "
                f"Reset={np.mean(rm_rst):.3f}% | Carry={np.mean(rm_cry):.3f}% | KACU={np.mean(rm_kac):.3f}% (Q_hat={np.mean(q_kac):.3f}/{c['q_true']:.3f})",
                flush=True,
            )

    df = pd.DataFrame(rows)
    csv_p = os.path.join(results_dir, "kacu_tier2_multicycle.csv")
    df.to_csv(csv_p, index=False)
    print(f"Saved {csv_p}")
    print(df[df["Temp (C)"] == 25].pivot(index="Cycle", columns="Method", values="RMSE Mean (%)").round(3).to_string())
    print("\n--- 0 C Multi-Cycle RMSE (%) ---")
    print(df[df["Temp (C)"] == 0].pivot(index="Cycle", columns="Method", values="RMSE Mean (%)").round(3).to_string())
    plot_tier2_kacu(df, results_dir)


def plot_tier2_kacu(df, results_dir):
    """Plot Tier-2 Multi-Cycle RMSE & Q_hat progression (25 C & 0 C) cleanly without legend overlap."""
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), gridspec_kw={"hspace": 0.34, "wspace": 0.24})
    styles = {
        "EKF (4-St.)": (PALETTE["EKF"], "--", "s"),
        "DEKF (4-St. Carry)": (PALETTE["DEKF"], "-.", "o"),
        "PIDKF (Reset)": ("#64748B", ":", "^"),
        "PIDKF+Carry": ("#D97706", "-.", "D"),
        "PIDKF+KACU+Carry": (PALETTE["PIDKF"], "-", "*"),
    }
    for col_i, tc in enumerate((25, 0)):
        sub = df[df["Temp (C)"] == tc]
        ax_r, ax_q = axes[0, col_i], axes[1, col_i]
        q_true_arr = sub[sub["Method"] == "PIDKF+KACU+Carry"]["True_Q (Ah)"].values
        cyc_arr = sub[sub["Method"] == "PIDKF+KACU+Carry"]["Cycle"].values

        for m_name, (col, ls, mk) in styles.items():
            sm = sub[sub["Method"] == m_name]
            ax_r.plot(sm["Cycle"], sm["RMSE Mean (%)"], label=m_name, color=col, ls=ls, marker=mk, lw=2.2 if "KACU" in m_name else 1.5, ms=7 if "KACU" in m_name else 4.8)
            if m_name != "EKF (4-St.)":
                ax_q.plot(sm["Cycle"], sm["Q_est_end (Ah)"], label=m_name, color=col, ls=ls, marker=mk, lw=2.2 if "KACU" in m_name else 1.5, ms=7 if "KACU" in m_name else 4.8)
        ax_q.plot(cyc_arr, q_true_arr, label="True Usable Capacity", color="#111827", lw=2.0, ls="--", zorder=8)

        ax_r.set_title(f"({chr(97+col_i)}) Tier 2 LFP Multi-Cycle RMSE @ {tc} °C (100% → 78% SOH)", loc="left", fontweight="bold", fontsize=9.6)
        ax_r.set_ylabel("Cycle SOC RMSE (%)")
        ax_r.set_xlabel("Cycle Number")
        ax_r.set_ylim(-0.15, float(sub["RMSE Mean (%)"].max()) * 1.28)
        ax_r.grid(True)
        style_legend(ax_r.legend(loc="upper left", ncol=2, fontsize=6.6, columnspacing=0.8))

        ax_q.set_title(f"({chr(99+col_i)}) Capacity Convergence vs. Fade @ {tc} °C", loc="left", fontweight="bold", fontsize=9.6)
        ax_q.set_ylabel(r"Estimated Capacity $\hat{Q}_{\mathrm{end}}$ (Ah)")
        ax_q.set_xlabel("Cycle Number")
        ax_q.set_ylim(float(sub["Q_est_end (Ah)"].min()) - 0.16, float(q_true_arr.max()) + 0.08)
        ax_q.grid(True)
        style_legend(ax_q.legend(loc="lower left", ncol=2, fontsize=6.5, columnspacing=0.8))

    for ext in ("png", "pdf"):
        fp = os.path.join(results_dir, f"kacu_tier2_multicycle.{ext}")
        fig.savefig(fp, dpi=600 if ext == "png" else None, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print("Saved results/kacu_tier2_multicycle.{png,pdf}")


if __name__ == "__main__":
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results_dir = os.path.join(ws_root, "results")
    if "--plot-only" in sys.argv:
        df_cached = pd.read_csv(os.path.join(results_dir, "kacu_tier2_multicycle.csv"))
        plot_tier2_kacu(df_cached, results_dir)
    else:
        run_tier2_kacu()
