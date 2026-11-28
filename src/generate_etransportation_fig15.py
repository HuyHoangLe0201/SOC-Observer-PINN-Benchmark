"""
eTransportation Synthesis Figure 15 Generator
Produces fig15.{pdf,png} strictly for results/, manuscript/, and submission_etransportation/:
  (a) Triple-Chemistry Zero-Leakage Tier 1 Cycler RMSE Heatmap (%) across XJTU NMC532,
      NASA LiCoO2, and UCCS Commercial A123 ANR26650M1-B LFP cells.
  (b) Vehicle-Level 8S EV Pack Peak Discharge SOP (V_min = 2.80 V) & Actual Weakest-Cell
      Pulse Voltage Trajectories in Deep Discharge (40-60 min), demonstrating how Lumped
      +76.6% SOP over-prediction plunges Cell #4 below the 2.50 V Cu-dissolution hazard limit.
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import PALETTE, apply_pub_style, style_legend
from pack_model import SeriesBatteryPack
from battery_model import BatteryCellNMC
from drive_cycles import DriveCycles
from models_model_based import DualExtendedKalmanFilter, ExtendedKalmanFilter
from pidkf_hybrid import PhysicsInformedDualKalmanFilter, train_residual_compensator


def _parse_val(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s or s.startswith("--"):
        return np.nan
    return float(s.split(" +/- ")[0])


def compute_8s_pack_sop_trace():
    """Reproduce Phase 9 8S pack trajectory & compute step-by-step V_min = 2.80 V discharge SOP."""
    pack = SeriesBatteryPack(num_cells=8, dt=1.0, random_seed=105)
    current_profile = DriveCycles.generate_udds(duration_sec=3600, dt=1.0) + 0.35
    n_steps = len(current_profile)

    cell_v_true = np.zeros((n_steps, 8))
    cell_s_true = np.zeros((n_steps, 8))
    cell_t_true = np.zeros((n_steps, 8))
    cell_u12_true = np.zeros((n_steps, 8))
    cell_r0_true = np.zeros((n_steps, 8))
    v_pack_true = np.zeros(n_steps)

    for k in range(n_steps):
        vp, cv, cs, ct = pack.step(current_profile[k])
        v_pack_true[k] = vp
        cell_v_true[k] = cv
        cell_s_true[k] = cs
        cell_t_true[k] = ct
        for i, c in enumerate(pack.cells):
            cell_u12_true[k, i] = c.up1 + c.up2
            cell_r0_true[k, i] = c.r0

    rng = np.random.default_rng(99)
    i_sensed = current_profile + rng.normal(0.0, 0.015, n_steps)
    v_pack_noisy = v_pack_true + rng.normal(0.0, 0.025, n_steps)
    cell_v_noisy = cell_v_true + rng.normal(0.0, 0.005, (n_steps, 8))

    macro_cell = BatteryCellNMC(nominal_capacity_ah=2.00, soh=1.0, temperature_c=25.0, dt=1.0)
    ekf_lumped = ExtendedKalmanFilter(macro_cell)
    ekf_lumped.reset(initial_soc=float(np.mean(cell_s_true[0])))

    c_d = BatteryCellNMC(nominal_capacity_ah=2.00, soh=1.0, temperature_c=25.0, dt=1.0)
    obs_dekf = DualExtendedKalmanFilter(c_d, p0_theta=np.diag([1e-2, 1e-3]), q_theta=np.diag([1e-6, 1e-6]))
    obs_dekf.reset(initial_soc=float(cell_s_true[0, 3]))

    nn_nmc, _ = train_residual_compensator("NMC", seed=42, epochs=500)
    c_p = BatteryCellNMC(nominal_capacity_ah=2.00, soh=1.0, temperature_c=25.0, dt=1.0)
    obs_p = PhysicsInformedDualKalmanFilter(
        c_p, nn_model=nn_nmc, p0_theta=np.diag([0.5, 1e-3]), q_theta=np.diag([1e-5, 1e-7])
    )
    obs_p.reset(initial_soc=float(cell_s_true[0, 3]), t0_c=25.0)

    v_min = 2.80
    sop_true = np.zeros(n_steps)
    sop_lump = np.zeros(n_steps)
    sop_dekf = np.zeros(n_steps)
    sop_pid = np.zeros(n_steps)
    v_pulse_lump = np.zeros(n_steps)
    v_pulse_dekf = np.zeros(n_steps)
    v_pulse_pid = np.zeros(n_steps)

    c4 = pack.cells[3]
    for k in range(n_steps):
        sl, _, _ = ekf_lumped.step(i_sensed[k], v_pack_noisy[k] / 8.0)
        sd, _, r0d, _ = obs_dekf.step(i_sensed[k], cell_v_noisy[k, 3])
        sp, _, r0p, _ = obs_p.step(i_sensed[k], cell_v_noisy[k, 3], temp_c=float(cell_t_true[k, 3]))

        vocv_t = c4.get_ocv(cell_s_true[k, 3])
        u12_t = cell_u12_true[k, 3]
        r0_t = cell_r0_true[k, 3]
        imax_t = (vocv_t - u12_t - v_min) / r0_t
        sop_true[k] = 8.0 * v_min * imax_t

        u12_l = float(ekf_lumped.x[1, 0] + ekf_lumped.x[2, 0])
        imax_l = (macro_cell.get_ocv(sl) - u12_l - v_min) / macro_cell.r0_base
        sop_lump[k] = 8.0 * v_min * imax_l
        v_pulse_lump[k] = vocv_t - u12_t - imax_l * r0_t

        u12_d = float(obs_dekf.x[1, 0] + obs_dekf.x[2, 0])
        imax_d = (c_d.get_ocv(sd) - u12_d - v_min) / r0d
        sop_dekf[k] = 8.0 * v_min * imax_d
        v_pulse_dekf[k] = vocv_t - u12_t - imax_d * r0_t

        u12_p = float(obs_p.dekf.x[1, 0] + obs_p.dekf.x[2, 0])
        imax_p = (c_p.get_ocv(sp) - u12_p - v_min) / r0p
        sop_pid[k] = 8.0 * v_min * imax_p
        v_pulse_pid[k] = vocv_t - u12_t - imax_p * r0_t

    return {
        "t_min": np.arange(n_steps) / 60.0,
        "sop_true": sop_true,
        "sop_lump": sop_lump,
        "sop_dekf": sop_dekf,
        "sop_pid": sop_pid,
        "v_pulse_lump": v_pulse_lump,
        "v_pulse_dekf": v_pulse_dekf,
        "v_pulse_pid": v_pulse_pid,
    }


def generate_fig15():
    apply_pub_style()
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results_dir = os.path.join(ws_root, "results")

    df_xjtu = pd.read_csv(os.path.join(results_dir, "tier1_xjtu_random_walk.csv")).set_index("Test Cell & Condition")
    df_nasa = pd.read_csv(os.path.join(results_dir, "tier1_nasa_thermal_aging.csv")).set_index("NASA Cell & Condition")
    df_lfp = pd.read_csv(os.path.join(results_dir, "tier1_uccs_lfp_ev.csv")).set_index("Test Cell & Schedule")

    # Assemble 12 Tier 1 rows across NMC532, LiCoO2, and LFP + Row 13 Geometric Mean Summary
    specs = [
        ("XJTU RW-3 Fresh (NMC532)", df_xjtu.loc["XJTU RW_3 Fresh (~100% SOH)"], "xjtu"),
        ("XJTU RW-3 Aged 86% (NMC532)", df_xjtu.loc["XJTU RW_3 Aged (~86% SOH)"], "xjtu"),
        ("XJTU RW-4 Aged 87% (NMC532)", df_xjtu.loc["XJTU RW_4 Aged (~87% SOH)"], "xjtu"),
        ("NASA B0007 Fresh 24 °C (LCO)", df_nasa.loc["NASA B0007 (24C Fresh 2A)"], "nasa"),
        ("NASA B0007 Aged 81% (LCO)", df_nasa.loc["NASA B0007 (24C Aged 81% 2A)"], "nasa"),
        ("NASA B0055 4 °C Cold (LCO)", df_nasa.loc["NASA B0055 (4C Cold 2A)"], "nasa"),
        ("UCCS A002 12C UDDS (LFP)", df_lfp.loc["A002 UDDS (25C, 12C Regen)"], "lfp"),
        ("UCCS A004 FSAE Race (LFP)", df_lfp.loc["A004 FSAE (25C, Unseen Race)"], "lfp"),
        ("UCCS A004 HwyCol (LFP)", df_lfp.loc["A004 HwyCol (25C, Unseen Cell)"], "lfp"),
        ("UCCS A002 +35 °C Hot (LFP)", df_lfp.loc["A002 Dynamic (+35C, Unseen Hot)"], "lfp"),
        ("UCCS A002 +15 °C Cool (LFP)", df_lfp.loc["A002 Dynamic (+15C, Unseen Cool)"], "lfp"),
        ("UCCS A002 −15 °C Freeze (LFP)", df_lfp.loc["A002 Dynamic (-15C, Freeze)"], "lfp"),
    ]

    row_labels = [s[0] for s in specs] + ["Geo. Mean RMSE (All Tier 1)"]
    col_labels = ["EKF*", "AEKF", "DEKF", "SMO", "BiLSTM", "PINN", "PIDKF"]
    mat = np.full((len(specs) + 1, len(col_labels)), np.nan)

    for i, (_, r, kind) in enumerate(specs):
        if kind == "xjtu":
            mat[i] = [
                _parse_val(r["EKF RMSE (%)"]),
                _parse_val(r["AEKF RMSE (%)"]),
                _parse_val(r["DEKF RMSE (%)"]),
                _parse_val(r["SMO RMSE (%)"]),
                _parse_val(r["BiLSTM RMSE (%)"]),
                _parse_val(r["PINN-SOC RMSE (%)"]),
                _parse_val(r["PIDKF RMSE (%)"]),
            ]
        elif kind == "nasa":
            mat[i] = [
                _parse_val(r["EKF RMSE (%)"]),
                _parse_val(r["AEKF RMSE (%)"]),
                _parse_val(r["DEKF RMSE (%)"]),
                _parse_val(r["SMO RMSE (%)"]),
                np.nan,
                np.nan,
                _parse_val(r["PIDKF RMSE (%)"]),
            ]
        else:
            mat[i] = [
                _parse_val(r["EKF (4-St. Hyst.) (%)"]),
                _parse_val(r["AEKF (%)"]),
                _parse_val(r["DEKF (%)"]),
                _parse_val(r["SMO (%)"]),
                _parse_val(r["BiLSTM-Attn (%)"]),
                _parse_val(r["PINN-SOC (%)"]),
                _parse_val(r["PIDKF RMSE (%)"]),
            ]

    for j in range(len(col_labels)):
        mat[-1, j] = float(np.exp(np.nanmean(np.log(mat[:-1, j]))))

    sop_data = compute_8s_pack_sop_trace()

    fig = plt.figure(figsize=(12.6, 6.4))
    gs_outer = gridspec.GridSpec(1, 2, width_ratios=[1.34, 1.0], wspace=0.23)

    # Panel (a): 7-Estimator x 13-Row Triple-Chemistry Tier 1 RMSE Heatmap
    ax_hm = fig.add_subplot(gs_outer[0, 0])
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#E2E8F0")
    norm = LogNorm(vmin=0.35, vmax=38.0)
    im = ax_hm.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

    for i in range(mat.shape[0]):
        row_vals = mat[i]
        best_j = int(np.nanargmin(row_vals))
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                ax_hm.text(j, i, "N/A", ha="center", va="center", fontsize=7.0, color="#475569", fontweight="bold")
                continue
            rgba = cmap(norm(val))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_col = "white" if lum < 0.48 else "#0F172A"
            is_win = (j == best_j)
            suffix = "†" if (i == len(specs) and j in (4, 5)) else ""
            ax_hm.text(
                j, i, f"{val:.2f}{suffix}",
                ha="center", va="center", fontsize=7.6 if is_win else 7.3,
                color=txt_col, fontweight="bold" if is_win else "normal", zorder=5,
            )
            if is_win:
                ax_hm.add_patch(
                    Rectangle((j - 0.45, i - 0.43), 0.90, 0.86, fill=False, edgecolor="#F59E0B", lw=1.75, zorder=6)
                )

    # Crisp white tile separators + dark chemistry group dividers + double rule before Geo Mean
    ax_hm.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax_hm.grid(which="minor", color="white", linestyle="-", linewidth=1.55, zorder=3)
    ax_hm.tick_params(which="minor", length=0)
    ax_hm.grid(which="major", visible=False)

    ax_hm.axhline(2.5, color="#0F172A", lw=1.7, zorder=4)
    ax_hm.axhline(5.5, color="#0F172A", lw=1.7, zorder=4)
    ax_hm.axhline(11.5, color="#0F172A", lw=2.3, zorder=4)
    ax_hm.axvline(5.5, color="#0F766E", ls="--", lw=1.2, zorder=4)

    ax_hm.set_xticks(np.arange(len(col_labels)))
    ax_hm.set_xticklabels(col_labels, fontsize=8.3, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(row_labels)))
    ax_hm.set_yticklabels(row_labels, fontsize=7.8, fontweight="bold")
    ax_hm.tick_params(top=False, right=False, length=2.5)
    ax_hm.set_title("(a) Triple-Chemistry Tier 1 Cycler RMSE Heatmap (%)", loc="left", fontweight="bold", fontsize=9.8)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.040, pad=0.025)
    cbar.set_label("SOC RMSE (%, log scale)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.5)

    # Panel (b) & (c): Stacked 8S EV Pack Peak SOP & Weakest-Cell #4 Safety (t = 40..60 min)
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0, 1], hspace=0.25)
    ax_sop = fig.add_subplot(gs_b[0, 0])
    ax_v = fig.add_subplot(gs_b[1, 0], sharex=ax_sop)

    t_m = sop_data["t_min"]
    mask = t_m >= 40.0
    tw = t_m[mask]

    err_lump_pct = (sop_data["sop_lump"][-1] / sop_data["sop_true"][-1] - 1.0) * 100.0
    err_dekf_pct = (sop_data["sop_dekf"][-1] / sop_data["sop_true"][-1] - 1.0) * 100.0
    err_pid_pct = (sop_data["sop_pid"][-1] / sop_data["sop_true"][-1] - 1.0) * 100.0

    ax_sop.fill_between(
        tw, sop_data["sop_true"][mask], sop_data["sop_lump"][mask],
        color="#FCA5A5", alpha=0.25, hatch="///", edgecolor="#EF4444", lw=0.0,
        label=f"SOP Over-Pred. ({err_lump_pct:+.1f}%)", zorder=1,
    )
    ax_sop.plot(tw, sop_data["sop_true"][mask], color="#111827", lw=1.85, label="True 8S Pack SOP", zorder=3)
    ax_sop.plot(tw, sop_data["sop_lump"][mask], color=PALETTE["EKF"], ls="--", lw=1.65, label=f"Lumped EKF ({err_lump_pct:+.1f}% End)", zorder=4)
    ax_sop.plot(tw, sop_data["sop_dekf"][mask], color=PALETTE["DEKF"], ls="-.", lw=1.45, label=f"Dist. DEKF ({err_dekf_pct:+.1f}% End)", zorder=4)
    ax_sop.plot(tw, sop_data["sop_pid"][mask], color=PALETTE["PIDKF"], lw=1.85, label=f"Dist. PIDKF ({err_pid_pct:+.1f}% End)", zorder=5)

    for arr, col in [
        (sop_data["sop_true"], "#111827"),
        (sop_data["sop_lump"], PALETTE["EKF"]),
        (sop_data["sop_pid"], PALETTE["PIDKF"]),
    ]:
        ax_sop.plot(tw[-1], arr[-1], "o", color=col, ms=4.2, zorder=6)

    ax_sop.set_ylabel("8S Discharge SOP (W)", fontsize=8.8)
    ax_sop.set_title(r"(b) 8S EV Pack Peak Discharge SOP ($V_{\min}=2.80\;\mathrm{V}$)", loc="left", fontweight="bold", fontsize=9.8)
    ax_sop.grid(True)
    ax_sop.set_ylim(205.0, 915.0)
    plt.setp(ax_sop.get_xticklabels(), visible=False)
    style_legend(ax_sop.legend(loc="upper left", ncol=2, fontsize=6.25, columnspacing=0.75, handlelength=1.4))

    ax_sop.annotate(
        f"Lumped: {sop_data['sop_lump'][-1]:.1f} W\nvs. {sop_data['sop_true'][-1]:.1f} W True",
        xy=(tw[-1], sop_data["sop_lump"][-1]),
        xytext=(52.0, 635.0),
        arrowprops=dict(arrowstyle="->", color=PALETTE["EKF"], lw=1.0),
        fontsize=6.7, fontweight="bold", color=PALETTE["EKF"], ha="center",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=PALETTE["EKF"], lw=0.65, alpha=0.96), zorder=7,
    )

    ax_v.axhspan(2.50, 2.80, color="#ECFDF5", alpha=0.72, label="Dynamic Buffer (2.50–2.80 V)", zorder=0)
    ax_v.axhspan(1.90, 2.50, color="#FEE2E2", alpha=0.82, label="Cu Dissolution (<2.50 V)", zorder=0)
    ax_v.axhline(2.50, color="#DC2626", ls="-.", lw=1.15, zorder=2)
    ax_v.axhline(2.80, color="#475569", ls=":", lw=1.05, zorder=2)
    ax_v.plot(tw, sop_data["v_pulse_lump"][mask], color=PALETTE["EKF"], ls="--", lw=1.65, label="Lumped Dispatch", zorder=4)
    ax_v.plot(tw, sop_data["v_pulse_dekf"][mask], color=PALETTE["DEKF"], ls="-.", lw=1.45, label="Dist. DEKF Pulse V", zorder=4)
    ax_v.plot(tw, sop_data["v_pulse_pid"][mask], color=PALETTE["PIDKF"], lw=1.85, label="Dist. PIDKF Pulse V", zorder=5)

    for arr, col in [
        (sop_data["v_pulse_lump"], PALETTE["EKF"]),
        (sop_data["v_pulse_dekf"], PALETTE["DEKF"]),
        (sop_data["v_pulse_pid"], PALETTE["PIDKF"]),
    ]:
        ax_v.plot(tw[-1], arr[-1], "o", color=col, ms=4.2, zorder=6)

    ax_v.set_xlabel("Drive Time (minutes)", fontsize=8.8)
    ax_v.set_ylabel("Cell #4 Pulse V (V)", fontsize=8.8)
    ax_v.set_title("(c) Weakest-Cell #4 Terminal Voltage Under SOP Dispatch", loc="left", fontweight="bold", fontsize=9.8)
    ax_v.set_xlim(40.0, 60.0)
    ax_v.set_ylim(1.94, 3.04)
    ax_v.grid(True)
    style_legend(ax_v.legend(loc="lower left", fontsize=6.15, ncol=2, columnspacing=0.65, handlelength=1.4))

    ax_v.annotate(
        f"Plunges to {sop_data['v_pulse_lump'][-1]:.3f} V\n(Cu Dissolution Risk)",
        xy=(tw[-1], sop_data["v_pulse_lump"][-1]),
        xytext=(53.0, 2.40),
        arrowprops=dict(arrowstyle="->", color=PALETTE["EKF"], lw=1.0),
        fontsize=6.6, fontweight="bold", color=PALETTE["EKF"], ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["EKF"], lw=0.65, alpha=0.96), zorder=7,
    )
    ax_v.annotate(
        f"Safe: {sop_data['v_pulse_pid'][-1]:.3f} V > 2.50 V",
        xy=(tw[-1], sop_data["v_pulse_pid"][-1]),
        xytext=(46.8, 2.585),
        arrowprops=dict(arrowstyle="->", color=PALETTE["PIDKF"], lw=1.0),
        fontsize=6.5, fontweight="bold", color=PALETTE["PIDKF"], ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["PIDKF"], lw=0.65, alpha=0.96), zorder=7,
    )

    out_targets = [
        (results_dir, "fig15"),
        (os.path.join(ws_root, "manuscript"), "fig15"),
        (os.path.join(ws_root, "submission_etransportation"), "fig16"),
    ]
    first_png, first_pdf = None, None
    for idx, (d, stem) in enumerate(out_targets):
        os.makedirs(d, exist_ok=True)
        p_png = os.path.join(d, f"{stem}.png")
        p_pdf = os.path.join(d, f"{stem}.pdf")
        if idx == 0:
            fig.savefig(p_png, dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
            fig.savefig(p_pdf, bbox_inches="tight", pad_inches=0.05, facecolor="white")
            first_png, first_pdf = p_png, p_pdf
        else:
            shutil.copy2(first_png, p_png)
            shutil.copy2(first_pdf, p_pdf)
    plt.close(fig)
    print(f"[Saved] {first_pdf} & {first_png} (synced to manuscript/fig15 and submission_etransportation/fig16)")


if __name__ == "__main__":
    generate_fig15()
