"""
Flagship eTransportation (Elsevier) Visual Suite Upgrade Generator (fig3 through fig13)

Writes upgraded 600-DPI PNG + lossless vector PDF figures STRICTLY into
submission_etransportation/ ONLY, preserving manuscript/, results/, and
submission_journal_of_energy_storage/ (JES) 100% untouched.

Usage:
    python -u src/upgrade_etransportation_figures.py            # all fig3..fig13
    python -u src/upgrade_etransportation_figures.py fig4 fig7   # selective rerun
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pub_style import PALETTE, MARKERS, apply_pub_style, style_legend, add_zoom_inset
from eis_analyzer import fit_experimental_nasa_eis
from benchmark_engine import BenchmarkEngine, compute_metrics
from battery_model import BatteryCellNMC, BatteryCellLFP
from drive_cycles import DriveCycles
from models_model_based import ExtendedKalmanFilter, DualExtendedKalmanFilter
from pidkf_hybrid import PhysicsInformedDualKalmanFilter, train_residual_compensator
from pack_model import SeriesBatteryPack

apply_pub_style()


def save_etran_only(fig, stem, etran_dir, dpi=600):
    """Save 600-DPI PNG + vector PDF strictly to submission_etransportation/."""
    os.makedirs(etran_dir, exist_ok=True)
    p_png = os.path.join(etran_dir, f"{stem}.png")
    p_pdf = os.path.join(etran_dir, f"{stem}.pdf")
    fig.savefig(p_png, dpi=dpi, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(p_pdf, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"[eTran Upgrade] Saved {p_pdf} & {p_png}")


# =============================================================================
# CSV / FIT-DRIVEN FIGURES: fig4, fig5, fig7, fig10, fig12, fig13
# =============================================================================

def upgrade_fig4(results_dir, etran_dir):
    """Fig. 5: Two-panel aging progression trajectories + horizontal fresh-to-aged dumbbell span."""
    df = pd.read_csv(os.path.join(results_dir, "table2_aging_degradation.csv"))
    df = df[df["Algorithm"] != "MLP (Unconstrained)"].reset_index(drop=True)
    soh_pct = np.array([100.0, 95.0, 90.0, 85.0, 80.0])
    cols = ["SOH=100%", "SOH=95%", "SOH=90%", "SOH=85%", "SOH=80%"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.65),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30},
    )

    # Panel (a): Progressive SOH degradation curves
    ax1.axhspan(0.0, 1.0, color="#DCFCE7", alpha=0.65, label="Target Zone (<1.0% RMSE)", zorder=0)
    ax1.axhline(1.0, color="#15803D", linestyle=":", linewidth=1.0, zorder=1)

    for _, r in df.iterrows():
        name = str(r["Algorithm"])
        vals = np.array([float(r[c]) for c in cols])
        sd80 = float(r["80% SD"])
        col = PALETTE.get(name, "#64748B")
        is_p = (name == "PIDKF")
        is_dl = name in ("BiLSTM-Attn", "PINN-SOC")
        ax1.plot(
            soh_pct, vals, label=name, color=col,
            linestyle="--" if is_dl else "-",
            marker=MARKERS.get(name, "o"),
            markersize=7.2 if is_p else (5.2 if is_dl else 5.8),
            markerfacecolor="white" if is_dl else col,
            markeredgecolor="white" if not is_dl else col,
            markeredgewidth=0.75 if not is_dl else 1.15,
            linewidth=2.45 if is_p else (1.45 if is_dl else 1.75),
            alpha=0.88 if is_dl else 0.96,
            zorder=8 if is_p else (3 if is_dl else 5),
        )
        if sd80 > 0.0:
            ax1.errorbar(
                [80.0], [vals[-1]], yerr=[sd80], fmt="none",
                ecolor=col, elinewidth=1.25, capsize=3.2, capthick=1.0, zorder=9,
            )

    ekf_row = df[df["Algorithm"] == "EKF"].iloc[0]
    ekf80 = float(ekf_row["SOH=80%"])
    ekf85 = float(ekf_row["SOH=85%"])
    mult = ekf80 / max(float(ekf_row["SOH=100%"]), 1e-6)
    ax1.annotate(
        f"Mode I Drift: EKF {mult:.1f}× Surge\n(Frozen Fresh Prior)",
        xy=(85.0, ekf85), xytext=(89.5, 2.75),
        arrowprops=dict(arrowstyle="->", color=PALETTE["EKF"], lw=1.05),
        fontsize=7.2, color=PALETTE["EKF"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["EKF"], alpha=0.96, lw=0.75),
        zorder=12,
    )

    p85 = float(df[df["Algorithm"] == "PIDKF"].iloc[0]["SOH=85%"])
    ax1.annotate(
        "PIDKF Stays <1.0% to 80% SOH\n" + r"($\hat{R}_0, \hat{Q}_{\mathrm{act}}$ + Residual Comp.)",
        xy=(85.0, p85), xytext=(91.5, 0.28),
        arrowprops=dict(arrowstyle="->", color=PALETTE["PIDKF"], lw=1.05),
        fontsize=7.2, color=PALETTE["PIDKF"], fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0FDFA", edgecolor=PALETTE["PIDKF"], alpha=0.96, lw=0.75),
        zorder=12,
    )

    ax1.set_xlim(101.2, 78.6)
    ax1.set_xticks([100, 95, 90, 85, 80])
    ax1.set_xlabel("State of Health, SOH (%) [Fresh → End-of-Life]")
    ax1.set_ylabel("SOC Estimation RMSE (%)")
    ax1.set_title("(a) Progressive Degradation Across SOH Stages", loc="left", fontweight="bold", fontsize=9.8)
    ax1.grid(True)
    ax1.set_ylim(-0.35, 7.65)
    style_legend(ax1.legend(loc="upper left", ncol=3, framealpha=0.96, fontsize=6.9, columnspacing=0.85, handlelength=1.45))

    # Panel (b): Sorted horizontal dumbbell / range comparison (100% -> 80% SOH)
    df_s = df.sort_values("SOH=80%", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_s))

    ax2.axhspan(-0.42, 0.42, color="#CCFBF1", alpha=0.42, zorder=0)
    ax2.axvspan(0.0, 1.0, color="#DCFCE7", alpha=0.40, zorder=0)
    ax2.axvline(1.0, color="#15803D", linestyle=":", lw=1.0, zorder=1)
    ax2.text(1.12, 4.0, "<1.0% Target", fontsize=6.8, fontweight="bold", color="#15803D", va="center", ha="left")

    h_f = h_a = None
    for idx, r in df_s.iterrows():
        name = str(r["Algorithm"])
        v100 = float(r["SOH=100%"])
        v80 = float(r["SOH=80%"])
        sd80 = float(r["80% SD"])
        col = PALETTE.get(name, "#64748B")
        is_p = (name == "PIDKF")

        ax2.plot([v100, v80], [idx, idx], color=col, lw=3.0 if is_p else 2.2, alpha=0.88, zorder=3)
        sc1 = ax2.scatter([v100], [idx], s=48, facecolor="white", edgecolor=col, linewidth=1.6, zorder=5)
        sc2 = ax2.scatter([v80], [idx], s=86 if is_p else 58, color=col, marker=MARKERS.get(name, "o"), edgecolor="white", linewidth=0.75, zorder=6)
        if sd80 > 0.0:
            ax2.errorbar([v80], [idx], xerr=[sd80], fmt="none", ecolor="#0F172A", elinewidth=1.05, capsize=2.8, capthick=0.9, zorder=7)
        if idx == 0:
            h_f, h_a = sc1, sc2

        x_txt = max(v100, v80 + sd80) + 0.20
        ax2.text(
            x_txt, idx, f"{v100:.2f}% → {v80:.2f}%",
            va="center", ha="left", fontsize=7.2,
            fontweight="bold", color=PALETTE["PIDKF"] if is_p else "#1F2937",
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=8,
        )

    ax2.set_yticks(y_pos)
    yt = ax2.set_yticklabels(df_s["Algorithm"], fontweight="bold", fontsize=8.3)
    yt[0].set_color(PALETTE["PIDKF"])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.25, 8.65)
    ax2.set_xlabel("Fresh (100% SOH) → Aged (80% SOH) RMSE (%)")
    ax2.set_title("(b) Fresh-to-Aged Error Span (Sorted by 80% SOH)", loc="left", fontweight="bold", fontsize=9.8)
    ax2.grid(True, axis="x", zorder=1)
    style_legend(ax2.legend([h_f, h_a], ["Fresh (100% SOH)", "Aged (80% SOH, ±1 SD)"], loc="upper right", fontsize=7.2))
    save_etran_only(fig, "fig5", etran_dir)


def upgrade_fig5(results_dir, etran_dir):
    """Fig. 6: Two-panel thermal V-curve trajectories + tri-point horizontal temperature span."""
    df_t3 = pd.read_csv(os.path.join(results_dir, "table3_thermal_robustness.csv")).set_index("Algorithm")
    df_t1 = pd.read_csv(os.path.join(results_dir, "table1_dynamic_udds.csv")).set_index("Algorithm")
    models = [m for m in df_t3.index if m != "MLP (Unconstrained)"]
    mean_scores = {m: np.mean([float(df_t3.loc[m, "0°C"]), float(df_t3.loc[m, "25°C"]), float(df_t3.loc[m, "45°C"])]) for m in models}
    models_sorted = sorted(models, key=lambda m: mean_scores[m])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.6),
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.32},
    )

    # Panel (a): Log-scale V-curves across 0 °C -> 25 °C -> 45 °C
    tx = np.array([0.0, 1.0, 2.0])
    ax1.axhspan(0.020, 2.0, color="#DCFCE7", alpha=0.52, zorder=0, label="2.0% BMS Target Band")
    ax1.axhline(2.0, color="#15803D", linestyle=":", lw=1.0, zorder=1)
    for m in models:
        vals = np.array([float(df_t3.loc[m, "0°C"]), float(df_t3.loc[m, "25°C"]), float(df_t3.loc[m, "45°C"])])
        sds = np.array([float(df_t3.loc[m, "0°C SD"]), float(df_t1.loc[m, "RMSE SD (%)"]), float(df_t3.loc[m, "45°C SD"])])
        col = PALETTE.get(m, "#64748B")
        is_p = (m == "PIDKF")
        is_dl = m in ("BiLSTM-Attn", "PINN-SOC")
        ax1.plot(
            tx, vals, label=m, color=col,
            linestyle="--" if is_dl else "-",
            marker=MARKERS.get(m, "o"),
            markersize=7.2 if is_p else (5.0 if is_dl else 5.6),
            markerfacecolor="white" if is_dl else col,
            markeredgecolor="white" if not is_dl else col,
            markeredgewidth=0.75 if not is_dl else 1.1,
            linewidth=2.45 if is_p else (1.45 if is_dl else 1.75),
            zorder=8 if is_p else (3 if is_dl else 5),
        )
        if np.any(sds > 0):
            ax1.errorbar(tx, vals, yerr=sds, fmt="none", ecolor=col, elinewidth=1.0, capsize=2.8, capthick=0.85, zorder=7)

    v0_p, v25_p, v45_p = float(df_t3.loc["PIDKF", "0°C"]), float(df_t3.loc["PIDKF", "25°C"]), float(df_t3.loc["PIDKF", "45°C"])
    ax1.annotate(
        f"PIDKF Thermal V-Curve\n({v0_p:.2f}% | {v25_p:.2f}% | {v45_p:.2f}%)",
        xy=(1.02, v25_p), xytext=(1.54, max(v25_p * 0.52, 0.028)),
        arrowprops=dict(arrowstyle="->", color=PALETTE["PIDKF"], lw=1.0, connectionstyle="arc3,rad=-0.12"),
        ha="center", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["PIDKF"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FDFA", edgecolor=PALETTE["PIDKF"], lw=0.7, alpha=0.96),
        zorder=10,
    )
    ax1.set_yscale("log")
    ax1.set_xticks(tx)
    ax1.set_xticklabels([r"$0^\circ\mathrm{C}$ (Cold)", r"$25^\circ\mathrm{C}$ (Nominal)", r"$45^\circ\mathrm{C}$ (Hot)"], fontweight="bold")
    ax1.set_xlim(-0.22, 2.22)
    ax1.set_ylim(0.020, 36.0)
    ax1.set_xlabel("Operating Ambient Temperature")
    ax1.set_ylabel("SOC Estimation RMSE (%, log scale)")
    ax1.set_title("(a) Thermal Sensitivity V-Curves Across Regimes", loc="left", fontweight="bold", fontsize=9.5)
    ax1.grid(True, which="both", alpha=0.45)
    style_legend(ax1.legend(loc="upper right", ncol=3, fontsize=6.45, columnspacing=0.75, handlelength=1.35))

    # Panel (b): Sorted tri-point horizontal temperature range dumbbell
    y_pos = np.arange(len(models_sorted))
    ax2.axhspan(-0.42, 0.42, color="#CCFBF1", alpha=0.52, zorder=0)
    ax2.axvspan(0.0, 2.0, color="#DCFCE7", alpha=0.36, zorder=0)
    ax2.axvline(2.0, color="#15803D", ls=":", lw=1.0, zorder=1)
    ax2.text(2.15, 0.48, "2.0% Target", fontsize=6.8, fontweight="bold", color="#15803D", va="center", ha="left")

    h25 = h45 = h0 = None
    for idx, m in enumerate(models_sorted):
        v0 = float(df_t3.loc[m, "0°C"])
        sd0 = float(df_t3.loc[m, "0°C SD"])
        v25 = float(df_t3.loc[m, "25°C"])
        v45 = float(df_t3.loc[m, "45°C"])
        col = PALETTE.get(m, "#64748B")
        is_p = (m == "PIDKF")
        lo, hi = min(v0, v25, v45), max(v0, v25, v45)
        ax2.plot([lo, hi], [idx, idx], color=col, lw=2.8 if is_p else 2.0, alpha=0.82, zorder=3)
        p25 = ax2.scatter([v25], [idx], s=50, facecolor="white", edgecolor=col, marker="o", lw=1.6, zorder=5)
        p45 = ax2.scatter([v45], [idx], s=52, facecolor=col, edgecolor="white", marker="D", lw=0.7, zorder=6)
        p0 = ax2.scatter([v0], [idx], s=74 if is_p else 58, facecolor=col, edgecolor="white", marker="s", lw=0.7, zorder=7)
        if sd0 > 0:
            ax2.errorbar([v0], [idx], xerr=[sd0], fmt="none", ecolor="#0F172A", elinewidth=0.95, capsize=2.0, capthick=0.8, zorder=8)
        if idx == 0:
            h25, h45, h0 = p25, p45, p0

        x_lbl = max(hi, v0 + sd0) + 0.38
        ax2.text(
            x_lbl, idx, f"{v25:.2f} | {v45:.2f} | {v0:.2f}%",
            va="center", ha="left", fontsize=6.8, fontweight="bold",
            color=PALETTE["PIDKF"] if is_p else "#1F2937",
            bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=9,
        )

    ax2.set_yticks(y_pos)
    yt = ax2.set_yticklabels(models_sorted, fontweight="bold", fontsize=8.3)
    yt[0].set_color(PALETTE["PIDKF"])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.35, 19.8)
    ax2.set_xlabel("SOC Estimation RMSE Span Across Regimes (%)")
    ax2.set_title("(b) Multi-Temperature Error Span (Sorted by Mean)", loc="left", fontweight="bold", fontsize=9.5)
    ax2.grid(True, axis="x", zorder=1)
    style_legend(ax2.legend([h25, h45, h0], ["25 °C (Nominal)", "45 °C (Hot)", "0 °C (Cold, ±1 SD)"], loc="upper right", fontsize=6.9))
    save_etran_only(fig, "fig6", etran_dir)


def upgrade_fig7(results_dir, etran_dir):
    """Fig. 8: Clean 4-paradigm radar envelope + annotated 8-estimator multi-criteria score matrix."""
    df = pd.read_csv(os.path.join(results_dir, "table5_radar_scores.csv"))
    cats = ["Nominal\nAccuracy", "Aging\nRobustness", "Thermal\nRobustness", "Convergence\nSpeed", "Compute\nEfficiency"]
    csv_cols = ["Nominal Accuracy", "Aging Robustness", "Thermal Robustness", "Convergence Speed", "Embedded Efficiency"]
    short_cols = ["Nominal\nAcc.", "Aging\nRob.", "Thermal\nRob.", "Conv.\nSpeed", "Compute\nEff.", "Mean\n(/10)"]

    df["MeanScore"] = df[csv_cols].mean(axis=1)
    df_sorted = df.sort_values("MeanScore", ascending=False).reset_index(drop=True)

    fig = plt.figure(figsize=(11.6, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.22], wspace=0.34)
    ax_rad = fig.add_subplot(gs[0, 0], polar=True)
    ax_mat = fig.add_subplot(gs[0, 1])

    # Panel (a): 4 Representative Paradigms on clean radar
    angles = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist()
    angles += angles[:1]
    ax_rad.set_theta_offset(np.pi / 2.0)
    ax_rad.set_theta_direction(-1)
    ax_rad.set_rlabel_position(36)

    theta_grid = np.linspace(0, 2 * np.pi, 180)
    for r_in, r_out in [(0, 2), (4, 6), (8, 10)]:
        ax_rad.fill_between(theta_grid, r_in, r_out, color="#F8FAFC", zorder=0)

    rep_cfg = [
        ("EKF", "-", 1.75, 0.03),
        ("PINN-SOC", "--", 1.70, 0.03),
        ("DEKF", "-.", 1.95, 0.05),
        ("PIDKF", "-", 2.75, 0.16),
    ]
    df_idx = df.set_index("Algorithm")
    for name, ls, lw, alp in rep_cfg:
        scores = [float(df_idx.loc[name, c]) for c in csv_cols]
        vals = scores + scores[:1]
        col = PALETTE[name]
        is_p = (name == "PIDKF")
        ax_rad.plot(
            angles, vals, linestyle=ls, linewidth=lw, color=col,
            label=f"{name} ({np.mean(scores):.2f})",
            marker=MARKERS.get(name, "o"), markersize=6.6 if is_p else 5.0,
            markeredgecolor="white", markeredgewidth=0.75, zorder=10 if is_p else 5,
        )
        ax_rad.fill(angles, vals, color=col, alpha=alp, zorder=9 if is_p else 2)

    ax_rad.set_xticks(angles[:-1])
    ax_rad.set_xticklabels([])
    out_cfg = [
        (angles[0], cats[0], "center", "bottom", 11.1),
        (angles[1], cats[1], "left", "center", 11.0),
        (angles[2], cats[2], "left", "top", 11.4),
        (angles[3], cats[3], "right", "top", 11.4),
        (angles[4], cats[4], "right", "center", 11.0),
    ]
    for ang, lbl_txt, ha_v, va_v, rad_v in out_cfg:
        ax_rad.text(ang, rad_v, lbl_txt, ha=ha_v, va=va_v, fontsize=8.4, fontweight="bold", color="#111827")

    ax_rad.set_ylim(0, 10.5)
    ax_rad.set_yticks([2, 4, 6, 8, 10])
    ax_rad.set_yticklabels([])
    for rv in [2, 4, 6, 8, 10]:
        ax_rad.text(
            np.deg2rad(36.0), rv, str(rv), ha="center", va="center", fontsize=7.2, fontweight="bold",
            color="#1E293B", bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#94A3B8", alpha=0.95, lw=0.5), zorder=25,
        )
    ax_rad.grid(True, color="#94A3B8", linestyle="--", linewidth=0.65, alpha=0.65)
    ax_rad.spines["polar"].set_color("#64748B")
    ax_rad.set_title("(a) Paradigm Trade-Off Envelope", y=1.18, fontweight="bold", fontsize=9.8)
    style_legend(ax_rad.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.6, columnspacing=1.0))

    # Panel (b): Annotated 8-estimator score matrix + Mean (/10)
    mat_vals = np.hstack([df_sorted[csv_cols].values, df_sorted[["MeanScore"]].values])
    im = ax_mat.imshow(mat_vals, cmap="YlGnBu", vmin=1.0, vmax=10.5, aspect="auto")

    col_max = np.max(mat_vals, axis=0)
    for r_i in range(mat_vals.shape[0]):
        for c_j in range(mat_vals.shape[1]):
            val = mat_vals[r_i, c_j]
            is_best = abs(val - col_max[c_j]) < 1e-6
            txt_col = "white" if val >= 6.8 else "#0F172A"
            ax_mat.text(
                c_j, r_i, f"{val:.2f}", ha="center", va="center",
                fontsize=7.9, fontweight="bold" if (is_best or c_j == 5 or r_i == 0) else "normal",
                color=txt_col,
            )

    from matplotlib.patches import Rectangle
    ax_mat.axvline(4.5, color="#0F172A", lw=1.6, zorder=6)
    ax_mat.add_patch(Rectangle((-0.49, -0.47), 5.98, 0.94, fill=False, edgecolor="#0F766E", lw=2.0, zorder=8))
    ax_mat.set_xticks(np.arange(len(short_cols)))
    ax_mat.set_xticklabels(short_cols, fontsize=8.0, fontweight="bold")
    ax_mat.xaxis.tick_top()
    ax_mat.set_yticks(np.arange(len(df_sorted)))
    yt_m = ax_mat.set_yticklabels(df_sorted["Algorithm"], fontsize=8.4, fontweight="bold")
    yt_m[0].set_color(PALETTE["PIDKF"])
    ax_mat.set_title("(b) All-Estimator Score Matrix & Mean Rank (/10)", fontweight="bold", fontsize=9.8, pad=12)

    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.042, pad=0.03)
    cbar.set_label("Normalized Criterion Score (/10)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.6)
    save_etran_only(fig, "fig8", etran_dir)


def upgrade_fig10(etran_dir):
    """Fig. 10: NASA B0006 Randles-CPE+L EIS fit with unobstructed legend & aging delta callout."""
    from eis_analyzer import randles_cpe_model

    df_fit, spectra_nasa, _ = fit_experimental_nasa_eis("B0006")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), gridspec_kw={"wspace": 0.25})

    colors = ["#15803D", "#D97706", "#DC2626"]
    markers = ["o", "s", "^"]
    for (lbl, d), col, mk in zip(spectra_nasa.items(), colors, markers):
        zm = d["z_meas"] * 1000.0
        zf = d["z_fit"] * 1000.0
        ax1.scatter(zm.real, -zm.imag, color=col, marker=mk, s=23, alpha=0.82, label=f"{lbl} (Meas.)", zorder=4)
        ax1.plot(zf.real, -zf.imag, color=col, linewidth=1.85, label=f"Fit (RMS: {d['rms_mohm']:.2f} m$\\Omega$, {d['rel_pct']:.1f}%)", zorder=5)

    r0_0, r0_2 = float(df_fit.iloc[0]["R0 (mOhm)"]), float(df_fit.iloc[2]["R0 (mOhm)"])
    rct_0, rct_2 = float(df_fit.iloc[0]["Rct (mOhm)"]), float(df_fit.iloc[2]["Rct (mOhm)"])
    ax1.axhline(0.0, color="#64748B", linestyle=":", linewidth=0.8)
    ax1.set_xlim(57.0, 104.5)
    ax1.set_ylim(-4.8, 9.6)
    ax1.set_xlabel(r"Real Impedance $Z'$ ($\mathrm{m\Omega}$)")
    ax1.set_ylabel(r"Negative Imaginary $-Z''$ ($\mathrm{m\Omega}$)")
    ax1.set_title(r"(a) NASA B0006 Measured vs. Fitted EIS (0.1 Hz–5 kHz)", loc="left", fontweight="bold", fontsize=9.8)
    ax1.grid(True)
    style_legend(ax1.legend(loc="upper left", fontsize=6.4, ncol=1, columnspacing=0.6))

    ax1.text(
        103.3, 8.95,
        f"Randles–CPE+L Fit:\n"
        f"$R_0$: {r0_0:.1f} → {r0_2:.1f} m$\\Omega$ (+{(r0_2 / r0_0 - 1) * 100:.1f}%)\n"
        f"$R_{{\\mathrm{{ct}}}}$: {rct_0:.1f} → {rct_2:.1f} m$\\Omega$ (+{(rct_2 / rct_0 - 1) * 100:.1f}%)",
        ha="right", va="top", fontsize=6.8, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor="#DC2626", lw=0.75, alpha=0.96),
        zorder=8,
    )

    freqs_sim = np.logspace(-1.8, 6.0, 500)
    omega_sim = 2.0 * np.pi * freqs_sim
    for soh, lbl, col in [(1.00, "Fresh (100% SOH)", "#15803D"), (0.90, "Aged (90% SOH)", "#D97706"), (0.80, "End-of-Life (80% SOH)", "#DC2626")]:
        deg = 1.0 - soh
        z_sim = randles_cpe_model(
            [0.035 * (1.0 + 2.5 * deg), 0.015 * (1.0 + 7.5 * deg), 0.564e-3 * (1.0 - 1.25 * deg), 0.94, 2.8e-3 / np.sqrt(soh)],
            omega_sim,
        ) * 1000.0
        ax2.plot(z_sim.real, -z_sim.imag, color=col, linewidth=2.1, label=lbl)

    ax2.axhline(0.0, color="#64748B", linestyle=":", linewidth=0.8)
    ax2.annotate("", xy=(52.5, -1.0), xytext=(35.0, -1.0), arrowprops=dict(arrowstyle="<->", color="#1E293B", lw=1.0))
    ax2.text(43.75, -2.55, r"$\Delta R_0 = +50\%$ ($35.0 \rightarrow 52.5\;\mathrm{m\Omega}$)", fontsize=7.0, fontweight="bold", ha="center", color="#1E293B")
    ax2.annotate(
        r"$\Delta R_{\mathrm{ct}} = +150\%$ ($15.0 \rightarrow 37.5\;\mathrm{m\Omega}$)" + "\n" + r"($f_c \approx 19\;\mathrm{Hz},\;\tau_{\mathrm{ct}} \sim 8.5\;\mathrm{ms}$)",
        xy=(71.2, 17.3), xytext=(77.5, 24.5),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0),
        fontsize=7.1, fontweight="bold", color="#DC2626", ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#DC2626", alpha=0.95, lw=0.7),
    )
    ax2.set_xlabel(r"Real Impedance $Z'$ ($\mathrm{m\Omega}$)")
    ax2.set_ylabel(r"Negative Imaginary $-Z''$ ($\mathrm{m\Omega}$)")
    ax2.set_title(r"(b) Plant Aging-Law Spectra (16 mHz–1 MHz)", loc="left", fontweight="bold", fontsize=9.8)
    ax2.set_xlim(30.0, 105.0)
    ax2.set_ylim(-3.8, 30.2)
    ax2.grid(True)
    style_legend(ax2.legend(loc="upper left", fontsize=7.4))
    save_etran_only(fig, "fig11", etran_dir)


def upgrade_fig12(results_dir, etran_dir):
    """Fig. 13: Accuracy-Compute Pareto Frontier & ARMv7E-M sizing with CPU load callouts."""
    df_t8 = pd.read_csv(os.path.join(results_dir, "table8_embedded_profiling.csv"))
    df_t2 = pd.read_csv(os.path.join(results_dir, "table2_aging_degradation.csv"))
    t2_map = df_t2.set_index("Algorithm")["SOH=80%"].to_dict()

    records = []
    for _, row in df_t8.iterrows():
        alg = str(row["Algorithm"])
        key_t2 = "PIDKF" if "PIDKF" in alg else alg
        if key_t2 not in t2_map:
            continue
        lat_us = float(row["M4 Latency @168MHz (us)"])
        records.append({
            "Short": key_t2,
            "Latency_us": lat_us,
            "RMSE_80": float(t2_map[key_t2]),
            "RAM_B": float(row["Static+Stack RAM (B)"]),
            "Flash_KB": float(row["Weight+Kernel Flash (B)"]) / 1024.0,
            "CPU_pct": (16.0 * lat_us / 100000.0) * 100.0,  # 16 cells @ 10 Hz (100 ms period)
        })
    df = pd.DataFrame(records).sort_values("Latency_us").reset_index(drop=True)

    pareto_pts, best_rmse = [], np.inf
    for _, r in df.iterrows():
        if r["RMSE_80"] < best_rmse:
            best_rmse = r["RMSE_80"]
            pareto_pts.append((r["Latency_us"], r["RMSE_80"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.65), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.30})

    from matplotlib.patches import Rectangle
    ax1.add_patch(Rectangle((0.75, 0.0), 25.0 - 0.75, 1.0, facecolor="#DCFCE7", alpha=0.72, edgecolor="none", zorder=0, label="Real-Time BMS Target (<25 μs, <1.0%)"))
    ax1.axhline(1.0, color="#15803D", linestyle=":", lw=1.0, zorder=1)
    ax1.axvline(25.0, color="#475569", linestyle=":", lw=1.0, zorder=1)
    ax1.text(29.5, 7.18, "25 μs RT Cap", fontsize=6.8, fontweight="bold", color="#475569", va="center", ha="left", zorder=7)
    ax1.plot([p[0] for p in pareto_pts], [p[1] for p in pareto_pts], color="#0F766E", linestyle="--", lw=1.75, zorder=3, label="Pareto Efficiency Frontier")

    offsets = {
        "SMO": (1.30, -0.42, "left"),
        "EKF": (1.42, 0.30, "left"),
        "AEKF": (1.42, 0.36, "left"),
        "DEKF": (1.42, -0.05, "left"),
        "UKF": (1.45, -0.45, "left"),
        "PIDKF": (1.38, -0.14, "left"),
        "PINN-SOC": (1.30, 0.38, "left"),
        "BiLSTM-Attn": (0.55, -0.60, "right"),
    }
    for _, r in df.iterrows():
        short = r["Short"]
        col = PALETTE.get(short, "#475569")
        sz = 145 if short == "PIDKF" else 78
        ax1.scatter(r["Latency_us"], r["RMSE_80"], s=sz, color=col, marker=MARKERS.get(short, "o"), edgecolor="white", linewidth=0.9, zorder=6)
        xf, dy, ha_v = offsets[short]
        lat_str = f"{r['Latency_us'] / 1000.0:.2f} ms" if r["Latency_us"] >= 1000.0 else f"{r['Latency_us']:.1f} μs"
        ax1.annotate(
            f"{short}\n({lat_str}, {r['RMSE_80']:.2f}%)",
            xy=(r["Latency_us"], r["RMSE_80"]),
            xytext=(r["Latency_us"] * xf, r["RMSE_80"] + dy),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.65),
            fontsize=6.5, fontweight="bold", color=col, ha=ha_v, va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=col, alpha=0.95, lw=0.65),
            zorder=8,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.75, 48000.0)
    ax1.set_ylim(-0.2, max(df["RMSE_80"]) + 1.75)
    ax1.set_xlabel(r"Analytical Cortex-M4F Latency @ $168\;\mathrm{MHz}$ ($\mu\mathrm{s}$/step, log)")
    ax1.set_ylabel("Aged RMSE at 80% SOH on UDDS (%)")
    ax1.set_title("(a) Accuracy–Compute Pareto Frontier (80% SOH)", loc="left", fontweight="bold", fontsize=9.5)
    ax1.grid(True, which="both", alpha=0.45)
    style_legend(ax1.legend(loc="upper right", fontsize=6.9))

    # Panel (b): 2D Static RAM vs. Flash Hardware Feasibility Map & CPU Utilization
    ram_kb = df["RAM_B"].values / 1024.0
    flash_kb = df["Flash_KB"].values
    ax2.add_patch(Rectangle((0.06, 1.2), 2.0 - 0.06, 32.0 - 1.2, facecolor="#DCFCE7", alpha=0.62, edgecolor="none", zorder=0, label="MCU Budget (<2 KB RAM, <32 KB Flash)"))
    ax2.axvline(2.0, color="#64748B", ls=":", lw=0.95, zorder=1)
    ax2.axhline(32.0, color="#64748B", ls=":", lw=0.95, zorder=1)
    ax2.plot(ram_kb, flash_kb, color="#94A3B8", ls="--", lw=1.15, zorder=2, label="Estimator Complexity Trajectory")

    mem_offsets = {
        "SMO": (1.45, 0.92, "left"),
        "EKF": (1.48, 0.76, "left"),
        "AEKF": (0.50, 2.85, "left"),
        "DEKF": (1.55, 0.76, "left"),
        "UKF": (1.52, 1.06, "left"),
        "PIDKF": (1.42, 1.85, "left"),
        "PINN-SOC": (1.42, 0.72, "left"),
        "BiLSTM-Attn": (0.70, 0.72, "right"),
    }
    for _, r in df.iterrows():
        short = r["Short"]
        rk = r["RAM_B"] / 1024.0
        fk = r["Flash_KB"]
        cpu = r["CPU_pct"]
        col = PALETTE.get(short, "#475569")
        is_p = (short == "PIDKF")
        sz = 145 if is_p else 78
        ax2.scatter(rk, fk, s=sz, color=col, marker=MARKERS.get(short, "o"), edgecolor="white", linewidth=0.9, zorder=6)
        xf, yf, ha_v = mem_offsets[short]
        ram_str = f"{r['RAM_B']:.0f} B" if rk < 1.0 else f"{rk:.2f} KB"
        cpu_str = f"{cpu:.1f}%" if cpu >= 10.0 else f"{cpu:.2f}%"
        ax2.annotate(
            f"{short}\n({ram_str}, {fk:.1f} KB, {cpu_str} CPU)",
            xy=(rk, fk), xytext=(rk * xf, fk * yf),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.65),
            fontsize=6.15, fontweight="bold", color=col, ha=ha_v, va="center",
            bbox=dict(boxstyle="round,pad=0.13", facecolor="#F0FDFA" if is_p else "white", edgecolor=col, alpha=0.95, lw=0.75 if is_p else 0.6),
            zorder=8,
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.06, 18.0)
    ax2.set_ylim(1.2, 125.0)
    ax2.set_xlabel("Static + Stack RAM (KB, log scale)")
    ax2.set_ylabel("Weight + Kernel Flash (KB, log scale)")
    ax2.set_title("(b) 2D Static C99 RAM–Flash Feasibility Map", loc="left", fontweight="bold", fontsize=9.5)
    ax2.grid(True, which="both", alpha=0.45)
    style_legend(ax2.legend(loc="lower right", fontsize=6.65))
    save_etran_only(fig, "fig13", etran_dir)


def upgrade_fig13(results_dir, etran_dir):
    """Fig. 14: Stepwise architecture progression curves & +/-1 SD ribbons (zero bar charts)."""
    df = pd.read_csv(os.path.join(results_dir, "table9_pidkf_ablation.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.75), sharex=True, gridspec_kw={"wspace": 0.24})
    stage_lbls = ["S1:\nEKF", "S2:\nDEKF", "S3:\n+Hyst.", "S4:\nPIDKF\n(NoNN)", "S5:\n+BB MLP", "S6:\nCoupled\nJac.", "S7:\nPIDKF\n(Prop.)"]
    x = np.arange(len(stage_lbls))

    y_nmc = df["NMC 85% RMSE (%)"].values
    sd_nmc = df["NMC SD"].values
    max_nmc = df["NMC MaxE (%)"].values
    y_lfp = df["LFP 85% RMSE (%)"].values
    sd_lfp = df["LFP SD"].values
    max_lfp = df["LFP MaxE (%)"].values

    for ax in (ax1, ax2):
        ax.axvspan(4.62, 5.38, color="#FFF1F2", alpha=0.78, zorder=0)
        ax.axvspan(5.62, 6.38, color="#CCFBF1", alpha=0.58, zorder=0)

    # Panel (a): Isothermal aged RMSE ±1 SD ribbons + MaxE upper envelopes
    ax1.fill_between(x, y_nmc - sd_nmc, y_nmc + sd_nmc, color="#2563EB", alpha=0.20, zorder=2)
    ax1.fill_between(x, y_lfp - sd_lfp, y_lfp + sd_lfp, color="#0F766E", alpha=0.22, zorder=2)
    ax1.plot(x, y_nmc, "o-", color="#2563EB", lw=2.15, ms=6.2, markeredgecolor="white", label="Aged NMC RMSE (±1 SD)", zorder=5)
    ax1.plot(x, y_lfp, "s-", color="#0F766E", lw=2.15, ms=5.8, markeredgecolor="white", label="Aged LFP RMSE (±1 SD)", zorder=6)
    ax1.plot(x, max_nmc, "o:", color="#93C5FD", lw=1.35, ms=4.6, markerfacecolor="white", markeredgecolor="#2563EB", label="NMC Peak Error (MaxE)", zorder=3)
    ax1.plot(x, max_lfp, "s:", color="#5EEAD4", lw=1.35, ms=4.4, markerfacecolor="white", markeredgecolor="#0F766E", label="LFP Peak Error (MaxE)", zorder=3)

    ax1.errorbar(x, y_nmc, yerr=sd_nmc, fmt="none", ecolor="#1E3A8A", elinewidth=1.0, capsize=2.8, zorder=7)
    ax1.errorbar(x, y_lfp, yerr=sd_lfp, fmt="none", ecolor="#115E59", elinewidth=1.0, capsize=2.8, zorder=7)

    for xi, vn, vl in zip(x, y_nmc, y_lfp):
        if xi in (0, 2, 3, 5, 6):
            ax1.text(xi, vn + 0.16, f"{vn:.2f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1E3A8A")
            ax1.text(xi, max(vl - 0.18, 0.06), f"{vl:.2f}%", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#0F766E")

    ratio_iso = y_nmc[5] / max(y_nmc[6], 1e-3)
    ax1.annotate(
        f"Unshielded Coupled Jac.\n({ratio_iso:.1f}× Gain Error)",
        xy=(5.0, y_nmc[5] + sd_nmc[5]), xytext=(3.65, max(float(np.max(y_nmc)) * 0.95, 2.45)),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
        fontsize=6.9, fontweight="bold", color="#B91C1C", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF5F5", edgecolor="#DC2626", lw=0.7, alpha=0.96), zorder=8,
    )
    ax1.set_ylim(-0.15, max(float(np.max(max_nmc)), float(np.max(y_nmc + sd_nmc))) * 1.25 + 0.5)
    ax1.set_ylabel("Unseen UDDS Error (%) [5-Seed Mean ± SD]")
    ax1.set_title("(a) Isothermal Ablation Progression (85% SOH @ 25 °C)", loc="left", fontweight="bold", fontsize=9.3)
    ax1.grid(True, zorder=1)
    style_legend(ax1.legend(loc="upper right", ncol=2, fontsize=6.5, columnspacing=0.8))

    # Panel (b): Cold-aged progression trajectory
    y_c = df["NMC 85% 0C RMSE (%)"].values
    sd_c = df["NMC 0C SD"].values
    ax2.axhline(2.0, color="#DC2626", linestyle="--", lw=1.0, label="2.0% BMS Bound", zorder=2)
    ax2.fill_between(x, y_c - sd_c, y_c + sd_c, color="#0F766E", alpha=0.18, zorder=3, label="5-Seed ±1 SD Ribbon")
    ax2.plot(x, y_c, "o-", color="#0F172A", lw=2.1, ms=6.2, markeredgecolor="white", zorder=5, label="Cold-Aged NMC RMSE")
    ax2.errorbar(x, y_c, yerr=sd_c, fmt="none", ecolor="#0F766E", elinewidth=1.1, capsize=3.0, zorder=6)
    ax2.scatter([5.0], [y_c[5]], s=96, color="#E11D48", edgecolor="white", lw=0.9, zorder=7)
    ax2.scatter([6.0], [y_c[6]], s=115, color=PALETTE["PIDKF"], marker="*", edgecolor="white", lw=0.8, zorder=8)

    for xi, (val, sd) in enumerate(zip(y_c, sd_c)):
        lbl_str = f"{val:.2f}±{sd:.2f}%" if sd > 0 else f"{val:.2f}%"
        dy = 0.65 if xi not in (3, 6) else -0.95
        ax2.text(
            xi, val + sd + dy if dy > 0 else max(val - sd + dy, 0.25), lbl_str,
            ha="center", va="bottom" if dy > 0 else "top", fontsize=6.4, fontweight="bold",
            color=PALETTE["PIDKF"] if xi == 6 else ("#BE123C" if xi == 5 else "#1F2937"),
            bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.82), zorder=9,
        )

    drop_cold = (1.0 - y_c[6] / max(y_c[0], 1e-3)) * 100.0
    ax2.annotate(
        f"PIDKF-v14 Cold+Aged:\n{y_c[6]:.2f}% (−{drop_cold:.0f}% vs EKF)",
        xy=(6.0, y_c[6] + sd_c[6] + 0.15), xytext=(4.15, max(float(np.max(y_c)) * 0.68, 9.5)),
        arrowprops=dict(arrowstyle="->", color=PALETTE["PIDKF"], lw=1.05),
        fontsize=6.9, fontweight="bold", color=PALETTE["PIDKF"], ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FDFA", edgecolor=PALETTE["PIDKF"], lw=0.7, alpha=0.96), zorder=10,
    )
    ax2.set_ylim(0.0, max(float(np.max(y_c + sd_c)) * 1.22, 16.5))
    ax2.set_ylabel("Cold-Aged UDDS RMSE (%) [0 °C, 85% SOH NMC]")
    ax2.set_title("(b) Combined Cold + Aging Stress Progression (0 °C)", loc="left", fontweight="bold", fontsize=9.3)
    ax2.grid(True, zorder=1)
    style_legend(ax2.legend(loc="upper right", fontsize=6.9))

    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(stage_lbls, fontsize=7.4, fontweight="bold")
        ax.set_xlim(-0.45, 6.45)
    ax1.get_xticklabels()[5].set_color("#BE123C")
    ax1.get_xticklabels()[6].set_color(PALETTE["PIDKF"])
    ax2.get_xticklabels()[5].set_color("#BE123C")
    ax2.get_xticklabels()[6].set_color(PALETTE["PIDKF"])
    save_etran_only(fig, "fig14", etran_dir)


# =============================================================================
# DETERMINISTIC TRAJECTORY FIGURES: fig3, fig6, fig8, fig9, fig11
# =============================================================================

def _eval_pidkf_ensemble(data, pid_models, initial_soc_guess=None):
    n = len(data["time"])
    currents, voltages, temps = data["current_sensed"], data["v_noisy"], data["temp_c"]
    init_soc = float(data["soc_true"][0]) if initial_soc_guess is None else float(initial_soc_guess)
    chem = data.get("chemistry", "NMC")
    trajs = []
    for pnn in pid_models:
        c = BatteryCellLFP(2.30, soh=1.0, temperature_c=25.0, dt=1.0) if chem == "LFP" else BatteryCellNMC(2.00, soh=1.0, temperature_c=25.0, dt=1.0)
        obs = PhysicsInformedDualKalmanFilter(c, nn_model=pnn)
        obs.reset(init_soc, t0_c=float(temps[0]))
        trajs.append(np.array([obs.step(currents[k], voltages[k], temp_c=float(temps[k]))[0] for k in range(n)]))
    return np.array(trajs)


def upgrade_fig3_and_fig6(etran_dir, need_fig3=True, need_fig6=True):
    """Reproduce Phase 1 (fig3) & Phase 4 (fig6) deterministically matching run_experiment.py."""
    seeds = (42, 43, 44, 45, 46)
    np.random.seed(42)
    torch.manual_seed(42)
    engine = BenchmarkEngine(dt=1.0, results_dir=etran_dir)
    engine.train_deep_models(epochs=30, lr=0.002, seeds=seeds, chemistry="NMC")
    pidkf_models = [train_residual_compensator(chemistry="NMC", seed=s, epochs=500)[0] for s in seeds]

    if need_fig3:
        udds = engine.generate_simulation_data("udds", duration=3600, soh=1.0, temp_c=25.0, chemistry="NMC", initial_soc=0.95)
        res = engine.run_benchmark_on_dataset(udds, include_ukf=True, include_mlp=True, pidkf_models=pidkf_models)
        pid_trajs = _eval_pidkf_ensemble(udds, pidkf_models)
        pid_mean = np.mean(pid_trajs, axis=0)
        pid_std = np.std(pid_trajs, axis=0)

        t_m = udds["time"] / 60.0
        soc_true = udds["soc_true"] * 100.0
        draw_order = ["BiLSTM-Attn", "PINN-SOC", "SMO", "AEKF", "UKF", "EKF", "DEKF", "PIDKF"]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.18], "hspace": 0.24})
        handles_a, labels_a = [], []
        h_ref, = ax1.plot(t_m, soc_true, label="Reference (True)", color=PALETTE["True"], lw=2.1, zorder=8)
        handles_a.append(h_ref); labels_a.append("Reference (True)")
        for name in draw_order:
            is_dl = name in ("BiLSTM-Attn", "PINN-SOC")
            h, = ax1.plot(
                t_m, res[name]["soc_est"] * 100.0, label=name, color=PALETTE[name],
                lw=1.15 if is_dl else (1.80 if name == "PIDKF" else 1.45),
                alpha=0.70 if is_dl else 0.92, zorder=2 if is_dl else (7 if name == "PIDKF" else 5),
            )
            handles_a.append(h); labels_a.append(name)

        ax1.set_ylabel("State of Charge (%)")
        ax1.set_title(r"(a) SOC Tracking under Dynamic UDDS Cycle ($25^\circ\mathrm{C}$, SOH $= 100\%$)", loc="left", fontweight="bold")
        ax1.grid(True)
        ax1.set_xlim(0.0, 60.5)
        ax1.set_ylim(79.0, 105.0)
        style_legend(ax1.legend(handles_a, labels_a, loc="upper right", ncol=3, fontsize=6.9, columnspacing=0.85, handlelength=1.5))

        ax2.axhspan(-2.0, 2.0, color="#16A34A", alpha=0.075, label=r"$\pm 2\%$ Corridor", zorder=0)
        ax2.axhline(0.0, color="#111827", ls="--", lw=0.75, zorder=1)
        ax2.axhline(2.0, color="#15803D", ls=":", lw=0.95, zorder=1)
        ax2.axhline(-2.0, color="#15803D", ls=":", lw=0.95, zorder=1)
        for name in draw_order:
            is_dl = name in ("BiLSTM-Attn", "PINN-SOC")
            if name == "PIDKF":
                err_m = (pid_mean - udds["soc_true"]) * 100.0
                ax2.fill_between(t_m, err_m - pid_std * 100.0, err_m + pid_std * 100.0, color=PALETTE["PIDKF"], alpha=0.25, zorder=6)
                ax2.plot(t_m, err_m, label=f"PIDKF ({res['PIDKF']['rmse_pct']:.2f}%)", color=PALETTE["PIDKF"], lw=1.75, zorder=7)
            else:
                err = (res[name]["soc_est"] - udds["soc_true"]) * 100.0
                ax2.plot(
                    t_m, err, label=f"{name} ({res[name]['rmse_pct']:.2f}%)", color=PALETTE[name],
                    lw=1.10 if is_dl else 1.40, alpha=0.68 if is_dl else 0.92, zorder=2 if is_dl else 5,
                )

        # Raised ylim to +14.5% so zoom inset bottom sits above +3.8% (zero curve collision with ticks 15,18,21!)
        axins = add_zoom_inset(ax2, [0.055, 0.59, 0.35, 0.36], xlim=(14.0, 22.0), ylim=(-1.6, 1.8), loc1=3, loc2=4)
        axins.axhspan(-1.6, 1.8, color="#16A34A", alpha=0.06, zorder=0)
        axins.axhline(0.0, color="#111827", ls="--", lw=0.6)
        for name in ["SMO", "AEKF", "UKF", "DEKF", "EKF", "PIDKF"]:
            err = (res[name]["soc_est"] - udds["soc_true"]) * 100.0
            axins.plot(t_m, err, color=PALETTE[name], lw=1.35 if name == "PIDKF" else (0.75 if name == "SMO" else 1.05), alpha=0.55 if name == "SMO" else 0.92)
        axins.set_xticks([15, 18, 21])
        axins.set_yticks([-1, 0, 1])
        axins.text(
            0.5, 0.87, "Sub-2% Regime (14–22 min)", transform=axins.transAxes, ha="center", va="center",
            fontsize=6.2, fontweight="bold", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor="#CBD5E1", alpha=0.95, lw=0.5),
        )

        ax2.set_xlabel("Time (minutes)")
        ax2.set_ylabel("SOC Error (%)")
        ax2.set_title(r"(b) Estimation Error Residuals ($e_k = \hat{s}_k - s_k$) & RMSE Summary", loc="left", fontweight="bold")
        ax2.grid(True)
        ax2.set_xlim(0.0, 60.5)
        ax2.set_ylim(-10.8, 14.5)
        style_legend(ax2.legend(loc="upper right", ncol=3, fontsize=6.6, columnspacing=0.70, handlelength=1.30))
        save_etran_only(fig, "fig4", etran_dir)

    if need_fig6:
        data_conv = engine.generate_simulation_data("udds", duration=1800, soh=1.0, temp_c=25.0, chemistry="NMC", initial_soc=0.95)
        res_conv = engine.run_benchmark_on_dataset(data_conv, initial_soc_guess=0.55, include_ukf=True, include_mlp=True, pidkf_models=pidkf_models)
        horizon = 1300
        t_s = data_conv["time"][:horizon]
        soc_true = data_conv["soc_true"][:horizon] * 100.0
        draw_order = ["BiLSTM-Attn", "PINN-SOC", "SMO", "AEKF", "UKF", "EKF", "DEKF", "PIDKF"]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 5.8), sharex=True, gridspec_kw={"hspace": 0.25})
        ax1.axvspan(0, 20, color="#16A34A", alpha=0.08, label="Fast Window (<20 s)")
        ax1.plot(t_s, soc_true, label="True SOC", color=PALETTE["True"], lw=2.1, zorder=8)
        for name in draw_order:
            ax1.plot(
                t_s, res_conv[name]["soc_est"][:horizon] * 100.0, label=name, color=PALETTE[name],
                lw=1.25 if name in ("BiLSTM-Attn", "PINN-SOC") else (1.80 if name == "PIDKF" else 1.45),
                alpha=0.88, zorder=7 if name == "PIDKF" else (3 if name in ("BiLSTM-Attn", "PINN-SOC") else 5),
            )

        ax1_ins = add_zoom_inset(ax1, [0.11, 0.10, 0.44, 0.54], xlim=(0.0, 50.0), ylim=(52.0, 100.5), loc1=2, loc2=3)
        ax1_ins.axvspan(0, 20, color="#16A34A", alpha=0.08)
        ax1_ins.plot(t_s, soc_true, color=PALETTE["True"], lw=1.8, zorder=8)
        for name in draw_order:
            ax1_ins.plot(t_s, res_conv[name]["soc_est"][:horizon] * 100.0, color=PALETTE[name], lw=1.25)
        ax1_ins.text(
            0.96, 0.12, "Transient Recovery (0–50 s)\nPIDKF: 8 s | SMO: 11 s | UKF: 463 s\nEKF: 510 s | AEKF: 805 s | DEKF: 966 s",
            transform=ax1_ins.transAxes, ha="right", va="bottom", fontsize=5.9, fontweight="bold", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", alpha=0.95, lw=0.5),
        )
        ax1.set_ylabel("State of Charge (%)")
        ax1.set_title(r"(a) Trajectory Recovery from Severe Initial Offset ($\Delta\mathrm{SOC}_0 = -40\%$)", loc="left", fontweight="bold")
        ax1.grid(True)
        ax1.set_xlim(0.0, horizon)
        ax1.set_ylim(48.0, 102.5)
        style_legend(ax1.legend(loc="lower right", ncol=2, fontsize=6.9, columnspacing=0.8))

        ax2.axhspan(0.0, 2.0, color="#16A34A", alpha=0.085, label=r"$\pm 2\%$ Target Band", zorder=0)
        ax2.axhline(2.0, color="#DC2626", ls="--", lw=1.05, label=r"$\pm 2\%$ Tolerance Bound", zorder=2)
        for name in draw_order:
            err = np.abs((res_conv[name]["soc_est"][:horizon] - data_conv["soc_true"][:horizon]) * 100.0)
            ax2.plot(
                t_s, err, label=name, color=PALETTE[name],
                lw=1.25 if name in ("BiLSTM-Attn", "PINN-SOC") else (1.80 if name == "PIDKF" else 1.45),
                alpha=0.88, zorder=7 if name in ("PIDKF", "DEKF") else 4,
            )

        tr_hero = float(res_conv["PIDKF"]["t_reach_2"])
        ts_hero = float(res_conv["PIDKF"]["t_settle_5"])
        # Cap vlines strictly below the legend & place legend in [0..820 s] left corridor -> ZERO cross-text intersection!
        ax2.vlines(tr_hero, 0.0, 19.5, color=PALETTE["PIDKF"], ls=":", lw=1.35, zorder=6)
        ax2.annotate(
            f"PIDKF Recovery\nReach 2%: {int(round(tr_hero))} s | Settle 5%: {int(round(ts_hero))} s",
            xy=(tr_hero, 2.0), xytext=(1010.0, 24.5),
            arrowprops=dict(arrowstyle="->", color=PALETTE["PIDKF"], lw=1.05),
            fontsize=7.1, color=PALETTE["PIDKF"], fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["PIDKF"], alpha=0.96, lw=0.75),
            zorder=12,
        )
        ax2.set_xlabel("Time (seconds)")
        ax2.set_ylabel("Absolute Error (%)")
        ax2.set_title(r"(b) Convergence Dynamics into $\pm 2\%$ Error Boundary (0–1300 s Window)", loc="left", fontweight="bold")
        ax2.grid(True)
        ax2.set_ylim(-0.5, 49.5)
        style_legend(ax2.legend(loc="upper left", bbox_to_anchor=(0.015, 0.985), ncol=3, fontsize=6.7, columnspacing=0.75))
        save_etran_only(fig, "fig7", etran_dir)


def upgrade_fig8_and_fig9(results_dir, etran_dir, need_fig8=True, need_fig9=True):
    """Reproduce Phase 7 (fig8) & Phase 6 (fig9) deterministically matching run_advanced_benchmarks.py."""
    seeds = (42, 43, 44, 45, 46)
    np.random.seed(42)
    torch.manual_seed(42)
    engine = BenchmarkEngine(dt=1.0, results_dir=etran_dir)
    if need_fig8:
        engine.train_deep_models(epochs=30, lr=0.002, seeds=seeds, chemistry="NMC")
        pidkf_nmc = [train_residual_compensator("NMC", seed=s, epochs=500)[0] for s in seeds]

    if need_fig9:
        from run_advanced_benchmarks import ExtendedKalmanFilter as _EKF
        b_lfp, p_lfp, m_lfp = engine.train_deep_models(epochs=30, lr=0.002, seeds=seeds, chemistry="LFP")
        pidkf_lfp = [train_residual_compensator("LFP", seed=s, epochs=500)[0] for s in seeds]
        lfp_100 = engine.generate_simulation_data("udds", duration=3600, soh=1.00, temp_c=25.0, chemistry="LFP", initial_soc=0.95)
        engine.bilstm_models, engine.pinn_models, engine.mlp_models = b_lfp, p_lfp, m_lfp
        res_lfp = engine.run_benchmark_on_dataset(lfp_100, include_ukf=True, pidkf_models=pidkf_lfp)

        ekf_nh = _EKF(BatteryCellLFP(2.30, soh=1.0, temperature_c=25.0), use_hysteresis=False)
        ekf_nh.reset(0.95)
        t_nh = np.array([ekf_nh.step(lfp_100["current_sensed"][k], lfp_100["v_noisy"][k])[0] for k in range(len(lfp_100["time"]))])
        m_nh = compute_metrics(t_nh, lfp_100["soc_true"])

        t_m = lfp_100["time"] / 60.0
        fig = plt.figure(figsize=(10.6, 6.5))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15], width_ratios=[1.0, 1.0], hspace=0.34, wspace=0.28)
        ax1 = fig.add_subplot(gs[0, :])
        ax2 = fig.add_subplot(gs[1, 0])
        ax3 = fig.add_subplot(gs[1, 1])

        ax1.axhspan(-2.0, 2.0, color="#16A34A", alpha=0.075, label=r"$\pm 2\%$ Corridor", zorder=0)
        ax1.axhline(0.0, color="#111827", ls="--", lw=0.75, zorder=1)
        ax1.plot(t_m, (t_nh - lfp_100["soc_true"]) * 100.0, label=f"EKF (No Hyst: {m_nh['rmse_pct']:.2f}%)", color="#991B1B", ls="--", lw=1.45, zorder=5)
        for m in ["BiLSTM-Attn", "PINN-SOC", "SMO", "AEKF", "UKF", "EKF", "DEKF", "PIDKF"]:
            err = (res_lfp[m]["soc_est"] - lfp_100["soc_true"]) * 100.0
            ax1.plot(
                t_m, err, label=f"{m} ({res_lfp[m]['rmse_pct']:.2f}%)", color=PALETTE[m],
                lw=1.85 if m == "PIDKF" else (1.05 if m in ("BiLSTM-Attn", "PINN-SOC") else 1.35),
                alpha=0.70 if m in ("BiLSTM-Attn", "PINN-SOC") else 0.92, zorder=7 if m == "PIDKF" else 4,
            )

        ax1.set_ylim(-2.8, 12.6)
        ax1.set_xlim(0.0, 60.5)
        ax1.set_ylabel("SOC Error (%)")
        ax1.set_xlabel("Time (minutes)")
        ax1.set_title(r"(a) Flat-Plateau LFP Tracking Error on Unseen UDDS ($25^\circ\mathrm{C}$, SOH $= 100\%$, 4-State Hysteresis)", loc="left", fontweight="bold")
        ax1.grid(True)
        style_legend(ax1.legend(loc="upper right", ncol=3, fontsize=6.6, columnspacing=0.65, handlelength=1.35))

        axins = add_zoom_inset(ax1, [0.055, 0.56, 0.35, 0.38], xlim=(20.0, 45.0), ylim=(-0.95, 0.52), loc1=3, loc2=4)
        axins.axhline(0.0, color="#111827", ls="--", lw=0.6)
        axins.plot(t_m, (t_nh - lfp_100["soc_true"]) * 100.0, color="#991B1B", ls="--", lw=1.35, zorder=5)
        for m in ["EKF", "DEKF", "PIDKF"]:
            axins.plot(t_m, (res_lfp[m]["soc_est"] - lfp_100["soc_true"]) * 100.0, color=PALETTE[m], lw=1.30 if m == "PIDKF" else 1.05)
        axins.set_xticks([25, 35, 45])
        axins.set_yticks([-0.8, -0.4, 0.0, 0.4])
        axins.text(
            0.5, 0.87, "Mode II Cancel (0.40%→0.05%)", transform=axins.transAxes, ha="center", va="center",
            fontsize=5.8, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#CBD5E1", alpha=0.95, lw=0.5),
        )

        # Panel (b): Empirical CDF of |e_k| on Flat-Plateau LFP
        ecdf_curves = [
            ("EKF (No Hyst.)", np.abs((t_nh - lfp_100["soc_true"]) * 100.0), "#991B1B", "--", 1.55),
            ("EKF (4-St.)", np.abs((res_lfp["EKF"]["soc_est"] - lfp_100["soc_true"]) * 100.0), PALETTE["EKF"], "-", 1.45),
            ("DEKF", np.abs((res_lfp["DEKF"]["soc_est"] - lfp_100["soc_true"]) * 100.0), PALETTE["DEKF"], "-", 1.45),
            ("PIDKF", np.abs((res_lfp["PIDKF"]["soc_est"] - lfp_100["soc_true"]) * 100.0), PALETTE["PIDKF"], "-", 2.25),
            ("UKF", np.abs((res_lfp["UKF"]["soc_est"] - lfp_100["soc_true"]) * 100.0), PALETTE["UKF"], "-", 1.25),
            ("AEKF", np.abs((res_lfp["AEKF"]["soc_est"] - lfp_100["soc_true"]) * 100.0), PALETTE["AEKF"], "-", 1.25),
            ("SMO", np.abs((res_lfp["SMO"]["soc_est"] - lfp_100["soc_true"]) * 100.0), PALETTE["SMO"], "-", 1.25),
            ("BiLSTM-Attn", np.abs((res_lfp["BiLSTM-Attn"]["soc_est"] - lfp_100["soc_true"]) * 100.0), PALETTE["BiLSTM-Attn"], "-.", 1.25),
            ("PINN-SOC", np.abs((res_lfp["PINN-SOC"]["soc_est"] - lfp_100["soc_true"]) * 100.0), PALETTE["PINN-SOC"], "-.", 1.25),
        ]
        for lbl, ae, col, ls, lw in ecdf_curves:
            s_ae = np.sort(ae)
            cdf = np.linspace(0.0, 1.0, len(s_ae))
            ax2.plot(np.maximum(s_ae, 0.008), cdf, label=lbl, color=col, ls=ls, lw=lw, zorder=7 if lbl == "PIDKF" else 4)
        ax2.axvline(0.5, color="#64748B", ls=":", lw=0.95, zorder=2)
        ax2.axhline(0.95, color="#64748B", ls=":", lw=0.95, zorder=2)
        ax2.annotate(
            "4-St. Hyst. Shifts\n95th-Pctl 8.2× Left",
            xy=(0.098, 0.95), xytext=(0.026, 0.80),
            arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.95),
            fontsize=6.4, fontweight="bold", color="#0F766E", ha="center",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#F0FDFA", edgecolor="#0F766E", lw=0.65, alpha=0.96),
            zorder=8,
        )
        ax2.set_xscale("log")
        ax2.set_xlim(0.01, 12.0)
        ax2.set_ylim(0.0, 1.03)
        ax2.set_xlabel(r"Absolute LFP SOC Error $|e_k|$ (%, log scale)")
        ax2.set_ylabel("Empirical CDF, $F(|e_k|)$")
        ax2.set_title("(b) LFP Error Cumulative Distribution (ECDF)", loc="left", fontweight="bold", fontsize=9.2)
        ax2.grid(True, which="both", alpha=0.45)
        style_legend(ax2.legend(loc="lower right", ncol=2, fontsize=5.9, columnspacing=0.6))

        # Panel (c): 2D Log-Log Cross-Chemistry Parity Map (NMC vs. LFP)
        df_p6 = pd.read_csv(os.path.join(results_dir, "table6_cross_chemistry.csv"))
        models_p6 = ["EKF", "DEKF", "PIDKF", "UKF", "AEKF", "SMO", "BiLSTM-Attn", "PINN-SOC"]
        df6 = df_p6.set_index("Algorithm")
        from matplotlib.patches import Rectangle
        ax3.add_patch(Rectangle((0.025, 0.025), 0.35 - 0.025, 0.35 - 0.025, facecolor="#DCFCE7", alpha=0.58, edgecolor="none", zorder=0, label="Dual-Chem. <0.35% Zone"))
        diag = np.logspace(np.log10(0.025), np.log10(9.5), 100)
        ax3.plot(diag, diag, color="#64748B", ls="--", lw=1.05, zorder=1, label="1:1 Parity (NMC = LFP)")

        p_offsets = {
            "EKF": (2.10, 0.70, "left"),
            "DEKF": (2.55, 2.50, "left"),
            "PIDKF": (1.55, 1.22, "left"),
            "UKF": (0.48, 2.35, "left"),
            "AEKF": (1.55, 1.55, "left"),
            "SMO": (1.30, 0.58, "left"),
            "BiLSTM-Attn": (0.58, 0.62, "right"),
            "PINN-SOC": (0.62, 1.48, "right"),
        }
        for m in models_p6:
            vn, sdn = float(df6.loc[m, "NMC UDDS RMSE (%)"]), float(df6.loc[m, "NMC UDDS SD"])
            vl, sdl = float(df6.loc[m, "LFP UDDS RMSE (%)"]), float(df6.loc[m, "LFP UDDS SD"])
            col = PALETTE[m]
            is_p = (m == "PIDKF")
            ax3.scatter(vn, vl, s=135 if is_p else 70, color=col, marker=MARKERS.get(m, "o"), edgecolor="white", lw=0.85, zorder=7 if is_p else 5)
            if sdn > 0 or sdl > 0:
                ax3.errorbar(vn, vl, xerr=sdn if sdn > 0 else None, yerr=sdl if sdl > 0 else None, fmt="none", ecolor=col, elinewidth=0.95, capsize=2.4, zorder=6)
            xf, yf, ha_v = p_offsets[m]
            ax3.annotate(
                f"{m}\n({vn + 1e-9:.2f}%, {vl + 1e-9:.2f}%)", xy=(vn, vl), xytext=(vn * xf, vl * yf),
                arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.65),
                fontsize=6.1, fontweight="bold", color=col, ha=ha_v, va="center",
                bbox=dict(boxstyle="round,pad=0.11", facecolor="#F0FDFA" if is_p else "white", edgecolor=col, lw=0.7 if is_p else 0.55, alpha=0.95),
                zorder=8,
            )
        ax3.scatter([float(df6.loc["EKF", "NMC UDDS RMSE (%)"])], [m_nh["rmse_pct"]], s=62, color="#991B1B", marker="D", edgecolor="white", lw=0.7, zorder=6, label="EKF (No Hyst.)")
        ax3.annotate(
            "", xy=(0.067, 0.055), xytext=(0.067, m_nh["rmse_pct"] * 0.90),
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.25), zorder=7,
        )
        ax3.text(0.082, 0.25, "Mode II\n8.2× Drop", fontsize=6.1, fontweight="bold", color="#991B1B", va="center", ha="left")
        ax3.set_xscale("log")
        ax3.set_yscale("log")
        ax3.set_xlim(0.025, 9.5)
        ax3.set_ylim(0.025, 9.5)
        ax3.set_xlabel("NMC UDDS RMSE (%, log scale)")
        ax3.set_ylabel("LFP UDDS RMSE (%, log scale)")
        ax3.set_title("(c) Cross-Chemistry Parity Map (NMC vs. LFP)", loc="left", fontweight="bold", fontsize=9.2)
        ax3.grid(True, which="both", alpha=0.45)
        style_legend(ax3.legend(loc="lower right", fontsize=6.2))
        save_etran_only(fig, "fig10", etran_dir)

    if need_fig8:
        from models_model_based import AdaptiveEKF, SlidingModeObserver
        data_bias = engine.generate_simulation_data(
            cycle_name="udds", duration=7200, soh=1.0, temp_c=25.0, chemistry="NMC",
            initial_soc=0.95, i_bias=0.25, v_noise_std=0.025, i_noise_std=0.020, seed=77,
        )
        currents, voltages, temps, soc_true = data_bias["current_sensed"], data_bias["v_noisy"], data_bias["temp_c"], data_bias["soc_true"]
        n = len(currents)
        cc_est = np.zeros(n); cc_est[0] = 0.95
        for k in range(1, n):
            eta = 1.0 if currents[k] >= 0.0 else 0.995
            cc_est[k] = np.clip(cc_est[k - 1] - (eta * currents[k] / (3600.0 * 2.00)), 0.0, 1.0)
        mk = lambda: BatteryCellNMC(nominal_capacity_ah=2.00, soh=1.0, temperature_c=25.0, dt=1.0)
        obs_map = {"Coulomb Counting": cc_est}
        for nm, ob in [("EKF", ExtendedKalmanFilter(mk())), ("AEKF", AdaptiveEKF(mk())), ("DEKF", DualExtendedKalmanFilter(mk())), ("SMO", SlidingModeObserver(mk()))]:
            ob.reset(0.95)
            obs_map[nm] = np.array([ob.step(currents[k], voltages[k])[0] for k in range(n)])
        pid_nmc_0 = PhysicsInformedDualKalmanFilter(mk(), nn_model=pidkf_nmc[0])
        pid_nmc_0.reset(0.95)
        obs_map["PIDKF"] = np.array([pid_nmc_0.step(currents[k], voltages[k], temp_c=float(temps[k]))[0] for k in range(n)])

        df7 = pd.read_csv(os.path.join(results_dir, "table7_sensor_corruption.csv")).set_index("Algorithm")
        t_m = data_bias["time"] / 60.0
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 5.8), gridspec_kw={"height_ratios": [1.0, 1.20], "hspace": 0.28})
        ax1.plot(t_m, soc_true * 100.0, label="True SOC", color="#111827", lw=2.1, zorder=8)
        for nm in ["Coulomb Counting", "SMO", "AEKF", "EKF", "DEKF", "PIDKF"]:
            ax1.plot(
                t_m, obs_map[nm] * 100.0, label=nm, color=PALETTE[nm],
                lw=1.8 if nm == "PIDKF" else (0.95 if nm == "SMO" else 1.35),
                alpha=0.45 if nm == "SMO" else 0.94, zorder=7 if nm == "PIDKF" else (2 if nm == "SMO" else 4),
            )
        ax1.set_ylabel("State of Charge (%)")
        ax1.set_title(r"(a) Closed-Loop Rejection vs. Open-Loop Runaway ($+0.25\;\mathrm{A}$ Bias + $25\;\mathrm{mV}$ EMI, 2 h)", loc="left", fontweight="bold")
        ax1.grid(True)
        ax1.set_xlim(0.0, 120.5)
        style_legend(ax1.legend(loc="lower left", ncol=4, fontsize=6.9))

        ax2.axhspan(-2.0, 2.0, color="#16A34A", alpha=0.075, zorder=0)
        ax2.axhline(0.0, color="#111827", ls="--", lw=0.75, zorder=1)
        for nm in ["Coulomb Counting", "SMO", "AEKF", "EKF", "DEKF", "PIDKF"]:
            err = (obs_map[nm] - soc_true) * 100.0
            lbl = f"{nm} ({float(df7.loc[nm, 'RMSE (%)']):.2f}%)"
            ax2.plot(
                t_m, err, label=lbl, color=PALETTE[nm],
                lw=1.8 if nm == "PIDKF" else (0.85 if nm == "SMO" else 1.35),
                alpha=0.38 if nm == "SMO" else 0.94, zorder=7 if nm == "PIDKF" else (2 if nm == "SMO" else 5),
            )
        ax2.annotate(
            "Open-Loop Drift (−24.8%)", xy=(120.0, (obs_map["Coulomb Counting"][-1] - soc_true[-1]) * 100.0),
            xytext=(78.0, -24.2), arrowprops=dict(arrowstyle="->", color=PALETTE["Coulomb Counting"], lw=1.0),
            fontsize=6.9, fontweight="bold", color=PALETTE["Coulomb Counting"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["Coulomb Counting"], lw=0.65, alpha=0.95), zorder=9,
        )

        ax2_ins = add_zoom_inset(ax2, [0.54, 0.64, 0.43, 0.32], xlim=(80.0, 120.0), ylim=(-0.3, 3.1), loc1=3, loc2=4)
        ax2_ins.axhspan(-0.3, 2.0, color="#16A34A", alpha=0.08, zorder=0)
        ax2_ins.axhline(2.0, color="#16A34A", ls=":", lw=0.7)
        for nm in ["AEKF", "DEKF", "EKF", "PIDKF"]:
            ax2_ins.plot(t_m, (obs_map[nm] - soc_true) * 100.0, color=PALETTE[nm], lw=1.35 if nm == "PIDKF" else 1.0)
        ax2_ins.set_xticks([85, 100, 115])
        ax2_ins.set_yticks([0.0, 1.0, 2.0])
        ax2_ins.text(
            0.5, 0.87, "Closed-Loop Band (80–120 min)", transform=ax2_ins.transAxes, ha="center", va="center",
            fontsize=6.0, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#CBD5E1", alpha=0.95, lw=0.5),
        )

        ax2.set_xlabel("Time (minutes)")
        ax2.set_ylabel("SOC Error (%)")
        ax2.set_title("(b) Bias Drift Containment across Closed-Loop Estimators (Bounded vs. Divergent Integration)", loc="left", fontweight="bold")
        ax2.grid(True)
        ax2.set_xlim(0.0, 120.5)
        ax2.set_ylim(-28.0, 26.0)
        style_legend(ax2.legend(loc="lower left", ncol=2, fontsize=6.8))
        save_etran_only(fig, "fig9", etran_dir)


def upgrade_fig11(etran_dir):
    """Fig. 11: 8S pack benchmark showing Lumped, Distributed DEKF, & Distributed PIDKF matching caption."""
    pack = SeriesBatteryPack(num_cells=8, dt=1.0, random_seed=105)
    current_profile = DriveCycles.generate_udds(duration_sec=3600, dt=1.0) + 0.35
    n_steps = len(current_profile)
    cell_v_true = np.zeros((n_steps, 8))
    cell_s_true = np.zeros((n_steps, 8))
    cell_t_true = np.zeros((n_steps, 8))
    v_pack_true = np.zeros(n_steps)
    for k in range(n_steps):
        vp, cv, cs, ct = pack.step(current_profile[k])
        v_pack_true[k] = vp; cell_v_true[k] = cv; cell_s_true[k] = cs; cell_t_true[k] = ct

    rng = np.random.default_rng(99)
    i_sensed = current_profile + rng.normal(0.0, 0.015, n_steps)
    v_pack_noisy = v_pack_true + rng.normal(0.0, 0.025, n_steps)
    cell_v_noisy = cell_v_true + rng.normal(0.0, 0.005, (n_steps, 8))

    macro_cell = BatteryCellNMC(nominal_capacity_ah=2.00, soh=1.0, temperature_c=25.0, dt=1.0)
    ekf_lump = ExtendedKalmanFilter(macro_cell)
    ekf_lump.reset(initial_soc=float(np.mean(cell_s_true[0])))
    soc_lump = np.array([ekf_lump.step(i_sensed[k], v_pack_noisy[k] / 8.0)[0] for k in range(n_steps)])

    w_idx = pack.weakest_cell_idx
    c_d = BatteryCellNMC(nominal_capacity_ah=2.00, soh=1.0, temperature_c=25.0, dt=1.0)
    obs_d = DualExtendedKalmanFilter(c_d, p0_theta=np.diag([1e-2, 1e-3]), q_theta=np.diag([1e-6, 1e-6]))
    obs_d.reset(initial_soc=float(cell_s_true[0, w_idx]))

    nn_nmc, _ = train_residual_compensator("NMC", seed=42, epochs=500)
    c_p = BatteryCellNMC(nominal_capacity_ah=2.00, soh=1.0, temperature_c=25.0, dt=1.0)
    obs_p = PhysicsInformedDualKalmanFilter(c_p, nn_model=nn_nmc, p0_theta=np.diag([0.5, 1e-3]), q_theta=np.diag([1e-5, 1e-7]))
    obs_p.reset(initial_soc=float(cell_s_true[0, w_idx]), t0_c=25.0)

    soc_dekf_w = np.array([obs_d.step(i_sensed[k], cell_v_noisy[k, w_idx])[0] for k in range(n_steps)])
    soc_pid_w = np.array([obs_p.step(i_sensed[k], cell_v_noisy[k, w_idx], temp_c=float(cell_t_true[k, w_idx]))[0] for k in range(n_steps)])

    weak_true = cell_s_true[:, w_idx]
    err_lump = (soc_lump - weak_true) * 100.0
    err_dekf = (soc_dekf_w - weak_true) * 100.0
    err_pid = (soc_pid_w - weak_true) * 100.0
    t_m = np.arange(n_steps) / 60.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.05], "hspace": 0.24})
    ax1.fill_between(t_m, np.min(cell_s_true, axis=1) * 100.0, np.max(cell_s_true, axis=1) * 100.0, color=PALETTE["AEKF"], alpha=0.11, label="8S Cell Dispersion Band")
    for i in range(pack.num_cells):
        is_w = (i == w_idx)
        ax1.plot(
            t_m, cell_s_true[:, i] * 100.0, color=PALETTE["EKF"] if is_w else PALETTE["AEKF"],
            alpha=0.95 if is_w else 0.35, lw=2.0 if is_w else 0.85,
            label="Cell 4 (Weakest)" if is_w else ("Healthy Cells (1–3, 5–8)" if i == 0 else None),
            zorder=5 if is_w else 3,
        )
    ax1.plot(t_m, soc_lump * 100.0, "--", color="#111827", lw=1.6, label="Lumped Macro-Cell Est.", zorder=4)
    ax1.plot(t_m, soc_dekf_w * 100.0, "-.", color=PALETTE["DEKF"], lw=1.45, label="Distributed DEKF (Weakest)", zorder=6)
    ax1.plot(t_m, soc_pid_w * 100.0, ":", color=PALETTE["PIDKF"], lw=2.2, label="Distributed PIDKF (Weakest)", zorder=7)
    ax1.set_ylabel("SOC (%)")
    ax1.set_title("(a) 8S Series Pack Deep-Discharge Spread & Weakest-Cell Tracking", loc="left", fontweight="bold")
    ax1.grid(True)
    ax1.set_xlim(0.0, 60.5)
    ax1.set_ylim(4.5, 50.5)
    style_legend(ax1.legend(loc="upper right", ncol=2, fontsize=7.0, columnspacing=0.9))

    ax2.axhspan(-2.0, 2.0, color="#16A34A", alpha=0.075, label=r"$\pm 2\%$ Corridor", zorder=0)
    ax2.plot(t_m, err_lump, color="#111827", ls="--", lw=1.6, label=f"Lumped Error (Max: {np.max(np.abs(err_lump)):.2f}%)", zorder=4)
    ax2.plot(t_m, err_dekf, color=PALETTE["DEKF"], ls="-.", lw=1.45, label=f"Dist. DEKF Error (Max: {np.max(np.abs(err_dekf)):.2f}%)", zorder=5)
    ax2.plot(t_m, err_pid, color=PALETTE["PIDKF"], ls="-", lw=1.85, label=f"Dist. PIDKF Error (Max: {np.max(np.abs(err_pid)):.2f}%)", zorder=6)
    ax2.axhline(0.0, color="#64748B", ls=":", lw=0.8)
    ax2.axhline(2.0, color="#DC2626", ls="--", lw=0.95, label=r"$\pm 2\%$ Tolerance Bound")
    ax2.axhline(-2.0, color="#DC2626", ls="--", lw=0.95)

    pk_i = int(np.argmax(err_lump))
    ax2.annotate(
        f"Overestimation Hazard (+{err_lump[pk_i]:.2f}% Peak)\n(Overdischarge / Cu Dissolution Risk)",
        xy=(t_m[pk_i], err_lump[pk_i]), xytext=(48.2, 5.25),
        arrowprops=dict(arrowstyle="->", color=PALETTE["EKF"], lw=1.05),
        fontsize=6.6, color=PALETTE["EKF"], fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["EKF"], alpha=0.96, lw=0.7),
    )
    ax2.set_xlabel("Time (minutes)")
    ax2.set_ylabel("Error on Weakest Cell (%)")
    ax2.set_title("(b) Estimation Error on the Limiting (Weakest) Cell", loc="left", fontweight="bold")
    ax2.grid(True)
    ax2.set_ylim(-4.9, 7.8)
    style_legend(ax2.legend(loc="upper left", ncol=2, fontsize=6.2, columnspacing=0.60, handlelength=1.25))
    save_etran_only(fig, "fig12", etran_dir)


def main():
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results_dir = os.path.join(ws_root, "results")
    etran_dir = os.path.join(ws_root, "submission_etransportation")
    req = set(sys.argv[1:]) if len(sys.argv) > 1 else {f"fig{i}" for i in range(4, 15)}

    if "fig5" in req:
        upgrade_fig4(results_dir, etran_dir)
    if "fig6" in req:
        upgrade_fig5(results_dir, etran_dir)
    if "fig8" in req:
        upgrade_fig7(results_dir, etran_dir)
    if "fig11" in req:
        upgrade_fig10(etran_dir)
    if "fig13" in req:
        upgrade_fig12(results_dir, etran_dir)
    if "fig14" in req:
        upgrade_fig13(results_dir, etran_dir)
    if "fig4" in req or "fig7" in req:
        upgrade_fig3_and_fig6(etran_dir, need_fig3=("fig4" in req), need_fig6=("fig7" in req))
    if "fig9" in req or "fig10" in req:
        upgrade_fig8_and_fig9(results_dir, etran_dir, need_fig8=("fig9" in req), need_fig9=("fig10" in req))
    if "fig12" in req:
        upgrade_fig11(etran_dir)


if __name__ == "__main__":
    main()
