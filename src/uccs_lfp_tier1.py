"""
Tier 1 Public LiFePO4 (LFP) Experimental Validation Runner
eTransportation (Elsevier) Branch

Evaluates zero-leakage SOC estimation on real Arbin BT2000 & Cincinnati Sub-Zero
thermal-chamber tests of commercial A123 ANR26650M1-B (2.58 Ah) LFP cylindrical
cells from the University of Colorado Colorado Springs (UCCS) dataset
(Kawakita de Souza, Plett & Trimboli, Mendeley Data DOI: 10.17632/p8kf893yv3.1):

- Strict Batch A Calibration & Training (Cell A002 ONLY):
  * Equilibrium OCV PCHIP & hysteresis magnitude from OCVdata/A002_OCV_P25.mat
  * Step-anchored 2-RC + ZOH hysteresis identification on DYNdata/A002_DYN_50_P25.mat
  * Causal residual compensation MLP + neural baselines trained on Batch A A002
    dynamic schedules at 25 degC, +5 degC, and -5 degC (zero target leakage)
- Strict Held-Out Batch B Evaluation across 7 unseen EV profiles, cells, & temps:
  1. A002 UDDS (25 degC, 12C regenerative braking peaks across flat plateau)
  2. A004 HwyCol (25 degC, unseen physical cell, US highway schedule)
  3. A004 NYCC (30 degC, unseen physical cell, urban stop-and-go cycle)
  4. A003 Dynamic (25 degC, unseen reduced-capacity cell Q_act = 2.015 Ah / 78.2%)
  5. A002 Dynamic (+35 degC, unseen warm chamber temperature)
  6. A002 Dynamic (+15 degC, unseen cool chamber temperature)
  7. A002 Dynamic (-15 degC, unseen sub-zero freeze with 7.1x R0 surge)
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.signal import lfilter
from scipy.special import erf
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models_model_based import (
    ExtendedKalmanFilter,
    AdaptiveEKF,
    DualExtendedKalmanFilter,
    SlidingModeObserver,
)
from models_data_driven import BiLSTMAttentionSOC
from models_physics_informed import PINNSOCModel, PhysicsInformedLoss
from pidkf_hybrid import PIDKFv14Observer, train_sync_mlp
from pub_style import PALETTE, add_zoom_inset, apply_pub_style, style_legend


UCCS_LFP_DIR = os.environ.get(
    "UCCS_LFP_DIR",
    r"D:\bách khoa Đà Nẵng\nghiencuukhoahoc\baotri\data\UCCS_A123_LFP",
)


class EmpiricalLFPCell:
    """Calibrated 25 degC nominal LFP cell with LUT-accelerated PCHIP OCV & derivative."""

    def __init__(self, knots, veq_knots, q_nominal, r0, r1, c1, r2, c2, m0_hyst, beta_hyst, eta_c=0.992):
        self.chemistry = "LFP"
        self.q_nominal = float(q_nominal)
        self.r0_base = float(r0)
        self.r1_base = float(r1)
        self.c1_base = float(c1)
        self.r2_base = float(r2)
        self.c2_base = float(c2)
        self.m0_hyst = float(m0_hyst)
        self.beta_hyst = float(beta_hyst)
        self.eta_c = float(eta_c)
        self.dt = 1.0

        self.pchip = PchipInterpolator(knots, veq_knots)
        self.dpchip = self.pchip.derivative()
        zg = np.linspace(0.0, 1.0, 2001)
        self.ocv_lut = self.pchip(zg)
        self.docv_lut = np.maximum(0.045, self.dpchip(zg))

    def get_eta(self, current_a):
        return 1.0 if current_a >= 0.0 else self.eta_c

    def get_ocv(self, soc):
        x = float(np.clip(soc, 0.0, 1.0)) * 2000.0
        idx = min(int(x), 1999)
        f = x - idx
        return float(self.ocv_lut[idx] * (1.0 - f) + self.ocv_lut[idx + 1] * f)

    def get_docv_dsoc(self, soc):
        x = float(np.clip(soc, 0.0, 1.0)) * 2000.0
        idx = min(int(x), 1999)
        f = x - idx
        return float(self.docv_lut[idx] * (1.0 - f) + self.docv_lut[idx + 1] * f)


def load_ocv_and_calibrate_a002(data_root):
    """Calibrate OCV, hysteresis M0, and 2-RC parameters strictly from Batch A A002 @ 25 degC."""
    ocv_mat = sio.loadmat(os.path.join(data_root, "OCVdata", "A002_OCV_P25.mat"), squeeze_me=True, struct_as_record=False)["OCVData"]
    s1_o, s3_o = ocv_mat.script1, ocv_mat.script3
    q_nom = float(s1_o.disAh[-1])
    z_d = 1.0 - s1_o.disAh / q_nom
    idx_d = np.argsort(z_d)
    z_c = s3_o.chgAh / float(s3_o.chgAh[-1])
    idx_c = np.argsort(z_c)

    knots = np.linspace(0.0, 1.0, 101)
    vd_k = np.interp(knots, z_d[idx_d], s1_o.voltage[idx_d])
    vc_k = np.interp(knots, z_c[idx_c], s3_o.voltage[idx_c])
    veq_k = 0.5 * (vc_k + vd_k)
    veq_k[-1] = max(veq_k[-1], 3.580)
    for j in range(1, len(veq_k)):
        veq_k[j] = max(veq_k[j], veq_k[j - 1] + 1e-4)

    pchip_ocv = PchipInterpolator(knots, veq_k)

    # Calibrate 2-RC + ZOH hysteresis strictly on Batch A A002_DYN_50_P25.mat (25 degC)
    dd = sio.loadmat(os.path.join(data_root, "DYNdata", "A002_DYN_50_P25.mat"), squeeze_me=True, struct_as_record=False)["DYNData"]
    s1, s2, s3 = dd.script1, dd.script2, dd.script3
    eta_p = float((s1.disAh[-1] + s2.disAh[-1] + s3.disAh[-1]) / (s1.chgAh[-1] + s2.chgAh[-1] + s3.chgAh[-1]))
    q_c = float((s1.disAh[-1] + s2.disAh[-1]) - eta_p * (s1.chgAh[-1] + s2.chgAh[-1]))
    i_cal = np.asarray(s1.current, dtype=float)
    v_cal = np.asarray(s1.voltage, dtype=float)
    z_cal = np.clip(1.0 - (s1.disAh - eta_p * s1.chgAh) / q_c, 0.0, 1.0)

    di_c = np.diff(i_cal)
    dv_c = np.diff(v_cal)
    big = np.abs(di_c) > 2.0
    r0_b = float(np.median(-dv_c[big] / di_c[big]))

    beta_b = 25.0
    vh_u = np.zeros_like(i_cal)
    vh_u[0] = -1.0
    ah_c = np.exp(-beta_b * np.abs(i_cal) / (3600.0 * q_nom))
    sg_c = np.where(i_cal > 0.0, 1.0, -1.0)
    for k in range(1, len(i_cal)):
        vh_u[k] = ah_c[k - 1] * vh_u[k - 1] + (1.0 - ah_c[k - 1]) * sg_c[k - 1] if abs(i_cal[k - 1]) > 1e-5 else vh_u[k - 1]

    vocv_c = pchip_ocv(z_cal)
    mask_c = (z_cal > 0.15) & (z_cal < 0.95)

    def _res(p):
        r1, t1, r2, t2, m0 = p
        e1, e2 = np.exp(-1.0 / t1), np.exp(-1.0 / t2)
        u1 = lfilter([r1 * (1.0 - e1)], [1.0, -e1], i_cal)
        u2 = lfilter([r2 * (1.0 - e2)], [1.0, -e2], i_cal)
        return ((vocv_c - m0 * vh_u - u1 - u2 - i_cal * r0_b) - v_cal)[mask_c]

    opt = least_squares(
        _res,
        [0.004, 12.0, 0.006, 90.0, 0.018],
        bounds=([0.001, 2.0, 0.001, 25.0, 0.008], [0.012, 40.0, 0.015, 200.0, 0.025]),
    )
    r1_b, t1_b, r2_b, t2_b, m0_b = opt.x
    rms_mv = float(np.sqrt(2.0 * opt.cost / np.sum(mask_c))) * 1000.0
    print(
        f"[UCCS Batch A Calibrated A002 LFP @ 25C] Q_nom={q_nom:.3f} Ah, R0={r0_b*1000:.2f} mOhm, "
        f"R1={r1_b*1000:.2f} mOhm (tau1={t1_b:.1f}s), R2={r2_b*1000:.2f} mOhm (tau2={t2_b:.1f}s), "
        f"M0={m0_b*1000:.2f} mV, Fit RMS={rms_mv:.2f} mV"
    )

    cell = EmpiricalLFPCell(knots, veq_k, q_nom, r0_b, r1_b, t1_b / r1_b, r2_b, t2_b / r2_b, m0_b, beta_b)
    ocv_curves = {"z_grid": np.linspace(0.0, 1.0, 201)}
    ocv_curves["vd"] = np.interp(ocv_curves["z_grid"], z_d[idx_d], s1_o.voltage[idx_d])
    ocv_curves["vc"] = np.interp(ocv_curves["z_grid"], z_c[idx_c], s3_o.voltage[idx_c])
    ocv_curves["veq"] = pchip_ocv(ocv_curves["z_grid"])
    return cell, ocv_curves


def load_dyn_traj(data_root, filename, temp_c):
    dd = sio.loadmat(os.path.join(data_root, "DYNdata", filename), squeeze_me=True, struct_as_record=False)["DYNData"]
    s1, s2, s3 = dd.script1, dd.script2, dd.script3
    eta = float((s1.disAh[-1] + s2.disAh[-1] + s3.disAh[-1]) / (s1.chgAh[-1] + s2.chgAh[-1] + s3.chgAh[-1]))
    q_tot = float((s1.disAh[-1] + s2.disAh[-1]) - eta * (s1.chgAh[-1] + s2.chgAh[-1]))
    act = int(np.where(np.abs(s1.current) > 0.01)[0][-1]) + 1
    ik = np.asarray(s1.current[:act], dtype=float)
    vk = np.asarray(s1.voltage[:act], dtype=float)
    zk = np.clip(1.0 - (s1.disAh[:act] - eta * s1.chgAh[:act]) / q_tot, 0.0, 1.0)
    tk = np.full_like(vk, float(temp_c))
    return ik, vk, zk, tk, q_tot


def load_misc_traj(data_root, filename, q_true=None):
    d = sio.loadmat(os.path.join(data_root, "Miscellaneous", filename), squeeze_me=True, struct_as_record=False)["Data"]
    tr = np.asarray(d.time, dtype=float)
    tg = np.arange(tr[0], tr[-1], 1.0)
    gi = np.clip(np.searchsorted(tr, tg, side="right") - 1, 0, len(tr) - 1)
    net = d.disAh - 0.992 * d.chgAh
    ik = -np.asarray(d.current, dtype=float)[gi]
    vk = np.asarray(d.voltage, dtype=float)[gi]
    ts = getattr(d, "Ts1", getattr(d, "Ts", np.full_like(tr, 25.0)))
    tk = np.asarray(ts, dtype=float)[gi]
    q_tot = float(net[-1]) if q_true is None else float(q_true)
    zk = np.clip(1.0 - net[gi] / q_tot, 0.0, 1.0)
    act = int(np.where(np.abs(ik) > 0.01)[0][-1]) + 1
    return ik[:act], vk[:act], zk[:act], tk[:act], q_tot


def _extract_np_mlp(pm):
    sd = pm.state_dict()
    w1, b1 = sd["net.0.weight"].numpy(), sd["net.0.bias"].numpy()
    w2, b2 = sd["net.2.weight"].numpy(), sd["net.2.bias"].numpy()
    w3, b3 = sd["net.4.weight"].numpy(), sd["net.4.bias"].numpy()
    k0, k1, imax, sc = pm.kappa_0, pm.kappa_1, pm.i_max, pm.scale_out

    def fwd(feat_vec, ik):
        z1 = w1 @ feat_vec + b1
        h1 = 0.5 * z1 * (1.0 + erf(z1 / 1.41421356237))
        z2 = w2 @ h1 + b2
        h2 = 0.5 * z2 * (1.0 + erf(z2 / 1.41421356237))
        raw = float((w3 @ h2 + b3)[0]) * sc
        vmax = k0 + k1 * min(abs(ik), imax)
        c = float(np.clip(raw, -vmax, vmax))
        if abs(ik) > 0.010 and (ik * c) > 0.0:
            return 0.0
        return c

    return fwd


def _arrhenius_excess_gate(temp_c, current_a, q_nominal):
    """
    Physically consistent Arrhenius excess-overpotential gate in [0, 1].
    Cold dissipative polarization decays for T > 25 degC unless high-rate (>0.8C)
    Butler-Volmer kinetic saturation persists below 30 degC.
    """
    t_gate = float(np.clip((25.0 - float(temp_c)) / 5.0, 0.0, 1.0))
    c_rate = abs(float(current_a)) / float(q_nominal)
    c_gate = float(np.clip((c_rate - 0.8) / 0.8, 0.0, 1.0)) * float(np.clip((30.0 - float(temp_c)) / 4.0, 0.0, 1.0))
    return max(t_gate, c_gate)


def _make_uccs_pidkf(cell, fn=None):
    return PIDKFv14Observer(
        cell,
        nn_fwd=fn,
        decouple_pol=True,
        sp_min=0.25,
        alpha_2p_mult=3.0,
        use_secant=False,
        i_bv=1.0 * cell.q_nominal,
        p0_z_25=1e-3,
        p0_z_cold=2e-4,
        q_z_25=1e-6,
        q_z_cold=1e-8,
        r_v=1e-2,
        sigma_nn=0.0 if fn is None else 0.012,
        p0_theta=np.diag([0.3, 0.5, 2e-4]),
        q_theta=np.diag([1e-5, 3e-5, 2e-8]),
        r_theta=1e-2,
        qz_2p_25=5e-8,
        qz_2p_cold=1.5e-8,
        kappa_2p=2.4,
        k_dep=2.5,
        z_dep=0.04,
        rth_dep_mult=4.0,
    )


def measure_step_r0_vs_temp(data_root):
    records = [
        (+35.0, os.path.join(data_root, "DYNdata", "A002_DYN_05_P35.mat"), "DYNData", 1.0),
        (+25.0, os.path.join(data_root, "DYNdata", "A002_DYN_50_P25.mat"), "DYNData", 1.0),
        (+15.0, os.path.join(data_root, "DYNdata", "A002_DYN_10_P15.mat"), "DYNData", 1.0),
        (+5.0, os.path.join(data_root, "DYNdata", "A002_DYN_10_P05.mat"), "DYNData", 1.0),
        (-5.0, os.path.join(data_root, "DYNdata", "A002_DYN_15_N05.mat"), "DYNData", 1.0),
        (-15.0, os.path.join(data_root, "DYNdata", "A002_DYN_15_N15.mat"), "DYNData", 1.0),
    ]
    temps, r0s = [], []
    for t_c, fpath, key, flip in records:
        m = sio.loadmat(fpath, squeeze_me=True, struct_as_record=False)[key]
        s = m.script1 if hasattr(m, "script1") else m
        di = np.diff(flip * s.current)
        dv = np.diff(s.voltage)
        big = np.abs(di) > 2.0
        temps.append(t_c)
        r0s.append(float(np.median(-dv[big] / di[big]) * 1000.0))
    return np.array(temps), np.array(r0s)


def run_uccs_lfp_benchmark():
    if not os.path.isdir(UCCS_LFP_DIR):
        raise FileNotFoundError(f"UCCS A123 LFP dataset directory not found: {UCCS_LFP_DIR}")

    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results_dir = os.path.join(ws_root, "results")
    os.makedirs(results_dir, exist_ok=True)

    cell, ocv_curves = load_ocv_and_calibrate_a002(UCCS_LFP_DIR)

    p0x_h = np.diag([1e-3, 1e-4, 1e-4, 1e-8])
    qx_h = np.diag([1e-6, 1e-5, 1e-5, 1e-12])
    p0_th_dekf = np.diag([5e-4, 2e-4])
    q_th_dekf = np.diag([5e-8, 2e-8])
    p0_th_pid = np.diag([1e-3, 1e-5])
    q_th_pid = np.diag([1e-7, 1e-9])
    r_v = 1e-2

    # 1. Batch A Training strictly on Cell A002 calibration runs (25C, +5C, -5C)
    uccs_trajs = []
    b_X, b_Y, p_X, p_S = [], [], [], []
    seq_len = 30
    train_specs = [
        ("A002_DYN_50_P25.mat", 25.0),
        ("A002_DYN_10_P05.mat", 5.0),
        ("A002_DYN_15_N05.mat", -5.0),
    ]
    for tr_f, tr_t in train_specs:
        ik, vk, zk, tk, _ = load_dyn_traj(UCCS_LFP_DIR, tr_f, tr_t)
        uccs_trajs.append((ik, vk, zk, tk, True))

        dv_dt = np.diff(vk, prepend=vk[0])
        fb = np.stack([ik / 10.0, (vk - 3.25) / 0.40, (tk - 25.0) / 25.0], axis=-1)
        fp = np.stack([ik / 10.0, (vk - 3.25) / 0.40, (tk - 25.0) / 25.0, dv_dt / 0.05, np.ones_like(ik)], axis=-1)
        for j in range(0, len(ik) - seq_len, 40):
            b_X.append(fb[j : j + seq_len])
            b_Y.append(zk[j + seq_len - 1])
            p_X.append(fp[j : j + seq_len])
            p_S.append(zk[j : j + seq_len])

    BX = torch.tensor(np.array(b_X, dtype=np.float32))
    BY = torch.tensor(np.array(b_Y, dtype=np.float32))
    PX = torch.tensor(np.array(p_X, dtype=np.float32))
    PS = torch.tensor(np.array(p_S, dtype=np.float32))

    seeds = (42, 43, 44, 45, 46)
    u_fwds = train_sync_mlp(
        lambda fn=None: _make_uccs_pidkf(cell, fn),
        uccs_trajs,
        cell,
        seeds,
        kappa_0=0.025,
        kappa_1=0.055,
        i_max=8.0,
        scale_out=0.30,
        lr=1.2e-2,
        epochs=350,
        clip_y=0.30,
        stride=5,
        min_soc=-1.0,
        cosine=True,
    )
    bilstm_models, pinn_models = [], []
    mse = nn.MSELoss()

    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)

        bm = BiLSTMAttentionSOC(input_dim=3, hidden_dim=32, num_layers=1)
        opt_b = optim.AdamW(bm.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(25):
            perm = np.random.permutation(len(BX))[:240]
            for ix in range(0, len(perm), 40):
                sub = perm[ix : ix + 40]
                opt_b.zero_grad()
                l = mse(bm(BX[sub]), BY[sub])
                l.backward()
                opt_b.step()
        bm.eval()
        bilstm_models.append(bm)

        pnn = PINNSOCModel(input_dim=5, h1=64, h2=64, h3=32)
        opt_p = optim.AdamW(pnn.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(25):
            perm = np.random.permutation(len(PX))[:240]
            for ix in perm[:30]:
                opt_p.zero_grad()
                sp, _ = pnn(PX[ix])
                l = mse(sp, PS[ix])
                l.backward()
                opt_p.step()
        pnn.eval()
        pinn_models.append(pnn)

    # 2. Held-Out Batch B Evaluation across 8 unseen EV & thermal chamber scenarios
    eval_specs = [
        ("A002 UDDS (25C, 12C Regen)", "misc", "A002_UDDS_P25.mat", cell.q_nominal),
        ("A004 FSAE (25C, Unseen Race)", "misc", "A004_DYN_P25_FSAE.mat", None),
        ("A004 HwyCol (25C, Unseen Cell)", "misc", "A004_DYN_P25_HwyCol.mat", None),
        ("A004 NYCC (30C, Unseen Urban)", "misc", "A004_DYN_P30_NYCC.mat", None),
        ("A003 Dynamic (25C, 78.2% Cap)", "dyn", "A003_DYN_25_P25.mat", 25.0),
        ("A002 Dynamic (+35C, Unseen Hot)", "dyn", "A002_DYN_05_P35.mat", 35.0),
        ("A002 Dynamic (+15C, Unseen Cool)", "dyn", "A002_DYN_10_P15.mat", 15.0),
        ("A002 Dynamic (-15C, Freeze)", "dyn", "A002_DYN_15_N15.mat", -15.0),
    ]

    rx_eff = r_v + 0.012**2 + 0.002**2
    rth_eff = r_v + 0.012**2
    rows = []
    udds_plot_data = {}

    for lbl, kind, fname, param in eval_specs:
        if kind == "misc":
            ik, vk, zk, tk, qt = load_misc_traj(UCCS_LFP_DIR, fname, q_true=param)
        else:
            ik, vk, zk, tk, qt = load_dyn_traj(UCCS_LFP_DIR, fname, temp_c=param)

        n = len(ik)
        ekf3 = ExtendedKalmanFilter(cell, use_hysteresis=False, p0_cov=np.diag([1e-3, 1e-4, 1e-4]), r_cov=r_v)
        ekf3.reset(zk[0], p_diag=[1e-3, 1e-4, 1e-4])
        ekf4 = ExtendedKalmanFilter(cell, use_hysteresis=True, p0_cov=p0x_h, q_cov=qx_h, r_cov=r_v)
        ekf4.reset(zk[0])
        ekf4.x[3, 0] = -cell.m0_hyst
        ekf4.P = p0x_h.copy()
        aekf4 = AdaptiveEKF(cell, use_hysteresis=True, p0_cov=p0x_h, q_cov=qx_h, r_cov=r_v)
        aekf4.reset(zk[0])
        aekf4.x[3, 0] = -cell.m0_hyst
        aekf4.P = p0x_h.copy()
        dekf4 = DualExtendedKalmanFilter(cell, use_hysteresis=True, p0_x=p0x_h, q_x=qx_h, r_x=r_v, p0_theta=p0_th_dekf, q_theta=q_th_dekf)
        dekf4.reset(zk[0])
        dekf4.x[3, 0] = -cell.m0_hyst
        dekf4.P_x = p0x_h.copy()
        smo = SlidingModeObserver(cell)
        smo.reset(zk[0])

        z3, z4, za, zd, zs = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
        for k in range(n):
            ii, vv = ik[k], vk[k]
            z3[k] = ekf3.step(ii, vv)[0]
            z4[k] = ekf4.step(ii, vv)[0]
            za[k] = aekf4.step(ii, vv)[0]
            zd[k] = dekf4.step(ii, vv)[0]
            zs[k] = smo.step(ii, vv)[0]

        p_rmses, p_maxes = [], []
        zp_runs = []
        for fn_mlp in u_fwds:
            ob = _make_uccs_pidkf(cell, fn_mlp)
            ob.reset(zk[0], t0_c=tk[0], vh0=-cell.m0_hyst)
            zp = np.array([ob.step(ik[k], vk[k], tk[k])[0] for k in range(n)])
            err_p = (zp - zk) * 100.0
            p_rmses.append(float(np.sqrt(np.mean(err_p**2))))
            p_maxes.append(float(np.max(np.abs(err_p))))
            zp_runs.append(zp)

        fb = np.stack([ik / 10.0, (vk - 3.25) / 0.40, (tk - 25.0) / 25.0], axis=-1)
        X_bw = torch.tensor(np.array([fb[j - seq_len + 1 : j + 1] for j in range(seq_len - 1, n)], dtype=np.float32))
        bi_rmses = []
        with torch.no_grad():
            for bm in bilstm_models:
                sp = np.full(n, zk[0])
                sp[seq_len - 1 :] = bm(X_bw).numpy()
                bi_rmses.append(float(np.sqrt(np.mean(((sp - zk) * 100.0) ** 2))))

        dv_dt = np.diff(vk, prepend=vk[0])
        fp = np.stack([ik / 10.0, (vk - 3.25) / 0.40, (tk - 25.0) / 25.0, dv_dt / 0.05, np.ones_like(ik)], axis=-1)
        X_pt = torch.tensor(fp, dtype=torch.float32)
        pi_rmses = []
        with torch.no_grad():
            for pnn in pinn_models:
                sp, _ = pnn(X_pt)
                pi_rmses.append(float(np.sqrt(np.mean(((sp.numpy() - zk) * 100.0) ** 2))))

        rm = lambda a: float(np.sqrt(np.mean(((a - zk) * 100.0) ** 2)))
        rows.append({
            "Test Cell & Schedule": lbl,
            "Q_usable (Ah)": round(qt, 3),
            "EKF (No Hyst.) (%)": round(rm(z3), 3),
            "EKF (4-St. Hyst.) (%)": round(rm(z4), 3),
            "AEKF (%)": round(rm(za), 3),
            "DEKF (%)": round(rm(zd), 3),
            "SMO (%)": round(rm(zs), 3),
            "BiLSTM-Attn (%)": f"{np.mean(bi_rmses):.3f} +/- {np.std(bi_rmses):.3f}",
            "PINN-SOC (%)": f"{np.mean(pi_rmses):.3f} +/- {np.std(pi_rmses):.3f}",
            "PIDKF RMSE (%)": f"{np.mean(p_rmses):.3f} +/- {np.std(p_rmses):.3f}",
            "PIDKF MaxE (%)": round(float(np.mean(p_maxes)), 3),
        })

        if "UDDS" in lbl:
            zp_arr = np.array(zp_runs)
            udds_plot_data = {
                "t_min": np.arange(n) / 60.0,
                "ik": ik,
                "zk": zk,
                "z3": z3,
                "z4": z4,
                "zd": zd,
                "zp": zp_arr[0],
                "zp_mean": np.mean(zp_arr, axis=0),
                "zp_std": np.std(zp_arr, axis=0),
                "rmse_3": rm(z3),
                "rmse_4": rm(z4),
                "rmse_d": rm(zd),
                "rmse_p": float(np.mean(p_rmses)),
                "sd_p": float(np.std(p_rmses)),
            }

    df = pd.DataFrame(rows)
    csv_path = os.path.join(results_dir, "tier1_uccs_lfp_ev.csv")
    df.to_csv(csv_path, index=False)
    print("\n=== TIER 1 REAL LFP EV VALIDATION: UCCS A123 ANR26650M1-B ===")
    print(df.to_string(index=False))

    # 3. Generate Publication Figure 14 (results/, manuscript/, submission_etransportation/ ONLY!)
    plot_fig14(ws_root, results_dir, ocv_curves, udds_plot_data, df)
    return df


def _parse_mean_sd(series):
    """Extract float arrays of means and SDs from 'mean +/- sd' strings."""
    means, sds = [], []
    for item in series:
        parts = str(item).split(" +/- ")
        means.append(float(parts[0]))
        sds.append(float(parts[1]) if len(parts) > 1 else 0.0)
    return np.array(means), np.array(sds)


def _draw_axis_break(ax_top, ax_bot, d=0.008):
    """Draw matching diagonal axis break slashes across left and right spines."""
    kw_top = dict(transform=ax_top.transAxes, color="#1F2937", clip_on=False, lw=1.0)
    kw_bot = dict(transform=ax_bot.transAxes, color="#1F2937", clip_on=False, lw=1.0)
    dy = d * 2.1
    ax_top.plot((-d * 0.55, d * 0.55), (-dy, dy), **kw_top)
    ax_top.plot((1 - d * 0.55, 1 + d * 0.55), (-dy, dy), **kw_top)
    ax_bot.plot((-d * 0.55, d * 0.55), (1 - dy * 0.44, 1 + dy * 0.44), **kw_bot)
    ax_bot.plot((1 - d * 0.55, 1 + d * 0.55), (1 - dy * 0.44, 1 + dy * 0.44), **kw_bot)


def plot_fig14(ws_root, results_dir, ocv_curves, udds_plot_data, df):
    """Build flagship Figure 14 with plateau zoom, synchronized 12C current, and broken-axis bars."""
    apply_pub_style()
    temps_r0, vals_r0 = measure_step_r0_vs_temp(UCCS_LFP_DIR)

    fig = plt.figure(figsize=(12.2, 8.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.25], hspace=0.33, wspace=0.23)

    # Panel (a): Measured C/30 LFP Hysteresis Envelope + Plateau Zoom + Cold R0(T)
    ax1 = fig.add_subplot(gs[0, 0])
    zg_p = ocv_curves["z_grid"] * 100.0
    ax1.axvspan(20, 80, color="#ECFEFF", alpha=0.80, zorder=0, label="20–80% Plateau (94.9 mV span)")
    ax1.axvline(20, color="#94A3B8", ls=":", lw=0.85, zorder=1)
    ax1.axvline(80, color="#94A3B8", ls=":", lw=0.85, zorder=1)
    ax1.plot(zg_p, ocv_curves["vc"], color="#2563EB", lw=1.60, label=r"Measured $C/30$ Charge OCV")
    ax1.plot(zg_p, ocv_curves["veq"], color="#0F766E", ls="--", lw=1.50, label=r"Calibrated Equilibrium $V_{\mathrm{ocv}}(z)$")
    ax1.plot(zg_p, ocv_curves["vd"], color="#DC2626", lw=1.60, label=r"Measured $C/30$ Discharge OCV")
    ax1.fill_between(zg_p, ocv_curves["vd"], ocv_curves["vc"], color="#99F6E4", alpha=0.40, zorder=2)
    ax1.set_xlabel("State of Charge, SOC (%)")
    ax1.set_ylabel("Terminal Potential (V)")
    ax1.set_title(r"(a) Measured ANR26650 OCV Hysteresis & Cold $R_0$", loc="left", fontweight="bold", fontsize=10.0)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(2.48, 3.70)
    ax1.grid(True)
    style_legend(ax1.legend(loc="upper left", fontsize=6.6))

    # Plateau Zoom Inset placed cleanly in open space below the 3.20 V plateau
    ax_pz = add_zoom_inset(ax1, [0.12, 0.12, 0.34, 0.35], xlim=(42.0, 62.0), ylim=(3.268, 3.368), loc1=2, loc2=1, fc="#FFFFFF")
    ax_pz.plot(zg_p, ocv_curves["vc"], color="#2563EB", lw=1.45)
    ax_pz.plot(zg_p, ocv_curves["veq"], color="#0F766E", ls="--", lw=1.35)
    ax_pz.plot(zg_p, ocv_curves["vd"], color="#DC2626", lw=1.45)
    ax_pz.fill_between(zg_p, ocv_curves["vd"], ocv_curves["vc"], color="#99F6E4", alpha=0.45)
    vc50 = float(np.interp(50.0, zg_p, ocv_curves["vc"]))
    vd50 = float(np.interp(50.0, zg_p, ocv_curves["vd"]))
    ax_pz.annotate("", xy=(47.5, vc50), xytext=(47.5, vd50), arrowprops=dict(arrowstyle="<->", color="#0F172A", lw=0.85))
    ax_pz.text(
        52.5, 0.5 * (vc50 + vd50) + 0.008, f"{(vc50 - vd50) * 1000.0:.1f} mV",
        fontsize=5.8, fontweight="bold", color="#0F766E", va="center", ha="left",
        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88), zorder=6,
    )
    ax_pz.text(0.05, 0.88, "Plateau Zoom (42–62%)", transform=ax_pz.transAxes, fontsize=6.0, fontweight="bold", color="#0F172A")
    ax_pz.set_xticks([45, 55])
    ax_pz.set_yticks([3.28, 3.32, 3.36])
    ax_pz.tick_params(labelsize=6.1, pad=1.5)

    # Sub-Zero Pulse R0(T) Inset
    axin = ax1.inset_axes([0.58, 0.12, 0.39, 0.35])
    axin.fill_between(temps_r0, 0.0, vals_r0, color="#EDE9FE", alpha=0.55)
    axin.plot(temps_r0, vals_r0, "o-", color="#6D28D9", lw=1.55, ms=4.0)
    r0_min = float(np.min(vals_r0))
    axin.axhline(r0_min, color="#94A3B8", ls=":", lw=0.85)
    axin.set_xlabel(r"$T$ ($^\circ$C)", fontsize=6.5, labelpad=1.5)
    axin.set_ylabel(r"$R_0$ (m$\Omega$)", fontsize=6.5, labelpad=1.5)
    axin.set_title(r"Pulse $R_0$ (7.1$\times$ @ $-15^\circ$C)", fontsize=6.4, fontweight="bold", pad=2.5)
    axin.set_ylim(2.0, 78.0)
    axin.set_xticks([-15, 5, 25, 35])
    axin.tick_params(labelsize=6.1, pad=1.5)
    axin.grid(True, linestyle=":", alpha=0.7)
    axin.annotate(f"{vals_r0[-1]:.1f}", (temps_r0[-1], vals_r0[-1]), textcoords="offset points", xytext=(7, -3), fontsize=6.2, fontweight="bold", color="#6D28D9")
    axin.annotate(f"{r0_min:.1f} m$\\Omega$", (temps_r0[1], vals_r0[1]), textcoords="offset points", xytext=(-4, 13), ha="center", fontsize=6.0, fontweight="bold", color="#475569")

    # Panel (b): Synchronized 12C Regen UDDS Current + 5-Seed Plateau SOC Error Ribbon
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[0.35, 1.0], hspace=0.07)
    ax2_i = fig.add_subplot(gs_b[0, 0])
    ax2 = fig.add_subplot(gs_b[1, 0], sharex=ax2_i)

    t_m = udds_plot_data["t_min"]
    ik_u = udds_plot_data["ik"]
    zk_u = udds_plot_data["zk"]

    ax2_i.plot(t_m, ik_u, color="#334155", lw=0.72)
    ax2_i.fill_between(t_m, ik_u, 0.0, where=(ik_u < 0.0), color="#3B82F6", alpha=0.32)
    ax2_i.axhline(0.0, color="#64748B", ls=":", lw=0.6)
    ax2_i.set_ylabel("I (A)", fontsize=8.4)
    ax2_i.set_ylim(-36.0, 22.0)
    ax2_i.set_yticks([-30, 0, 15])
    ax2_i.tick_params(labelbottom=False, labelsize=7.4)
    ax2_i.grid(True)
    ax2_i.set_title(r"(b) Real 12C Regen UDDS Excitation & Plateau Error (25$^\circ$C)", loc="left", fontweight="bold", fontsize=10.0)
    ax2_i.text(
        4.0, -25.0, "12C Regen Peaks (−30 A)", fontsize=6.2, fontweight="bold", color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.6, alpha=0.95),
    )

    err_p_mean = (udds_plot_data["zp_mean"] - zk_u) * 100.0
    err_p_std = udds_plot_data["zp_std"] * 100.0
    ax2.axhspan(-2.0, 2.0, color="#DCFCE7", alpha=0.55, zorder=0)
    ax2.axhline(2.0, color="#16A34A", ls=":", lw=0.80, zorder=1)
    ax2.axhline(-2.0, color="#16A34A", ls=":", lw=0.80, zorder=1)
    ax2.axhline(0.0, color="#111827", ls="--", lw=0.75, zorder=2)
    ax2.text(3.0, 1.42, "±2% BMS Target", fontsize=6.4, fontweight="bold", color="#15803D")
    ax2.plot(t_m, (udds_plot_data["z3"] - zk_u) * 100.0, color=PALETTE["EKF"], lw=1.35, label=f"EKF (3-St. No Hyst.: {udds_plot_data['rmse_3']:.2f}%)")
    ax2.plot(t_m, (udds_plot_data["z4"] - zk_u) * 100.0, color="#0284C7", lw=1.35, label=f"EKF (4-St. Hyst.: {udds_plot_data['rmse_4']:.2f}%)")
    ax2.plot(t_m, (udds_plot_data["zd"] - zk_u) * 100.0, color=PALETTE["DEKF"], lw=1.35, label=f"DEKF (4-St.: {udds_plot_data['rmse_d']:.2f}%)")
    ax2.fill_between(t_m, err_p_mean - err_p_std, err_p_mean + err_p_std, color=PALETTE["PIDKF"], alpha=0.24, zorder=3)
    ax2.plot(
        t_m, err_p_mean, color=PALETTE["PIDKF"], lw=1.80, zorder=4,
        label=f"PIDKF (5-seed: {udds_plot_data['rmse_p']:.2f} ± {udds_plot_data['sd_p']:.2f}%)",
    )
    ax2.annotate(
        "Mode II Drift (−4.9%)", xy=(124.0, -4.72), xytext=(89.0, -5.05),
        arrowprops=dict(arrowstyle="->", color=PALETTE["EKF"], lw=0.95),
        fontsize=6.3, fontweight="bold", color=PALETTE["EKF"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["EKF"], lw=0.6, alpha=0.95),
    )
    ax2.set_xlabel("Time (minutes)")
    ax2.set_ylabel("SOC Error (%)")
    ax2.set_xlim(0.0, float(t_m[-1]))
    ax2.set_ylim(-5.8, 3.6)
    ax2.grid(True)
    style_legend(ax2.legend(loc="lower left", fontsize=6.4))

    # Panel (c): Multi-regime connected marker profile across 3 Thermal-Observability Zones (Log Scale, zero bars)
    ax3 = fig.add_subplot(gs[1, :])

    # Reorder columns by physical zone: Zone 1 (Bias Cancel & Cool), Zone 2 (Cross-Cell & Warm Gate), Zone 3 (Aged & Deep Freeze)
    order_idx = [0, 6, 2, 3, 1, 5, 4, 7]
    short_lbls_all = [
        "A002 UDDS\n(25°C, 12C)",
        "A004 FSAE\n(EV Race)",
        "A004 HwyCol\n(Unseen Cell)",
        "A004 NYCC\n(Unseen 30°C)",
        "A003 Dyn\n(78.2% Cap)",
        "A002 Dyn\n(+35°C Hot)",
        "A002 Dyn\n(+15°C Cool)",
        "A002 Dyn\n(−15°C Freeze)",
    ]
    short_lbls = [short_lbls_all[i] for i in order_idx]

    ekf_no_v = df["EKF (No Hyst.) (%)"].astype(float).values[order_idx]
    ekf_h_v = df["EKF (4-St. Hyst.) (%)"].astype(float).values[order_idx]
    aekf_v = df["AEKF (%)"].astype(float).values[order_idx]
    dekf_v = df["DEKF (%)"].astype(float).values[order_idx]
    bilstm_raw, bilstm_sd_raw = _parse_mean_sd(df["BiLSTM-Attn (%)"])
    pid_raw, pid_sd_raw = _parse_mean_sd(df["PIDKF RMSE (%)"])
    bilstm_v, bilstm_sd = bilstm_raw[order_idx], bilstm_sd_raw[order_idx]
    pid_v, pid_sd = pid_raw[order_idx], pid_sd_raw[order_idx]

    zeros_sd = np.zeros_like(ekf_no_v)
    curves_spec = [
        (ekf_no_v, zeros_sd, "EKF (3-St. No Hyst.)", PALETTE["EKF"], "--", "v"),
        (ekf_h_v, zeros_sd, "EKF (4-St. Hyst.)", "#0284C7", "-", "s"),
        (aekf_v, zeros_sd, "AEKF (4-St.)", PALETTE["AEKF"], "-", "^"),
        (dekf_v, zeros_sd, "DEKF (4-St.)", PALETTE["DEKF"], "-", "o"),
        (bilstm_v, bilstm_sd, "BiLSTM-Attn (±SD)", PALETTE["BiLSTM-Attn"], ":", "D"),
        (pid_v, pid_sd, "PIDKF Proposed (±SD)", PALETTE["PIDKF"], "-", "*"),
    ]

    all_means = np.vstack([c[0] for c in curves_spec])
    row_winners = np.argmin(all_means, axis=0)
    win_names = ["EKF (NoH)", "EKF*", "AEKF", "DEKF", "BiLSTM", "PIDKF"]

    x = np.arange(len(short_lbls))
    ax3.axvspan(-0.45, 1.48, color="#CCFBF1", alpha=0.42, zorder=0)
    ax3.axvspan(1.52, 5.48, color="#FEF3C7", alpha=0.38, zorder=0)
    ax3.axvspan(5.52, 7.45, color="#EDE9FE", alpha=0.42, zorder=0)
    ax3.axvline(1.5, color="#94A3B8", ls=":", lw=0.85, zorder=1)
    ax3.axvline(5.5, color="#94A3B8", ls=":", lw=0.85, zorder=1)
    ax3.axhline(2.0, color="#0F766E", ls="--", lw=1.0, zorder=2)
    ax3.text(7.50, 2.0, "2.0% EV\nTarget", va="center", ha="left", fontsize=6.4, fontweight="bold", color="#0F766E", clip_on=False)

    for s_idx, (vals, sds, name, col, ls, mk) in enumerate(curves_spec):
        is_p = ("PIDKF" in name)
        if np.any(sds > 0):
            ax3.fill_between(x, np.maximum(vals - sds, 0.26), vals + sds, color=col, alpha=0.14 if is_p else 0.09, zorder=3)
            ax3.errorbar(x, vals, yerr=sds, fmt="none", ecolor=col, elinewidth=0.85, capsize=2.4, zorder=4)
        ax3.plot(
            x, vals, linestyle=ls, marker=mk, color=col, label=name,
            markersize=8.6 if is_p else 5.6, markeredgecolor="white", markeredgewidth=0.7,
            linewidth=2.45 if is_p else 1.55, zorder=8 if is_p else 5,
        )

    for c_idx in range(len(short_lbls)):
        w_idx = int(row_winners[c_idx])
        w_val = float(all_means[w_idx, c_idx])
        w_col = curves_spec[w_idx][3]
        ax3.scatter([x[c_idx]], [w_val], s=140, facecolor="none", edgecolor="#0F172A", lw=1.35, zorder=9)
        dy_fac = 0.64 if c_idx in (0, 1, 2, 3, 5, 7) else 0.62
        ax3.annotate(
            f"{win_names[w_idx]}: {w_val:.2f}%",
            xy=(x[c_idx], w_val), xytext=(x[c_idx], max(w_val * dy_fac, 0.28)),
            arrowprops=dict(arrowstyle="->", color=w_col, lw=0.85),
            ha="center", va="center", fontsize=6.2, fontweight="bold", color=w_col,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=w_col, lw=0.65, alpha=0.96),
            zorder=10,
        )

    ax3.text(0.5, 42.0, "Zone 1: Bias Cancel & Cool (+15°C–25°C)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#115E59",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FDFA", edgecolor="#0F766E", lw=0.6, alpha=0.95), zorder=7)
    ax3.text(3.5, 42.0, "Zone 2: Cross-Cell & Warm Regime Gate (+25°C–35°C)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#92400E",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFBEB", edgecolor="#D97706", lw=0.6, alpha=0.95), zorder=7)
    ax3.text(6.5, 42.0, "Zone 3: Aged Cap. & −15°C Freeze", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#5B21B6",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F5F3FF", edgecolor="#7C3AED", lw=0.6, alpha=0.95), zorder=7)

    ax3.set_yscale("log")
    ax3.set_ylim(0.24, 95.0)
    ax3.set_xlim(-0.48, 7.48)
    ax3.grid(True, which="both", alpha=0.42, zorder=1)
    ax3.set_xticks(x)
    ax3.set_xticklabels(short_lbls, fontsize=8.0, fontweight="bold")
    ax3.set_ylabel("SOC RMSE (%, log scale)")
    ax3.set_title(r"(c) Multi-Regime Tier 1 ANR26650M1-B Performance Profile Across Three Thermal-Observability Zones (Log Scale)", loc="left", fontweight="bold", fontsize=9.8)
    style_legend(ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=6, fontsize=6.6, columnspacing=0.80, handlelength=1.40))

    # Sync fig14 across results/, manuscript/, and submission_etransportation/fig15
    out_targets = [
        (results_dir, "fig14"),
        (os.path.join(ws_root, "manuscript"), "fig14"),
        (os.path.join(ws_root, "submission_etransportation"), "fig15"),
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
    print(f"[Saved] {first_pdf} & {first_png} (synced to manuscript/fig14 and submission_etransportation/fig15)")


def replot_fig14_fast():
    """Re-generate Figure 14 cleanly from results/tier1_uccs_lfp_ev.csv + 5-seed UDDS trajectory."""
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results_dir = os.path.join(ws_root, "results")
    df = pd.read_csv(os.path.join(results_dir, "tier1_uccs_lfp_ev.csv"))
    cell, ocv_curves = load_ocv_and_calibrate_a002(UCCS_LFP_DIR)

    p0x_h = np.diag([1e-3, 1e-4, 1e-4, 1e-8])
    qx_h = np.diag([1e-6, 1e-5, 1e-5, 1e-12])
    p0_th_dekf = np.diag([5e-4, 2e-4])
    q_th_dekf = np.diag([5e-8, 2e-8])
    p0_th_pid = np.diag([1e-3, 1e-5])
    q_th_pid = np.diag([1e-7, 1e-9])
    r_v = 1e-2
    uccs_trajs = []
    for tr_f, tr_t in [("A002_DYN_50_P25.mat", 25.0), ("A002_DYN_10_P05.mat", 5.0), ("A002_DYN_15_N05.mat", -5.0)]:
        ik, vk, zk, tk, _ = load_dyn_traj(UCCS_LFP_DIR, tr_f, tr_t)
        uccs_trajs.append((ik, vk, zk, tk, True))
    u_fwds = train_sync_mlp(
        lambda fn=None: _make_uccs_pidkf(cell, fn),
        uccs_trajs,
        cell,
        (42, 43, 44, 45, 46),
        kappa_0=0.025,
        kappa_1=0.055,
        i_max=8.0,
        scale_out=0.30,
        lr=1.2e-2,
        epochs=350,
        clip_y=0.30,
        stride=5,
        min_soc=-1.0,
        cosine=True,
    )

    ik, vk, zk, tk, _ = load_misc_traj(UCCS_LFP_DIR, "A002_UDDS_P25.mat", q_true=cell.q_nominal)
    n = len(ik)
    ekf3 = ExtendedKalmanFilter(cell, use_hysteresis=False, p0_cov=np.diag([1e-3, 1e-4, 1e-4]), r_cov=r_v); ekf3.reset(zk[0], p_diag=[1e-3, 1e-4, 1e-4])
    ekf4 = ExtendedKalmanFilter(cell, use_hysteresis=True, p0_cov=p0x_h, q_cov=qx_h, r_cov=r_v); ekf4.reset(zk[0]); ekf4.x[3, 0] = -cell.m0_hyst; ekf4.P = p0x_h.copy()
    dekf4 = DualExtendedKalmanFilter(cell, use_hysteresis=True, p0_x=p0x_h, q_x=qx_h, r_x=r_v, p0_theta=p0_th_dekf, q_theta=q_th_dekf); dekf4.reset(zk[0]); dekf4.x[3, 0] = -cell.m0_hyst; dekf4.P_x = p0x_h.copy()
    z3, z4, zd = np.empty(n), np.empty(n), np.empty(n)
    for k in range(n):
        z3[k] = ekf3.step(ik[k], vk[k])[0]
        z4[k] = ekf4.step(ik[k], vk[k])[0]
        zd[k] = dekf4.step(ik[k], vk[k])[0]

    zp_runs, p_rmses = [], []
    for fn_mlp in u_fwds:
        ob = _make_uccs_pidkf(cell, fn_mlp)
        ob.reset(zk[0], t0_c=tk[0], vh0=-cell.m0_hyst)
        zp = np.array([ob.step(ik[k], vk[k], tk[k])[0] for k in range(n)])
        zp_runs.append(zp)
        p_rmses.append(float(np.sqrt(np.mean(((zp - zk) * 100.0) ** 2))))

    zp_arr = np.array(zp_runs)
    rm = lambda a: float(np.sqrt(np.mean(((a - zk) * 100.0) ** 2)))
    udds_plot_data = {
        "t_min": np.arange(n) / 60.0, "ik": ik, "zk": zk, "z3": z3, "z4": z4, "zd": zd,
        "zp": zp_arr[0], "zp_mean": np.mean(zp_arr, axis=0), "zp_std": np.std(zp_arr, axis=0),
        "rmse_3": rm(z3), "rmse_4": rm(z4), "rmse_d": rm(zd),
        "rmse_p": float(np.mean(p_rmses)), "sd_p": float(np.std(p_rmses)),
    }
    plot_fig14(ws_root, results_dir, ocv_curves, udds_plot_data, df)


if __name__ == "__main__":
    if "--replot" in sys.argv:
        replot_fig14_fast()
    else:
        run_uccs_lfp_benchmark()
