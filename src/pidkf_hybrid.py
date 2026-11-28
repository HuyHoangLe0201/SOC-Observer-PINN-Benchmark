"""
Canonical Four-Pillar Physics-Informed Dual Kalman Filter (PIDKF-v14)

Unified physics-informed observer architecture (zero oracle or test leakage):
  Pillar I — Electro-Thermal Forward Physics:
    1. Symmetric Butler-Volmer charge-transfer kinetics f_BV(I) = arcsinh(|I|/I_bv)/(|I|/I_bv)
    2. Two-sided Batch-A Arrhenius thermal prior (gamma_r_cold, gamma_r_hot, gamma_q)
    3. Cold stoichiometric-to-usable coordinate map k_s

  Pillar II — Multi-Time-Scale & Faradaic Parameter Manifold:
    4. Orthogonal 3-time-scale manifold [s_ohm, s_pol, 1/Q]^T on dynamic LFP (2P elsewhere)
       with nominal-lower-bounded polarization protection eta_k
    5. Faradaic Ampere-hour throughput capacity process noise Q_th,Q(k) ~ |I_k|/Q_nom
    6. Dual-threshold phase-transition observability (alpha_2p=3.0*alpha_Nernst for state P_x,
       alpha_q=5.5*alpha_Nernst for single-phase capacity & Jacobian gate w_sp = 1 - w_2p_q)

  Pillar III — Nonlinear State & Covariance Geometry:
    7. Empirical-Bayes startup OCV innovation matching (k <= 3) + conservative Secant OCV
       linearization (tc > 10 C guard)
    8. Riemannian Log-Euclidean covariance geodesic + Ornstein-Uhlenbeck ZOH invariance

  Pillar IV — Passivity-Projected Closed-Loop Residual Learning:
    9. Closed-loop SyncMLP trained with CosineAnnealingLR & symmetric 25 +/- 6 C regime gate
   10. Single-phase-gated analytical Clarke subgradient Jacobian (jac_lam=0.5) in state C_x,
       while anchoring parameter sensitivity C_th to physical ECM C_x,phys
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.special import erf as sp_erf

from battery_model import BatteryCellNMC, BatteryCellLFP
from drive_cycles import DriveCycles

ALPHA_NERNST = 4.0 * 8.31446 * 298.15 / 96485.33  # 0.10277 V/SOC

_TIER2_ARRHENIUS_CACHE = {}
_TIER2_SYNCM_DATA_CACHE = {}


def geomean(vals):
    vals = np.maximum(np.asarray(vals, dtype=float), 1e-6)
    return float(np.exp(np.mean(np.log(vals))))


class ResidualCompensatorMLP(nn.Module):
    """
    2-hidden-layer [6 -> 16 -> 8 -> 1] GELU MLP = 257 parameters (1.03 KB Flash).
    Explicitly enforces Butler-Volmer symmetric envelope and dissipative passivity.
    """

    def __init__(self, kappa_0=0.015, kappa_1=0.030, i_max=6.0, scale_out=0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 16),
            nn.GELU(),
            nn.Linear(16, 8),
            nn.GELU(),
            nn.Linear(8, 1),
        )
        self.kappa_0 = float(kappa_0)
        self.kappa_1 = float(kappa_1)
        self.i_max = float(i_max)
        self.scale_out = float(scale_out)

    def raw_output(self, x):
        return self.net(x).squeeze(-1) * self.scale_out

    def forward(self, x, raw_current, hard_passivity=True, rest_th=0.010):
        raw = self.raw_output(x)
        vmax = self.kappa_0 + self.kappa_1 * torch.clamp(torch.abs(raw_current), max=self.i_max)
        clipped = torch.clamp(raw, -vmax, vmax)
        if hard_passivity:
            active = torch.abs(raw_current) > rest_th
            violate = active & ((raw_current * clipped) > 0.0)
            clipped = torch.where(violate, torch.zeros_like(clipped), clipped)
        return clipped


def build_feat(ik, tc, z_ocv, u1_rel, u2_rel, r0_rel, r0_base):
    """Normalized 6-feature vector for ResidualCompensatorMLP."""
    return np.array([
        float(ik) / 4.0,
        (float(tc) - 25.0) / 20.0,
        float(z_ocv),
        float(u1_rel) * 15.0,
        float(u2_rel) * 15.0,
        (float(r0_rel) - float(r0_base)) / 0.030,
    ], dtype=np.float32)


def build_feature_vector(ik, temp_c, z_prior, u1_prior, u2_prior, r0_est, chemistry="NMC"):
    """Legacy-compatible list wrapper matching embedded_c normalization."""
    r0_nom = 0.022 if chemistry == "LFP" else 0.035
    return build_feat(ik, temp_c, z_prior, u1_prior, u2_prior, r0_est, r0_nom).tolist()


def extract_fast_mlp_with_grad(pm, hard_passivity=True):
    """
    Compile a 2-hidden-layer GELU ResidualCompensatorMLP to pure NumPy with closed-form
    Clarke subgradient d(delta_V)/d(feat). Zero PyTorch/autograd overhead at runtime.
    """
    sd = pm.state_dict()
    w1, b1 = sd["net.0.weight"].detach().cpu().numpy().astype(np.float64), sd["net.0.bias"].detach().cpu().numpy().astype(np.float64)
    w2, b2 = sd["net.2.weight"].detach().cpu().numpy().astype(np.float64), sd["net.2.bias"].detach().cpu().numpy().astype(np.float64)
    w3, b3 = sd["net.4.weight"].detach().cpu().numpy().astype(np.float64), sd["net.4.bias"].detach().cpu().numpy().astype(np.float64)
    k0, k1, imax, sc = pm.kappa_0, pm.kappa_1, pm.i_max, pm.scale_out
    hp = bool(hard_passivity)
    inv_sqrt2 = 0.7071067811865475
    inv_sqrt2pi = 0.3989422804014327
    z6 = np.zeros(6, dtype=np.float64)

    def fwd_grad(feat, ik):
        f = np.asarray(feat, dtype=np.float64)
        z1 = w1 @ f + b1
        cdf1 = 0.5 * (1.0 + sp_erf(z1 * inv_sqrt2))
        h1 = z1 * cdf1
        z2 = w2 @ h1 + b2
        cdf2 = 0.5 * (1.0 + sp_erf(z2 * inv_sqrt2))
        h2 = z2 * cdf2
        raw = float((w3 @ h2 + b3)[0]) * sc
        vmax = k0 + k1 * min(abs(ik), imax)
        if abs(raw) >= vmax:
            c = float(np.clip(raw, -vmax, vmax))
            if hp and abs(ik) > 0.010 and (ik * c) > 0.0:
                return 0.0, z6
            return c, z6
        if hp and abs(ik) > 0.010 and (ik * raw) > 0.0:
            return 0.0, z6
        gp2 = cdf2 + z2 * inv_sqrt2pi * np.exp(-0.5 * z2 * z2)
        gp1 = cdf1 + z1 * inv_sqrt2pi * np.exp(-0.5 * z1 * z1)
        g_feat = sc * ((((w3[0] * gp2) @ w2) * gp1) @ w1)
        return raw, g_feat

    return fwd_grad


class PIDKFv14Observer:
    """Canonical Four-Pillar Physics-Informed Dual Kalman Filter (v14)."""

    def __init__(
        self,
        cell,
        nn_fwd=None,
        decouple_pol=False,
        sp_min=0.25,
        alpha_2p_mult=1.0,
        alpha_q_mult=5.5,
        use_secant=True,
        use_hysteresis=None,
        gamma_r_cold=0.0,
        gamma_r_hot=0.0,
        gamma_q=0.0,
        t_ref_c=25.0,
        stoich_cold_lam=0.0,
        cold_thresh_c=16.0,
        hot_thresh_c=34.0,
        p0_z_25=1e-3,
        p0_z_cold=2e-4,
        q_z_25=1e-6,
        q_z_cold=1e-6,
        r_v=1e-3,
        sigma_nn=0.010,
        p0_theta=None,
        q_theta=None,
        r_theta=1e-2,
        qz_2p_25=1.5e-7,
        qz_2p_cold=1.5e-8,
        kappa_2p=2.4,
        k_dep=2.5,
        z_dep=0.05,
        rth_dep_mult=4.0,
        cold_mlp_atten=0.0,
        i_bv=0.0,
        jac_lam=0.5,
        use_regime_gate=True,
        naive_coupled_jacobian=False,
    ):
        self.cell = cell
        self.dt = float(cell.dt)
        self.is_lfp = getattr(cell, "chemistry", "") == "LFP" or (
            hasattr(cell, "m0_hyst") and getattr(cell, "m0_hyst", 0.0) > 0.0
        )
        self.use_hyst = bool(self.is_lfp) if use_hysteresis is None else bool(use_hysteresis and self.is_lfp)
        self.n = 4 if self.use_hyst else 3
        self.decouple_pol = bool(decouple_pol)
        self.m = 3 if self.decouple_pol else 2
        self.sp_min = float(sp_min)
        self.alpha_2p = float(alpha_2p_mult) * ALPHA_NERNST
        self.alpha_q = float(alpha_q_mult) * ALPHA_NERNST
        self.use_secant = bool(use_secant)
        self.nn_fwd = nn_fwd
        self.jac_lam = float(jac_lam)
        self.use_regime_gate = bool(use_regime_gate)
        self.naive_coupled_jacobian = bool(naive_coupled_jacobian)

        # Pillar I: Electro-thermal priors
        self.gamma_r_cold = float(gamma_r_cold)
        self.gamma_r_hot = float(gamma_r_hot)
        self.gamma_q = float(gamma_q)
        self.t_ref_k = float(t_ref_c) + 273.15
        self.stoich_cold_lam = float(stoich_cold_lam)
        self.cold_thresh_c = float(cold_thresh_c)
        self.hot_thresh_c = float(hot_thresh_c)
        self.i_bv = float(i_bv)

        # Pillar II & III: State/parameter covariances & geometry
        self.p0_z_25 = float(p0_z_25)
        self.p0_z_cold = float(p0_z_cold)
        self.q_z_25 = float(q_z_25)
        self.q_z_cold = float(q_z_cold)
        self.r_v = float(r_v)
        self.sigma_nn = float(sigma_nn)
        self.r_theta = float(r_theta)

        default_pth = [0.3, 0.5, 1e-4] if self.decouple_pol else [0.5, 1e-4]
        default_qth = [1e-5, 3e-5, 1e-9] if self.decouple_pol else [1e-5, 1e-9]
        self.P_th = np.diag(default_pth) if p0_theta is None else np.array(p0_theta, dtype=float)
        self.Q_th = np.diag(default_qth) if q_theta is None else np.array(q_theta, dtype=float)

        self.qz_2p_25 = float(qz_2p_25)
        self.qz_2p_cold = float(qz_2p_cold)
        self.kappa_2p = float(kappa_2p)
        self.k_dep = float(k_dep)
        self.z_dep = float(z_dep)
        self.rth_dep_mult = float(rth_dep_mult)
        self.cold_mlp_atten = float(cold_mlp_atten)

        self.r0_b = float(cell.r0_base)
        self.r1_b = float(cell.r1_base)
        self.c1_b = float(cell.c1_base)
        self.r2_b = float(cell.r2_base)
        self.c2_b = float(cell.c2_base)
        self.q_nom = float(cell.q_nominal)
        self.m0_h = float(getattr(cell, "m0_hyst", 0.0))
        self.beta_h = float(getattr(cell, "beta_hyst", 0.0))

        self.a1b2 = float(np.exp(-self.dt / max(self.r1_b * self.c1_b, 1e-9))) ** 2
        self.a2b2 = float(np.exp(-self.dt / max(self.r2_b * self.c2_b, 1e-9))) ** 2

        zg = np.linspace(0.0, 1.0, 401)
        vg = np.array([float(cell.get_ocv(float(z))) for z in zg], dtype=float)
        for i in range(1, len(vg)):
            vg[i] = max(vg[i], vg[i - 1] + 1e-6)
        self.zg_lut = zg
        self.vg_lut = vg

        self._In = np.eye(self.n, dtype=float)
        self._Im = np.eye(self.m, dtype=float)
        self.rel_jac_diffs = []
        self._pending_t0 = False
        self._pending_p_diag = None
        self.reset(1.0, t0_c=t_ref_c)

    @property
    def dekf(self):
        return self

    @property
    def theta(self):
        return np.array([[self.r0_est], [1.0 / max(self.q_est, 1e-6)]], dtype=float)

    def _init_thermal_priors(self, tc0, p_diag=None):
        tc0 = float(tc0)
        self.alpha_cold = float(np.clip((self.cold_thresh_c - tc0) / 6.0, 0.0, 1.0))
        self.alpha_hot = float(np.clip((tc0 - self.hot_thresh_c) / 6.0, 0.0, 1.0))
        g_c0 = float(np.clip((18.0 - tc0) / 10.0, 0.0, 1.0)) if self.is_lfp else self.alpha_cold

        inv_dt = 1.0 / (tc0 + 273.15) - 1.0 / self.t_ref_k
        if self.alpha_cold > 0.0 and self.gamma_r_cold > 0.0:
            self.s0 = float(np.exp(self.alpha_cold * self.gamma_r_cold * max(0.0, inv_dt)))
        elif self.alpha_hot > 0.0 and self.gamma_r_hot > 0.0:
            self.s0 = float(np.exp(self.alpha_hot * self.gamma_r_hot * min(0.0, inv_dt)))
        else:
            self.s0 = 1.0

        q0 = float(self.q_nom * np.exp(-self.alpha_cold * self.gamma_q * max(0.0, inv_dt))) if self.gamma_q > 0.0 else self.q_nom

        if p_diag is not None:
            pz0 = float(p_diag[0]) if hasattr(p_diag, "__len__") else float(p_diag)
        else:
            pz0 = (self.p0_z_25 ** (1.0 - g_c0)) * (self.p0_z_cold ** g_c0)
        self.Px = np.diag([pz0, 1e-4, 1e-4, 1e-8] if self.use_hyst else [pz0, 1e-4, 1e-4])

        if self.decouple_pol:
            self.th = np.array([[self.s0], [self.s0], [1.0 / q0]], dtype=float)
        else:
            self.th = np.array([[self.s0], [1.0 / q0]], dtype=float)

        self.so_est = self.s0
        self.sp_est = self.s0
        self.r0_est = self.s0 * self.r0_b
        self.q_est = q0

    def reset(self, initial_soc=1.0, p_diag=None, t0_c=None, vh0=0.0):
        self.x = np.zeros((self.n, 1), dtype=float)
        self.x[0, 0] = float(initial_soc)
        if self.use_hyst:
            self.x[3, 0] = float(vh0)

        self.Pth = self.P_th.copy()
        self.Qth = self.Q_th.copy()
        self.dxd = np.zeros((self.n, self.m), dtype=float)
        self.k_step = 0
        self.shock = False
        self.rel_jac_diffs = []

        if t0_c is None:
            self._pending_t0 = True
            self._pending_p_diag = p_diag
            self._init_thermal_priors(self.t_ref_k - 273.15, p_diag=p_diag)
        else:
            self._pending_t0 = False
            self._pending_p_diag = None
            self._init_thermal_priors(t0_c, p_diag=p_diag)

    def _g_reg(self, tc, so):
        if not self.use_regime_gate:
            return 1.0
        if self.is_lfp:
            return float(np.clip((23.0 - tc) / 5.0, 0.0, 1.0))
        dt_cold = max(0.0, 19.0 - tc) / 5.0
        dt_hot = max(0.0, tc - 31.0) / 5.0
        dr_d = max(0.0, abs(so / max(self.s0, 0.5) - 1.0) - 0.20) / 0.15
        g_raw = float(np.tanh(2.5 * np.sqrt(dt_cold * dt_cold + dt_hot * dt_hot + dr_d * dr_d)))
        return g_raw * (1.0 - self.cold_mlp_atten * self.alpha_cold)

    def _bv_scale(self, cur):
        if self.i_bv > 0.0 and abs(cur) > 1e-6:
            u = abs(cur) / self.i_bv
            return float(np.arcsinh(u) / u)
        return 1.0

    def _unpack_theta(self):
        if self.decouple_pol:
            so, sp, qic = float(self.th[0, 0]), float(self.th[1, 0]), float(self.th[2, 0])
        else:
            so = sp = float(self.th[0, 0])
            qic = float(self.th[1, 0])
        return so, sp, qic

    def predict_state_prior(self, current_a, temp_c=25.0):
        cur, tc = float(current_a), float(temp_c)
        so, sp, qic = self._unpack_theta()
        f_bv = self._bv_scale(cur)
        qact = 1.0 / qic
        bt = float(np.tanh(abs(tc - 25.0) / 8.0))
        st = sp ** bt
        t1 = max(st * self.r1_b * self.c1_b, 1e-9)
        t2 = max(st * self.r2_b * self.c2_b, 1e-9)
        a1 = float(np.exp(-self.dt / t1))
        a2 = float(np.exp(-self.dt / t2))
        eta = float(self.cell.get_eta(cur))

        zp = float(np.clip(float(self.x[0, 0]) - eta * self.dt * qic * cur / 3600.0, 0.0, 1.0))
        u1p = a1 * float(self.x[1, 0]) + sp * f_bv * self.r1_b * (1.0 - a1) * cur
        u2p = a2 * float(self.x[2, 0]) + sp * f_bv * self.r2_b * (1.0 - a2) * cur
        if self.use_hyst:
            if abs(cur) <= 1e-6:
                vhp = float(self.x[3, 0])
            else:
                ah = float(np.exp(-self.beta_h * abs(eta * cur * self.dt) / (3600.0 * qact)))
                vhp = float(ah * float(self.x[3, 0]) + (1.0 - ah) * self.m0_h * (max(sp, 1.0) ** 0.25) * (1.0 if cur > 0 else -1.0))
            xp = np.array([[zp], [u1p], [u2p], [vhp]], dtype=float)
        else:
            xp = np.array([[zp], [u1p], [u2p]], dtype=float)

        w_st = self.alpha_cold * self.stoich_cold_lam
        ks = (1.0 - w_st) + w_st * min(qact / self.q_nom, 1.0)
        z_ocv = float(np.clip(1.0 - (1.0 - zp) * ks, 0.0, 1.0))
        r0_rel = (so / max(self.s0, 0.5)) * self.r0_b
        return z_ocv, xp, so * self.r0_b, r0_rel

    def _step_core(self, current_a, v_measured, temp_c=25.0):
        self.k_step += 1
        cur, vm, tc = float(current_a), float(v_measured), float(temp_c)
        if self.k_step == 1 and self._pending_t0:
            self._init_thermal_priors(tc, p_diag=self._pending_p_diag)
            self._pending_t0 = False
            self._pending_p_diag = None

        x_prev = self.x.copy()
        so, sp, qic = self._unpack_theta()

        # Pillar I: Electro-Thermal Forward Physics (Butler-Volmer + ZOH 2RC + Hysteresis + Cold k_s)
        f_bv = self._bv_scale(cur)
        qact = 1.0 / qic
        bt = float(np.tanh(abs(tc - 25.0) / 8.0))
        st = sp ** bt
        t1 = max(st * self.r1_b * self.c1_b, 1e-9)
        t2 = max(st * self.r2_b * self.c2_b, 1e-9)
        a1 = float(np.exp(-self.dt / t1))
        a2 = float(np.exp(-self.dt / t2))
        eta = float(self.cell.get_eta(cur))

        zp = float(np.clip(x_prev[0, 0] - eta * self.dt * qic * cur / 3600.0, 0.0, 1.0))
        u1p = a1 * x_prev[1, 0] + sp * f_bv * self.r1_b * (1.0 - a1) * cur
        u2p = a2 * x_prev[2, 0] + sp * f_bv * self.r2_b * (1.0 - a2) * cur
        if self.use_hyst:
            if abs(cur) <= 1e-6:
                vhp, ah = float(x_prev[3, 0]), 1.0
            else:
                ah = float(np.exp(-self.beta_h * abs(eta * cur * self.dt) / (3600.0 * qact)))
                vhp = float(ah * x_prev[3, 0] + (1.0 - ah) * self.m0_h * (max(sp, 1.0) ** 0.25) * (1.0 if cur > 0 else -1.0))
            xp = np.array([[zp], [u1p], [u2p], [vhp]], dtype=float)
            A = np.diag([1.0, a1, a2, ah])
        else:
            vhp, ah = 0.0, 1.0
            xp = np.array([[zp], [u1p], [u2p]], dtype=float)
            A = np.diag([1.0, a1, a2])

        w_st = self.alpha_cold * self.stoich_cold_lam
        ks = (1.0 - w_st) + w_st * min(qact / self.q_nom, 1.0)
        z_ocv = float(np.clip(1.0 - (1.0 - zp) * ks, 0.0, 1.0))

        # Pillar IV (Forward): Regime-Gated Passivity-Projected SyncMLP Residual + Clarke Subgradient
        r0e = so * self.r0_b
        sn = max(self.s0, 1.0)
        r0_rel = (so / max(self.s0, 0.5)) * self.r0_b
        g_reg = self._g_reg(tc, so)
        if self.nn_fwd is not None and g_reg > 1e-3:
            c_nn, g_feat = self.nn_fwd(build_feat(cur, tc, z_ocv, u1p / sn, u2p / sn, r0_rel, self.r0_b), cur)
            dvc = g_reg * c_nn
        else:
            dvc = 0.0
            g_feat = None

        vocv_p = float(self.cell.get_ocv(z_ocv))
        vp = vocv_p - cur * r0e - u1p - u2p - vhp + dvc
        docv_tan = float(self.cell.get_docv_dsoc(z_ocv))
        ek = vm - vp
        is_rest = abs(cur) < 0.010

        if self.decouple_pol:
            sp_prot = max(1.0, 1.0 / max(sp, 0.2))
            eta_k = abs(cur) * max(so, 1.0) * self.r0_b + sp_prot * (abs(u1p) + abs(u2p))
        else:
            eta_k = abs(cur) * r0e + abs(u1p) + abs(u2p)

        # Pillar III (Shock & OCV Linearization): Empirical-Bayes Startup + Conservative Secant
        if self.k_step <= 3 and not self.shock:
            ek_ocv = max(0.0, abs(ek) - 3.0 * r0e * abs(cur) - 0.06)
            if ek_ocv > 0.10:
                z_inv0 = float(np.interp(vocv_p + ek, self.vg_lut, self.zg_lut))
                dz0 = max(abs(z_inv0 - z_ocv), 0.05)
                self.Px[0, 0] = max(self.Px[0, 0], min(0.25, 4.0 * dz0 * dz0))
                self.shock = True

        h_mar = 0.045 if self.is_lfp else 0.035
        ek_exc = max(0.0, abs(ek) - (h_mar + 1.8 * eta_k + abs(dvc))) if (self.use_secant and tc > 10.0) else 0.0
        if self.shock and abs(ek) > 0.03:
            z_cons = float(np.interp(vocv_p + ek, self.vg_lut, self.zg_lut))
            dz_s = abs(z_cons - z_ocv)
            docv_eff = min(6.0, max(docv_tan, abs(ek) / dz_s)) if dz_s > 1e-3 else docv_tan
        elif ek_exc > 1e-4:
            z_cons = float(np.interp(vocv_p + (1.0 if ek > 0 else -1.0) * ek_exc, self.vg_lut, self.zg_lut))
            dz_s = abs(z_cons - z_ocv)
            docv_eff = min(6.0, max(docv_tan, ek_exc / dz_s)) if dz_s > 1e-3 else docv_tan
        else:
            docv_eff = docv_tan

        # Pillar II (Observability) & Pillar IV (Jacobian): Single-Phase Neural-Kalman Jacobian in C_x
        chi = max(0.0, 1.0 - docv_eff / self.alpha_2p)
        chi_q = max(0.0, 1.0 - docv_eff / self.alpha_q)
        w2p_q = min(1.0, chi_q / 0.35) if (self.is_lfp and chi_q > 0.0) else 0.0

        Cx_phys = np.array([[docv_eff * ks, -1.0, -1.0, -1.0]] if self.use_hyst else [[docv_eff * ks, -1.0, -1.0]], dtype=float)
        Cx = Cx_phys.copy()
        if g_feat is not None and not self.shock:
            if self.naive_coupled_jacobian:
                gam_j = 1.0 * g_reg
                Cx[0, 0] = max(0.02, (docv_eff + gam_j * g_feat[2]) * ks)
                Cx[0, 1] = -1.0 + gam_j * g_feat[3] * (15.0 / sn)
                Cx[0, 2] = -1.0 + gam_j * g_feat[4] * (15.0 / sn)
            elif self.jac_lam > 0.0:
                w_sp = 1.0 - w2p_q
                if w_sp > 1e-4:
                    gam_j = self.jac_lam * w_sp * g_reg
                    Cx[0, 0] = max(0.3 * docv_eff * ks, (docv_eff + gam_j * g_feat[2]) * ks)
                    Cx[0, 1] = -1.0 + gam_j * g_feat[3] * (15.0 / sn)
                    Cx[0, 2] = -1.0 + gam_j * g_feat[4] * (15.0 / sn)
            self.rel_jac_diffs.append(float(np.linalg.norm(Cx - Cx_phys) / max(np.linalg.norm(Cx_phys), 1e-9)))

        # Pillar III (Geometry): Log-Euclidean Covariance Geodesic & OU ZOH Invariance
        if self.is_lfp:
            w2p = min(1.0, chi / 0.35) if chi > 0.0 else 0.0
            g_c = float(np.clip((20.0 - tc) / 10.0, 0.0, 1.0))
            qz_base_t = (self.q_z_25 ** (1.0 - g_c)) * (self.q_z_cold ** g_c)
            qzf = (self.qz_2p_25 ** (1.0 - g_c)) * (self.qz_2p_cold ** g_c)
            gc_i = self.dt / (3600.0 * qact)
            qz_far = (gc_i * gc_i) * (0.05 ** 2 + (0.15 * cur) ** 2) + qzf
            qz_eff = (qz_base_t ** (1.0 - w2p)) * (qz_far ** w2p) if w2p > 0.0 else qz_base_t
            Qx = np.diag([qz_eff, 1e-5, 1e-5, 1e-12] if self.use_hyst else [qz_eff, 1e-5, 1e-5])
        else:
            w2p = 0.0
            g_c = 0.0
            qz_eff = (self.q_z_25 ** (1.0 - self.alpha_cold)) * (self.q_z_cold ** self.alpha_cold)
            Qx = np.diag([
                qz_eff,
                1e-5 * (1.0 - a1 * a1) / max(1.0 - self.a1b2, 1e-9),
                1e-5 * (1.0 - a2 * a2) / max(1.0 - self.a2b2, 1e-9),
            ])

        Pxp = A @ self.Px @ A.T + Qx
        if self.shock and abs(ek) < 0.025 and Pxp[0, 0] < 1.5e-3:
            self.shock = False

        r_dep = (self.k_dep * abs(cur) * r0e * np.exp(-z_ocv / self.z_dep)) ** 2
        rx_e = (
            self.r_v
            + (g_reg * self.sigma_nn) ** 2
            + (chi * self.kappa_2p * eta_k) ** 2
            + r_dep
            + ((g_c * 0.08) ** 2 if self.is_lfp else 0.0)
        )

        if is_rest and not self.shock:
            Kx = np.zeros((self.n, 1), dtype=float)
        else:
            Kx = (Pxp @ Cx.T) / max(float((Cx @ Pxp @ Cx.T)[0, 0]) + rx_e, 1e-12)
            if is_rest and self.shock:
                Kx[1:, 0] = 0.0

        self.x = xp + Kx * ek
        self.x[0, 0] = float(np.clip(self.x[0, 0], 0.0, 1.0))
        IKC = self._In - Kx @ Cx
        self.Px = IKC @ Pxp @ IKC.T + rx_e * (Kx @ Kx.T)

        # Pillar II: Faradaic Multi-Time-Scale Parameter Filter Update
        idx_sp = 1 if self.decouple_pol else 0
        idx_q = 2 if self.decouple_pol else 1
        Qth_eff = self.Qth.copy()
        Qth_eff[idx_q, idx_q] *= abs(cur) / max(self.q_nom, 0.1)
        if self.is_lfp and w2p_q > 0.0:
            Qth_eff[idx_q, idx_q] *= (1.0 - w2p_q)
        Pthp = self.Pth + Qth_eff

        dst = bt * (sp ** (bt - 1.0)) if bt > 1e-6 else 0.0
        df = np.zeros((self.n, self.m), dtype=float)
        df[0, idx_q] = -eta * self.dt * cur / 3600.0
        df[1, idx_sp] = f_bv * self.r1_b * (1.0 - a1) * cur + a1 * (self.dt * dst / (st * t1)) * (x_prev[1, 0] - sp * f_bv * self.r1_b * cur)
        df[2, idx_sp] = f_bv * self.r2_b * (1.0 - a2) * cur + a2 * (self.dt * dst / (st * t2)) * (x_prev[2, 0] - sp * f_bv * self.r2_b * cur)
        if self.use_hyst and abs(cur) > 1e-6:
            sgn = 1.0 if cur > 0 else -1.0
            me = self.m0_h * (max(sp, 1.0) ** 0.25)
            df[3, idx_q] = -ah * self.beta_h * abs(eta * cur * self.dt) / 3600.0 * (x_prev[3, 0] - me * sgn)
            if sp > 1.0:
                df[3, idx_sp] = (1.0 - ah) * sgn * self.m0_h * 0.25 * (sp ** -0.75)

        dxm = A @ self.dxd + df
        dg_dth = np.zeros((1, self.m), dtype=float)
        dg_dth[0, 0] = -cur * self.r0_b
        Cth_cx = Cx if self.naive_coupled_jacobian else Cx_phys
        Cth = dg_dth + Cth_cx @ dxm
        self.dxd = dxm - Kx @ Cth
        rth_e = self.r_theta + (g_reg * self.sigma_nn) ** 2 + self.rth_dep_mult * r_dep

        if is_rest or self.shock:
            Kth = np.zeros((self.m, 1), dtype=float)
        else:
            Kth = (Pthp @ Cth.T) / max(float((Cth @ Pthp @ Cth.T)[0, 0]) + rth_e, 1e-12)
            if self.is_lfp:
                Kth[idx_q, 0] *= (1.0 - w2p_q) * (1.0 - 0.95 * g_c)

        self.th = self.th + Kth * ek
        self.th[0, 0] = float(np.clip(self.th[0, 0], 0.3, 25.0))
        if self.decouple_pol:
            self.th[1, 0] = float(np.clip(self.th[1, 0], self.sp_min, 25.0))
        self.th[idx_q, 0] = float(np.clip(self.th[idx_q, 0], 1.0 / (1.5 * self.q_nom), 1.0 / (0.5 * self.q_nom)))
        IKCt = self._Im - Kth @ Cth
        self.Pth = IKCt @ Pthp @ IKCt.T + rth_e * (Kth @ Kth.T)

        so_out, sp_out, qic_out = self._unpack_theta()
        self.so_est = so_out
        self.sp_est = sp_out
        self.r0_est = so_out * self.r0_b
        self.q_est = float(1.0 / qic_out)
        return float(self.x[0, 0]), float(vp), so_out, sp_out, self.q_est

    def step(self, current_a, v_measured, temp_c=25.0):
        """Standard 4-tuple return (soc, v_pred, r0_est_ohm, q_act_est_ah) matching DEKF API."""
        soc, vp, _, _, q_out = self._step_core(current_a, v_measured, temp_c=temp_c)
        return soc, vp, self.r0_est, q_out

    def step_scales(self, current_a, v_measured, temp_c=25.0):
        """Detailed 5-tuple return (soc, v_pred, s_ohm, s_pol, q_act_est_ah)."""
        return self._step_core(current_a, v_measured, temp_c=temp_c)


def calibrate_tier2_arrhenius(chemistry="NMC", dt=1.0):
    """Extract Batch-A two-sided Arrhenius priors strictly from nominal 0, 25, 45 C physical cells."""
    key = (chemistry, float(dt))
    if key in _TIER2_ARRHENIUS_CACHE:
        return _TIER2_ARRHENIUS_CACHE[key]

    isl = (chemistry == "LFP")
    p25 = BatteryCellLFP(2.30, 1.0, 25.0, dt=dt) if isl else BatteryCellNMC(2.00, 1.0, 25.0, dt=dt)
    p00 = BatteryCellLFP(2.30, 1.0, 0.0, dt=dt) if isl else BatteryCellNMC(2.00, 1.0, 0.0, dt=dt)
    p45 = BatteryCellLFP(2.30, 1.0, 45.0, dt=dt) if isl else BatteryCellNMC(2.00, 1.0, 45.0, dt=dt)
    r_tot_25 = p25.r0_base + p25.r1_base + p25.r2_base
    inv0 = 1.0 / 273.15 - 1.0 / 298.15
    inv45 = 1.0 / 318.15 - 1.0 / 298.15
    gr_cold = float(np.log((p00.r0 + p00.r1 + p00.r2) / r_tot_25) / inv0)
    gr_hot = float(np.log((p45.r0 + p45.r1 + p45.r2) / r_tot_25) / inv45)
    gq = float(-np.log(p00.q_actual / p25.q_nominal) / inv0)
    _TIER2_ARRHENIUS_CACHE[key] = (gr_cold, gr_hot, gq)
    return gr_cold, gr_hot, gq


class PhysicsInformedDualKalmanFilter(PIDKFv14Observer):
    """
    Production PIDKF-v14 wrapper compatible with BenchmarkEngine, Pack, Real Experiments & C Parity.
    Automatically applies Batch-A Arrhenius priors on BatteryCellNMC/BatteryCellLFP while
    remaining 100% configurable for empirical real-cell calibration (XJTU, NASA, UCCS).
    """

    def __init__(
        self,
        nominal_cell,
        nn_model=None,
        nn_fwd=None,
        use_hysteresis=None,
        exact_jacobian=False,
        hard_passivity=True,
        unconstrained_blackbox=False,
        p0_theta=None,
        q_theta=None,
        **kwargs,
    ):
        hp = bool(hard_passivity and not unconstrained_blackbox)
        if nn_fwd is None and nn_model is not None:
            nn_fwd = extract_fast_mlp_with_grad(nn_model, hard_passivity=hp)

        is_synth = isinstance(nominal_cell, (BatteryCellNMC, BatteryCellLFP))
        chem = getattr(nominal_cell, "chemistry", "NMC")
        cfg = dict(kwargs)

        if is_synth and "gamma_r_cold" not in cfg:
            gr_cold, gr_hot, gq = calibrate_tier2_arrhenius(chem, dt=getattr(nominal_cell, "dt", 1.0))
            cfg.setdefault("gamma_r_cold", gr_cold)
            cfg.setdefault("gamma_r_hot", gr_hot)
            cfg.setdefault("gamma_q", gq)
            cfg.setdefault("t_ref_c", 25.0)
            cfg.setdefault("stoich_cold_lam", 0.0)
            cfg.setdefault("cold_thresh_c", 14.0)
            cfg.setdefault("hot_thresh_c", 34.0)
            cfg.setdefault("p0_z_25", 1e-3)
            cfg.setdefault("p0_z_cold", 1e-3)
            cfg.setdefault("q_z_25", 1e-6)
            cfg.setdefault("q_z_cold", 1e-6)
            cfg.setdefault("r_v", 1e-3)
            cfg.setdefault("sigma_nn", 0.0 if nn_fwd is None else 0.008)
            cfg.setdefault("r_theta", 1e-2)
            cfg.setdefault("qz_2p_25", 2.0e-7)
            cfg.setdefault("qz_2p_cold", 2.5e-8)
            cfg.setdefault("kappa_2p", 2.2)
            cfg.setdefault("k_dep", 2.5)
            cfg.setdefault("z_dep", 0.05)
            cfg.setdefault("rth_dep_mult", 4.0)

        if p0_theta is not None:
            cfg["p0_theta"] = p0_theta
        elif is_synth and "p0_theta" not in cfg:
            cfg["p0_theta"] = np.diag([0.5, 1e-4])

        if q_theta is not None:
            cfg["q_theta"] = q_theta
        elif is_synth and "q_theta" not in cfg:
            cfg["q_theta"] = np.diag([1e-5, 1e-9])

        if unconstrained_blackbox:
            cfg.setdefault("use_regime_gate", False)
            cfg.setdefault("jac_lam", 0.0)
        if exact_jacobian:
            cfg.setdefault("naive_coupled_jacobian", True)

        cfg.setdefault("decouple_pol", False)
        cfg.setdefault("alpha_2p_mult", 1.0)
        cfg.setdefault("use_secant", True)

        super().__init__(nominal_cell, nn_fwd=nn_fwd, use_hysteresis=use_hysteresis, **cfg)


def fit_mlp(
    Xt,
    Yt,
    It,
    seeds,
    kappa_0,
    kappa_1,
    i_max,
    scale_out,
    lr,
    epochs,
    cosine=True,
    lambda_phys=0.5,
    lambda_reg=1e-5,
    unconstrained_blackbox=False,
    return_models=False,
):
    """Train ResidualCompensatorMLP seeds with passivity envelope and optional CosineAnnealingLR."""
    out = []
    stats_list = []
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        pm = ResidualCompensatorMLP(kappa_0=kappa_0, kappa_1=kappa_1, i_max=i_max, scale_out=scale_out)
        opt = optim.AdamW(pm.parameters(), lr=lr, weight_decay=lambda_reg)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cosine else None
        for _ in range(epochs):
            opt.zero_grad()
            if unconstrained_blackbox:
                pred = pm.raw_output(Xt)
                loss = torch.mean((pred - Yt) ** 2)
            else:
                raw = pm.raw_output(Xt)
                vmax = pm.kappa_0 + pm.kappa_1 * torch.clamp(torch.abs(It), max=pm.i_max)
                pred = torch.clamp(raw, -vmax, vmax)
                loss = torch.mean((pred - Yt) ** 2) + float(lambda_phys) * torch.mean(
                    torch.relu(torch.abs(raw) - vmax) ** 2 + torch.relu(It * pred) ** 2
                )
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
        pm.eval()
        with torch.no_grad():
            pred_eval = pm(Xt, It, hard_passivity=not unconstrained_blackbox)
            res_err = (pred_eval - Yt).numpy()
            stats_list.append({
                "sigma_nn_mv": float(np.std(res_err)) * 1000.0,
                "eps_995_mv": float(np.percentile(np.abs(res_err), 99.5)) * 1000.0,
            })
        out.append(pm if return_models else extract_fast_mlp_with_grad(pm, hard_passivity=not unconstrained_blackbox))
    return (out, stats_list) if return_models else out


def collect_sync_dataset(factory, trajs, cell, clip_y, stride=1, min_soc=-1.0):
    """Collect closed-loop SyncMLP training tensors along the backbone observer's actual prior trajectory."""
    X_tr, Y_tr, I_tr = [], [], []
    for ik, vk, zk, tk, use_vh0 in trajs:
        obs = factory(None)
        obs.reset(zk[0], t0_c=tk[0], vh0=-getattr(cell, "m0_hyst", 0.0) if use_vh0 else 0.0)
        sn = max(obs.s0, 1.0)
        w_st = obs.alpha_cold * obs.stoich_cold_lam
        ks_t = (1.0 - w_st) + w_st * min((float(np.sum(np.maximum(ik, 0.0))) / 3600.0) / cell.q_nominal, 1.0) if w_st > 0.0 else 1.0
        for k in range(len(ik)):
            z_ocv_p, xp, r0e, r0_rel = obs.predict_state_prior(ik[k], temp_c=tk[k])
            obs.step(ik[k], vk[k], temp_c=tk[k])
            if k % stride == 0 and zk[k] > min_soc:
                z_true_ocv = float(np.clip(1.0 - (1.0 - zk[k]) * ks_t, 0.0, 1.0))
                v_ecm = cell.get_ocv(z_true_ocv) - xp[1, 0] - xp[2, 0] - ik[k] * r0e
                if getattr(obs, "use_hyst", False):
                    v_ecm -= xp[3, 0]
                X_tr.append(build_feat(ik[k], tk[k], z_ocv_p, xp[1, 0] / sn, xp[2, 0] / sn, r0_rel, cell.r0_base))
                Y_tr.append(np.clip(vk[k] - v_ecm, -clip_y, clip_y))
                I_tr.append(ik[k])
    return (
        torch.tensor(np.array(X_tr, dtype=np.float32)),
        torch.tensor(np.array(Y_tr, dtype=np.float32)),
        torch.tensor(np.array(I_tr, dtype=np.float32)),
    )


def train_sync_mlp(
    factory,
    trajs,
    cell,
    seeds,
    kappa_0,
    kappa_1,
    i_max,
    scale_out,
    lr,
    epochs,
    clip_y,
    stride=1,
    min_soc=-1.0,
    cosine=True,
    return_models=False,
):
    """Closed-loop synchronous MLP training strictly on observer priors."""
    Xt, Yt, It = collect_sync_dataset(factory, trajs, cell, clip_y, stride=stride, min_soc=min_soc)
    return fit_mlp(
        Xt, Yt, It, seeds,
        kappa_0, kappa_1, i_max, scale_out, lr, epochs,
        cosine=cosine, return_models=return_models,
    )


def train_residual_compensator(
    chemistry="NMC",
    seed=42,
    epochs=500,
    lr=1.5e-2,
    lambda_phys=0.50,
    gamma_i=1.0,
    lambda_reg=1e-5,
    unconstrained_blackbox=False,
):
    """
    Causal Batch-A DST closed-loop SyncMLP training across 100%, 90%, 80% SOH and 0, 25, 45 C.
    Cached per chemistry so repeated multi-seed calls train fast and deterministically.
    """
    isl = (chemistry == "LFP")
    if chemistry not in _TIER2_SYNCM_DATA_CACHE:
        I_dst = DriveCycles.generate_dst(duration_sec=3600, dt=1.0)
        p25 = BatteryCellLFP(2.30, 1.0, 25.0) if isl else BatteryCellNMC(2.00, 1.0, 25.0)
        trajs = []
        for soh in (1.00, 0.90, 0.80):
            for tc in (0.0, 25.0, 45.0):
                pl = BatteryCellLFP(2.30, soh=soh, temperature_c=tc) if isl else BatteryCellNMC(2.00, soh=soh, temperature_c=tc)
                pl.reset_state(0.85 if isl else 0.95)
                vs, zs = [], []
                for ik in I_dst:
                    vt, zt = pl.step(ik)
                    vs.append(vt)
                    zs.append(zt)
                trajs.append((I_dst, np.array(vs), np.array(zs), np.full(3600, tc), False))

        def mk_nom(fn=None):
            nc = BatteryCellLFP(2.30, soh=1.0, temperature_c=25.0) if isl else BatteryCellNMC(2.00, soh=1.0, temperature_c=25.0)
            return PhysicsInformedDualKalmanFilter(nc, nn_fwd=fn)

        _TIER2_SYNCM_DATA_CACHE[chemistry] = collect_sync_dataset(mk_nom, trajs, p25, clip_y=0.20, stride=2)

    Xt, Yt, It = _TIER2_SYNCM_DATA_CACHE[chemistry]
    k0 = 10.0 if unconstrained_blackbox else 0.015
    k1 = 0.0 if unconstrained_blackbox else 0.030
    imax = 100.0 if unconstrained_blackbox else 6.0

    models, stats = fit_mlp(
        Xt, Yt, It, [seed],
        kappa_0=k0, kappa_1=k1, i_max=imax, scale_out=0.20,
        lr=lr, epochs=epochs, cosine=True,
        lambda_phys=lambda_phys, lambda_reg=lambda_reg,
        unconstrained_blackbox=unconstrained_blackbox,
        return_models=True,
    )
    return models[0], stats[0]


if __name__ == "__main__":
    nmc_nn, st_n = train_residual_compensator("NMC", seed=42)
    n_p = sum(p.numel() for p in nmc_nn.parameters())
    print(f"PIDKF-v14 MLP params: {n_p} ({n_p * 4 / 1024:.2f} KB), NMC train stats: {st_n}")
    lfp_nn, st_l = train_residual_compensator("LFP", seed=42)
    print(f"LFP train stats: {st_l}")
