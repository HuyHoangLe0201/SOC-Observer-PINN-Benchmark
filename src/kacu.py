"""
Multi-Cycle Knee-Anchored Capacity Update (KACU) for PIDKF (Research Extension).

Opt-in cross-cycle capacity learning module (use_kacu=False by default so single-cycle
observability benchmarks remain bit-identical). Uses causal terminal voltage/current
telemetry to detect observable high-slope LFP top/bottom knees, accumulates Faradaic
coulombs between consecutive opposite-knee anchors, and fuses 1/Q_meas via Joseph-form
scalar Kalman measurement updates on the orthogonal scale-capacity manifold.
"""

import numpy as np
from pidkf_hybrid import PIDKFv14Observer


class KneeAnchoredCapacityUpdater:
    """
    Causal knee-to-knee capacity pseudo-measurement updater for LFP/LIB dual filters.
    """

    def __init__(
        self,
        v_top=3.55,
        v_rest_top=3.40,
        rest_min_s=600.0,
        v_bot=2.50,
        debounce_k=5,
        min_dz=0.60,
        sigma_i=0.015,
        sigma_z_top=0.01,
        sigma_z_bot=0.02,
        rest_thresh_a=0.010,
    ):
        self.v_top = float(v_top)
        self.v_rest_top = float(v_rest_top)
        self.rest_min_s = float(rest_min_s)
        self.v_bot = float(v_bot)
        self.debounce_k = int(debounce_k)
        self.min_dz = float(min_dz)
        self.sigma_i = float(sigma_i)
        self.sigma_z_top = float(sigma_z_top)
        self.sigma_z_bot = float(sigma_z_bot)
        self.rest_thresh_a = float(rest_thresh_a)

        self.reset()

    def clear_accumulator(self):
        """Reset open knee accumulator/debouncers without erasing p_inv_q or event history."""
        self.last_anchor = None  # (kind, z_a, sigma_z)
        self.a_ab = 0.0
        self.t_ab = 0.0
        self.top_cnt = 0
        self.bot_cnt = 0
        self.rest_dur_s = 0.0

    def reset(self, q_nom=None):
        self.clear_accumulator()
        self.p_inv_q = (0.15 / float(q_nom)) ** 2 if q_nom else None
        self.events = []

    def _apply_anchor_soc_update(self, obs, z_a, sigma_z):
        if abs(float(obs.x[0, 0]) - float(z_a)) <= 3.0 * float(sigma_z):
            return
        r_a = float(sigma_z) ** 2
        h_x = np.zeros((1, obs.n), dtype=float)
        h_x[0, 0] = 1.0
        denom = max(float(obs.Px[0, 0]) + r_a, 1e-12)
        k_x = obs.Px[:, [0]] / denom
        obs.x = obs.x + k_x * (float(z_a) - float(obs.x[0, 0]))
        obs.x[0, 0] = float(np.clip(obs.x[0, 0], 0.0, 1.0))
        ikh = obs._In - k_x @ h_x
        obs.Px = ikh @ obs.Px @ ikh.T + r_a * (k_x @ k_x.T)
        obs.Px = 0.5 * (obs.Px + obs.Px.T)

    def _apply_capacity_update(self, obs, z_a, sig_z_new):
        kind_prev, z_prev, sig_z_prev = self.last_anchor
        dz = abs(float(z_a) - float(z_prev))
        if dz < self.min_dz or abs(self.a_ab) < 1e-3:
            return None

        q_meas = abs(self.a_ab) / dz
        sig_q2 = (
            ((self.sigma_i * self.t_ab / 3600.0) ** 2) / (dz ** 2)
            + (q_meas ** 2) * (sig_z_prev ** 2 + sig_z_new ** 2) / (dz ** 2)
        )
        y = 1.0 / q_meas
        r_y = max(sig_q2 / (q_meas ** 4), 1e-12)

        if self.p_inv_q is None:
            self.p_inv_q = (0.15 / float(obs.q_nom)) ** 2
        # Add per-cycle fade process noise (~2%/cycle uncertainty) before fusing new knee pair
        self.p_inv_q += (0.02 / float(obs.q_nom)) ** 2

        idx_q = 2 if obs.decouple_pol else 1
        k_q = self.p_inv_q / max(self.p_inv_q + r_y, 1e-18)

        obs.th[idx_q, 0] = float(
            np.clip(
                float(obs.th[idx_q, 0]) + k_q * (y - float(obs.th[idx_q, 0])),
                1.0 / (1.5 * obs.q_nom),
                1.0 / (0.5 * obs.q_nom),
            )
        )
        self.p_inv_q = (1.0 - k_q) * self.p_inv_q
        obs.q_est = float(1.0 / obs.th[idx_q, 0])
        return q_meas

    def update(self, obs, current_a, v_measured, temp_c=25.0):
        cur = float(current_a)
        vm = float(v_measured)
        dt = float(obs.dt)
        eta = float(obs.cell.get_eta(cur))

        if self.last_anchor is not None:
            self.a_ab += eta * cur * dt / 3600.0
            self.t_ab += dt

        # Debounce counters (causal only)
        if abs(cur) < self.rest_thresh_a:
            self.rest_dur_s += dt
        else:
            self.rest_dur_s = 0.0

        # Top knee: V_k >= v_top with |I_k| <= 0.06C (true CV taper/rest), or relaxed rest >= 600s & V >= 3.40V
        is_top_chg = (vm >= self.v_top) and (abs(cur) <= 0.06 * obs.q_nom) and (cur <= 1e-4)
        is_top_rest = (self.rest_dur_s >= self.rest_min_s) and (vm >= self.v_rest_top)
        if is_top_chg or is_top_rest:
            self.top_cnt += 1
        else:
            self.top_cnt = 0

        # Immediate startup full-rest anchor if cell begins fully charged & resting at >= v_top
        is_init_full_rest = (obs.k_step <= 2) and (vm >= self.v_top) and (abs(cur) <= 0.05 * obs.q_nom)

        # Bottom knee: active discharge crossing below v_bot
        if (vm <= self.v_bot) and (cur > self.rest_thresh_a):
            self.bot_cnt += 1
        else:
            self.bot_cnt = 0

        anchor_kind = None
        z_a = None
        sig_z = None

        cur_last_kind = None if self.last_anchor is None else self.last_anchor[0]
        vh_post = float(obs.x[3, 0]) if obs.use_hyst else 0.0
        if (is_init_full_rest or self.top_cnt >= self.debounce_k or is_top_rest) and cur_last_kind != "top":
            anchor_kind = "top"
            v_ocv_top = vm + cur * obs.r0_est + float(obs.x[1, 0]) + float(obs.x[2, 0]) + vh_post
            z_a = float(np.clip(np.interp(v_ocv_top, obs.vg_lut, obs.zg_lut), 0.90, 1.00))
            sig_z = self.sigma_z_top
        elif (self.bot_cnt >= self.debounce_k) and cur_last_kind != "bot":
            anchor_kind = "bot"
            v_ocv_est = vm + cur * obs.r0_est + float(obs.x[1, 0]) + float(obs.x[2, 0]) + vh_post
            z_a = float(np.clip(np.interp(v_ocv_est, obs.vg_lut, obs.zg_lut), 0.0, 0.10))
            sig_z = self.sigma_z_bot

        if anchor_kind is not None:
            q_meas = None
            if self.last_anchor is not None and anchor_kind != cur_last_kind:
                q_meas = self._apply_capacity_update(obs, z_a, sig_z)
            self._apply_anchor_soc_update(obs, z_a, sig_z)
            self.last_anchor = (anchor_kind, z_a, sig_z)
            self.a_ab = 0.0
            self.t_ab = 0.0
            self.events.append({
                "k_step": obs.k_step,
                "kind": anchor_kind,
                "z_a": z_a,
                "v_meas": vm,
                "q_meas": q_meas,
                "q_est_after": obs.q_est,
                "p_inv_q": self.p_inv_q,
            })


class PIDKFKACU(PIDKFv14Observer):
    """
    Opt-in PIDKF-v14 subclass supporting multi-cycle parameter carry-over and KACU.
    When use_kacu=False and keep_theta=False, behavior is bit-identical to PIDKFv14Observer.
    """

    def __init__(self, cell, *args, use_kacu=False, kacu_kwargs=None, **kwargs):
        self.use_kacu = bool(use_kacu)
        self.kacu = KneeAnchoredCapacityUpdater(**(kacu_kwargs or {}))
        super().__init__(cell, *args, **kwargs)

    def carry_over_state(self):
        return self.th.copy(), self.Pth.copy()

    def reset(self, initial_soc=1.0, p_diag=None, t0_c=None, vh0=0.0, keep_theta=False, reset_kacu=None):
        saved_th = self.th.copy() if keep_theta and hasattr(self, "th") else None
        saved_pth = self.Pth.copy() if keep_theta and hasattr(self, "Pth") else None
        super().reset(initial_soc=initial_soc, p_diag=p_diag, t0_c=t0_c, vh0=vh0)
        if saved_th is not None:
            self.th = saved_th
            self.Pth = saved_pth
            so, sp, qic = self._unpack_theta()
            self.so_est = so
            self.sp_est = sp
            self.r0_est = so * self.r0_b
            self.q_est = float(1.0 / qic)
        if reset_kacu is None:
            reset_kacu = not keep_theta
        if hasattr(self, "kacu"):
            if reset_kacu:
                self.kacu.reset(q_nom=self.q_nom)
            elif keep_theta:
                # Disconnected files: carry learned theta & p_inv_q, but do not span open coulombs across gaps
                self.kacu.clear_accumulator()

    def _step_core(self, current_a, v_measured, temp_c=25.0):
        if not self.use_kacu:
            return super()._step_core(current_a, v_measured, temp_c=temp_c)

        # Decouple capacity estimation from noisy step-wise voltage updates when KACU is active
        idx_q = 2 if self.decouple_pol else 1
        saved_th_q = float(self.th[idx_q, 0])
        saved_p_q = float(self.Pth[idx_q, idx_q])

        z_est, vp, so_out, sp_out, _ = super()._step_core(current_a, v_measured, temp_c=temp_c)
        self.th[idx_q, 0] = saved_th_q
        self.Pth[idx_q, :] = 0.0
        self.Pth[:, idx_q] = 0.0
        self.Pth[idx_q, idx_q] = saved_p_q
        self.q_est = float(1.0 / saved_th_q)

        self.kacu.update(self, current_a, v_measured, temp_c=temp_c)
        z_est = float(self.x[0, 0])
        so_out, sp_out, qic_out = self._unpack_theta()
        q_out = float(1.0 / qic_out)
        return z_est, vp, so_out, sp_out, q_out
