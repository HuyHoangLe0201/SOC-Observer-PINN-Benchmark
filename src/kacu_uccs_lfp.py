"""
Tier-1 Causal Validation of Knee-Anchored Capacity Update (KACU) on Real UCCS LFP Cells.

Evaluates strictly time-ordered, zero-leakage multi-cycle scenarios:
  1. Cell A003 (78.2% capacity):
     - Cycle 1 (script1: full -> empty discharge): KACU detects top & bottom knees -> learns Q_meas
     - Cycle 2 (script3: empty -> full charge): evaluates RMSE with carried theta/P_theta vs reset baseline
  2. Cell A004 sequential file chain (dataset order: FSAE P25 -> HwyCol P25 -> HwyCol P30 -> NYCC P30):
     - Compares per-file RMSE between baseline PIDKF (reset theta per file) and PIDKF+KACU+Carry.

Outputs:
  - results/kacu_uccs_lfp.csv
"""

import os
import sys
import numpy as np
import pandas as pd
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uccs_lfp_tier1 import (
    UCCS_LFP_DIR,
    load_ocv_and_calibrate_a002,
    load_dyn_traj,
    load_misc_traj,
)
from pidkf_hybrid import train_sync_mlp
from kacu import PIDKFKACU


def load_dyn_script(data_root, fname, script_name, temp_c, q_tot=None, z0=1.0):
    dd = sio.loadmat(os.path.join(data_root, "DYNdata", fname), squeeze_me=True, struct_as_record=False)["DYNData"]
    s1, s2, s3 = dd.script1, dd.script2, dd.script3
    eta = float((s1.disAh[-1] + s2.disAh[-1] + s3.disAh[-1]) / (s1.chgAh[-1] + s2.chgAh[-1] + s3.chgAh[-1]))
    if q_tot is None:
        q_tot = float((s1.disAh[-1] + s2.disAh[-1]) - eta * (s1.chgAh[-1] + s2.chgAh[-1]))
    sc = getattr(dd, script_name)
    ik = np.asarray(sc.current, dtype=float)
    vk = np.asarray(sc.voltage, dtype=float)
    zk = np.clip(float(z0) - (sc.disAh - eta * sc.chgAh) / q_tot, 0.0, 1.0)
    tk = np.full_like(vk, float(temp_c))
    return ik, vk, zk, tk, float(q_tot), float(zk[-1]), eta


def make_uccs_kacu_factory(cell, use_kacu=False, p0_q=2e-4):
    def factory(fn=None):
        return PIDKFKACU(
            cell,
            nn_fwd=fn,
            use_kacu=use_kacu,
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
            p0_theta=np.diag([0.3, 0.5, p0_q]),
            q_theta=np.diag([1e-5, 3e-5, 2e-8]),
            r_theta=1e-2,
            qz_2p_25=5e-8,
            qz_2p_cold=1.5e-8,
            kappa_2p=2.4,
            k_dep=2.5,
            z_dep=0.04,
            rth_dep_mult=4.0,
            kacu_kwargs={"v_top": 3.55, "v_bot": 2.50, "debounce_k": 5, "min_dz": 0.60},
        )
    return factory


def run_uccs_kacu_experiment():
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results_dir = os.path.join(ws_root, "results")
    os.makedirs(results_dir, exist_ok=True)

    cell, _ = load_ocv_and_calibrate_a002(UCCS_LFP_DIR)
    seeds = (42, 43, 44, 45, 46)

    uccs_trajs = []
    for tr_f, tr_t in [("A002_DYN_50_P25.mat", 25.0), ("A002_DYN_10_P05.mat", 5.0), ("A002_DYN_15_N05.mat", -5.0)]:
        ik, vk, zk, tk, _ = load_dyn_traj(UCCS_LFP_DIR, tr_f, tr_t)
        uccs_trajs.append((ik, vk, zk, tk, True))

    u_fwds = train_sync_mlp(
        make_uccs_kacu_factory(cell, use_kacu=False, p0_q=2e-4),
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

    rows = []

    # 1. Sequential A003: script1 (Cycle 1 full->empty) -> script2 tail -> script3 (Cycle 2 empty->full charge)
    ik1, vk1, zk1, tk1, qt3, z_end1, eta3 = load_dyn_script(UCCS_LFP_DIR, "A003_DYN_25_P25.mat", "script1", 25.0, q_tot=None, z0=1.0)
    ik2, vk2, zk2, tk2, _, z_end2, _ = load_dyn_script(UCCS_LFP_DIR, "A003_DYN_25_P25.mat", "script2", 25.0, q_tot=qt3, z0=z_end1)
    ik3, vk3, zk3, tk3, _, z_end3, _ = load_dyn_script(UCCS_LFP_DIR, "A003_DYN_25_P25.mat", "script3", 25.0, q_tot=qt3, z0=z_end2)
    print(f"[A003 Ground Truth] Q_true={qt3:.4f} Ah, eta={eta3:.5f}, z_end1={z_end1:.4f}, z_end2={z_end2:.4f}, z_end3={z_end3:.4f}")

    # Evaluate Reset baseline vs Carry+KACU on A003 script1 & script3
    f_rst = make_uccs_kacu_factory(cell, use_kacu=False, p0_q=2e-4)
    f_kac = make_uccs_kacu_factory(cell, use_kacu=True, p0_q=2e-4)

    for mode, fac, keep in [("PIDKF (Reset)", f_rst, False), ("PIDKF+KACU+Carry", f_kac, True)]:
        r1_l, r3_l, q1_l, q3_l, ev_cnt = [], [], [], [], []
        for fn in u_fwds:
            ob = fac(fn)
            ob.reset(zk1[0], t0_c=25.0, vh0=-cell.m0_hyst)
            z1 = np.array([ob.step(ik1[k], vk1[k], 25.0)[0] for k in range(len(ik1))])
            r1_l.append(float(np.sqrt(np.mean(((z1 - zk1) * 100.0) ** 2))))
            q1_l.append(ob.q_est)
            if keep:
                # Run script2 seamlessly, then script3 with carried theta
                for k in range(len(ik2)):
                    ob.step(ik2[k], vk2[k], 25.0)
                z3 = np.array([ob.step(ik3[k], vk3[k], 25.0)[0] for k in range(len(ik3))])
                ev_cnt.append(len(ob.kacu.events))
            else:
                ob.reset(zk3[0], t0_c=25.0, vh0=cell.m0_hyst, keep_theta=False)
                z3 = np.array([ob.step(ik3[k], vk3[k], 25.0)[0] for k in range(len(ik3))])
            r3_l.append(float(np.sqrt(np.mean(((z3 - zk3) * 100.0) ** 2))))
            q3_l.append(ob.q_est)

        rows.append({"Experiment": "A003 script1 (Cyc 1 Dis.)", "True_Q (Ah)": round(qt3, 3), "Mode": mode,
                     "RMSE Mean (%)": round(float(np.mean(r1_l)), 3), "RMSE SD (%)": round(float(np.std(r1_l)), 3),
                     "Q_est_end (Ah)": round(float(np.mean(q1_l)), 3)})
        rows.append({"Experiment": "A003 script3 (Cyc 2 Chg.)", "True_Q (Ah)": round(qt3, 3), "Mode": mode,
                     "RMSE Mean (%)": round(float(np.mean(r3_l)), 3), "RMSE SD (%)": round(float(np.std(r3_l)), 3),
                     "Q_est_end (Ah)": round(float(np.mean(q3_l)), 3)})
        if ev_cnt:
            print(f"  KACU A003 Seed-42 events: {ob.kacu.events}")

    # 2. A004 sequential file chain (dataset file order: FSAE P25 -> HwyCol P25 -> HwyCol P30 -> NYCC P30)
    a004_chain = [
        ("A004 FSAE (P25)", "A004_DYN_P25_FSAE.mat"),
        ("A004 HwyCol (P25)", "A004_DYN_P25_HwyCol.mat"),
        ("A004 HwyCol (P30)", "A004_DYN_P30_HwyCol.mat"),
        ("A004 NYCC (P30)", "A004_DYN_P30_NYCC.mat"),
    ]
    a004_data = [(lbl, *load_misc_traj(UCCS_LFP_DIR, fn)) for lbl, fn in a004_chain]

    for mode, fac, keep in [("PIDKF (Reset)", f_rst, False), ("PIDKF+KACU+Carry", f_kac, True)]:
        obs_list = [fac(fn) for fn in u_fwds]
        per_file_rmse = [[] for _ in a004_data]
        per_file_q = [[] for _ in a004_data]
        for s_idx, ob in enumerate(obs_list):
            for f_idx, (lbl, ik, vk, zk, tk, qt) in enumerate(a004_data):
                ob.reset(zk[0], t0_c=float(tk[0]), vh0=-cell.m0_hyst, keep_theta=(keep and f_idx > 0), reset_kacu=(not keep))
                zp = np.array([ob.step(ik[k], vk[k], float(tk[k]))[0] for k in range(len(ik))])
                per_file_rmse[f_idx].append(float(np.sqrt(np.mean(((zp - zk) * 100.0) ** 2))))
                per_file_q[f_idx].append(ob.q_est)
        for f_idx, (lbl, _, _, _, _, qt) in enumerate(a004_data):
            rows.append({
                "Experiment": lbl,
                "True_Q (Ah)": round(qt, 3),
                "Mode": mode,
                "RMSE Mean (%)": round(float(np.mean(per_file_rmse[f_idx])), 3),
                "RMSE SD (%)": round(float(np.std(per_file_rmse[f_idx])), 3),
                "Q_est_end (Ah)": round(float(np.mean(per_file_q[f_idx])), 3),
            })
        if keep:
            print(f"  KACU A004 Chain Seed-42 events: {obs_list[0].kacu.events}")

    df = pd.DataFrame(rows)
    csv_p = os.path.join(results_dir, "kacu_uccs_lfp.csv")
    df.to_csv(csv_p, index=False)
    print("\n=== TIER 1 REAL UCCS LFP KACU RESULTS ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_uccs_kacu_experiment()
