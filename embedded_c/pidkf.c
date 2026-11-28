/**
 * @file pidkf.c
 * @brief Canonical Four-Pillar Physics-Informed Dual Kalman Filter (PIDKF-v14, ANSI-C99)
 * @details Allocation-free static implementation synchronizing:
 *          - Pillar I: Butler-Volmer kinetics & Batch-A Arrhenius priors
 *          - Pillar II: Faradaic |I|/Q_nom capacity process noise & physical C_theta
 *          - Pillar III: Startup OCV shock detection, conservative Secant & OU ZOH covariance invariance
 *          - Pillar IV: [19C, 31C] regime-gated [6->16->8->1] erf-GELU MLP + Clarke subgradient Jacobian
 */

#include "pidkf.h"
#include "pidkf_weights.h"
#include <math.h>
#include <string.h>

#define PIDKF_OCV_LUT_N 81
#define PIDKF_INV_SQRT2   0.7071067811865475f
#define PIDKF_INV_SQRT2PI 0.3989422804014327f

static float s_ocv_vg[PIDKF_OCV_LUT_N];
static uint8_t s_ocv_lut_ready = 0;

void PIDKF_OCV_NMC(float soc, float *Vocv, float *dVocv)
{
    if (soc < 0.0f) soc = 0.0f;
    if (soc > 1.0f) soc = 1.0f;

    const float c5 =   9.20379162f;
    const float c4 = -28.84109993f;
    const float c3 =  33.37645360f;
    const float c2 = -17.41856030f;
    const float c1 =   4.67403064f;
    const float c0 =   3.21181343f;

    *Vocv = c0 + soc * (c1 + soc * (c2 + soc * (c3 + soc * (c4 + soc * c5))));
    *dVocv = c1 + soc * (2.0f * c2 + soc * (3.0f * c3 + soc * (4.0f * c4 + soc * 5.0f * c5)));
    if (*dVocv < 0.05f) *dVocv = 0.05f;
}

static void init_ocv_inv_lut(void)
{
    if (s_ocv_lut_ready) return;
    for (int i = 0; i < PIDKF_OCV_LUT_N; i++) {
        float z = (float)i / (float)(PIDKF_OCV_LUT_N - 1);
        float v = 0.0f, dv = 0.0f;
        PIDKF_OCV_NMC(z, &v, &dv);
        if (i > 0 && v < s_ocv_vg[i - 1] + 1e-6f) {
            v = s_ocv_vg[i - 1] + 1e-6f;
        }
        s_ocv_vg[i] = v;
    }
    s_ocv_lut_ready = 1;
}

static float ocv_inv_lut(float v_target)
{
    init_ocv_inv_lut();
    if (v_target <= s_ocv_vg[0]) return 0.0f;
    if (v_target >= s_ocv_vg[PIDKF_OCV_LUT_N - 1]) return 1.0f;
    for (int i = 0; i < PIDKF_OCV_LUT_N - 1; i++) {
        if (v_target <= s_ocv_vg[i + 1]) {
            float denom = s_ocv_vg[i + 1] - s_ocv_vg[i];
            float frac = (denom > 1e-9f) ? ((v_target - s_ocv_vg[i]) / denom) : 0.0f;
            float dz = 1.0f / (float)(PIDKF_OCV_LUT_N - 1);
            return ((float)i + frac) * dz;
        }
    }
    return 1.0f;
}

float PIDKF_NeuralCompensator_ForwardGrad(
    float I, float T, float z_ocv, float u1_rel, float u2_rel, float r0_rel, float r0_base, float *out_grad6
)
{
    float in[6] = {
        I / 4.0f,
        (T - 25.0f) / 20.0f,
        z_ocv,
        u1_rel * 15.0f,
        u2_rel * 15.0f,
        (r0_rel - r0_base) / 0.030f
    };

    float z1[16], cdf1[16], h1[16];
    for (int j = 0; j < 16; j++) {
        float sum = PIDKF_B1[j];
        for (int i = 0; i < 6; i++) {
            sum += PIDKF_W1[j][i] * in[i];
        }
        z1[j] = sum;
        cdf1[j] = 0.5f * (1.0f + erff(sum * PIDKF_INV_SQRT2));
        h1[j] = sum * cdf1[j];
    }

    float z2[8], cdf2[8], h2[8];
    for (int j = 0; j < 8; j++) {
        float sum = PIDKF_B2[j];
        for (int i = 0; i < 16; i++) {
            sum += PIDKF_W2[j][i] * h1[i];
        }
        z2[j] = sum;
        cdf2[j] = 0.5f * (1.0f + erff(sum * PIDKF_INV_SQRT2));
        h2[j] = sum * cdf2[j];
    }

    float acc = PIDKF_B3;
    for (int j = 0; j < 8; j++) {
        acc += PIDKF_W3[j] * h2[j];
    }
    float raw = PIDKF_SCALE_OUT * acc;

    float absI = fabsf(I);
    float I_clamped = (absI < PIDKF_I_MAX) ? absI : PIDKF_I_MAX;
    float vmax = PIDKF_KAPPA_0 + PIDKF_KAPPA_1 * I_clamped;

    if (out_grad6) {
        for (int i = 0; i < 6; i++) out_grad6[i] = 0.0f;
    }

    if (fabsf(raw) >= vmax) {
        float c = (raw > vmax) ? vmax : -vmax;
        if (absI > 0.010f && (I * c) > 0.0f) return 0.0f;
        return c;
    }
    if (absI > 0.010f && (I * raw) > 0.0f) {
        return 0.0f;
    }

    if (out_grad6) {
        float gp2[8];
        for (int j = 0; j < 8; j++) {
            gp2[j] = cdf2[j] + z2[j] * PIDKF_INV_SQRT2PI * expf(-0.5f * z2[j] * z2[j]);
        }
        float g_h1[16];
        for (int k = 0; k < 16; k++) {
            float acc_g = 0.0f;
            for (int j = 0; j < 8; j++) {
                acc_g += (PIDKF_W3[j] * gp2[j]) * PIDKF_W2[j][k];
            }
            float gp1 = cdf1[k] + z1[k] * PIDKF_INV_SQRT2PI * expf(-0.5f * z1[k] * z1[k]);
            g_h1[k] = acc_g * gp1;
        }
        for (int i = 0; i < 6; i++) {
            float g_in = 0.0f;
            for (int k = 0; k < 16; k++) {
                g_in += g_h1[k] * PIDKF_W1[k][i];
            }
            out_grad6[i] = PIDKF_SCALE_OUT * g_in;
        }
    }

    return raw;
}

float PIDKF_NeuralCompensator_Forward(float I, float T, float soc_prior, float U1_prior, float U2_prior, float R0_est)
{
    return PIDKF_NeuralCompensator_ForwardGrad(I, T, soc_prior, U1_prior, U2_prior, R0_est, 0.035f, NULL);
}

static void init_common(
    PIDKF_Handle_t *h, float soc_init, float Q_nom, float R0, float R1, float C1, float R2, float C2,
    float temp_init, float gamma_r_cold, float gamma_r_hot, float gamma_q
)
{
    memset(h, 0, sizeof(PIDKF_Handle_t));
    init_ocv_inv_lut();

    h->Q_nom = Q_nom;
    h->R0_base = R0;
    h->R1_base = R1;
    h->C1_base = C1;
    h->R2_base = R2;
    h->C2_base = C2;
    h->dt = 1.0f;
    float e1 = expf(-h->dt / fmaxf(R1 * C1, 1e-9f));
    float e2 = expf(-h->dt / fmaxf(R2 * C2, 1e-9f));
    h->a1b2 = e1 * e1;
    h->a2b2 = e2 * e2;

    h->gamma_r_cold = gamma_r_cold;
    h->gamma_r_hot = gamma_r_hot;
    h->gamma_q = gamma_q;
    h->t_ref_k = 298.15f;
    h->cold_thresh_c = 14.0f;
    h->hot_thresh_c = 34.0f;
    h->i_bv = 0.0f;

    h->p0_z_25 = 1e-3f;
    h->p0_z_cold = 1e-3f;
    h->q_z_25 = 1e-6f;
    h->q_z_cold = 1e-6f;
    h->r_v = 1e-3f;
    h->r_theta = 1e-2f;
    h->k_dep = 2.5f;
    h->z_dep = 0.05f;
    h->rth_dep_mult = 4.0f;

    h->kappa_0 = PIDKF_KAPPA_0;
    h->kappa_1 = PIDKF_KAPPA_1;
    h->i_max = PIDKF_I_MAX;
    h->scale_out = PIDKF_SCALE_OUT;
    h->sigma_nn = 0.008f;
    h->jac_lam = 0.5f;
    h->temp_core = temp_init;

    float ac = (h->cold_thresh_c - temp_init) / 6.0f;
    if (ac < 0.0f) ac = 0.0f;
    if (ac > 1.0f) ac = 1.0f;
    float ah = (temp_init - h->hot_thresh_c) / 6.0f;
    if (ah < 0.0f) ah = 0.0f;
    if (ah > 1.0f) ah = 1.0f;
    h->alpha_cold = ac;
    h->alpha_hot = ah;

    float inv_dt = 1.0f / (temp_init + 273.15f) - 1.0f / h->t_ref_k;
    if (ac > 0.0f && gamma_r_cold > 0.0f) {
        h->s0 = expf(ac * gamma_r_cold * ((inv_dt > 0.0f) ? inv_dt : 0.0f));
    } else if (ah > 0.0f && gamma_r_hot > 0.0f) {
        h->s0 = expf(ah * gamma_r_hot * ((inv_dt < 0.0f) ? inv_dt : 0.0f));
    } else {
        h->s0 = 1.0f;
    }

    float q0 = (gamma_q > 0.0f) ? (Q_nom * expf(-ac * gamma_q * ((inv_dt > 0.0f) ? inv_dt : 0.0f))) : Q_nom;

    h->x[0] = soc_init;
    h->P_x[0] = powf(h->p0_z_25, 1.0f - ac) * powf(h->p0_z_cold, ac);
    h->P_x[4] = 1e-4f;
    h->P_x[8] = 1e-4f;

    h->theta[0] = h->s0;
    h->theta[1] = 1.0f / q0;
    h->P_theta[0] = 0.5f;
    h->P_theta[3] = 1e-4f;
    h->Q_theta[0] = 1e-5f;
    h->Q_theta[3] = 1e-9f;
}

void PIDKF_Init(PIDKF_Handle_t *h, float soc_init, float Q_nom, float R0, float R1, float C1, float R2, float C2, float temp_init)
{
    init_common(h, soc_init, Q_nom, R0, R1, C1, R2, C2, temp_init, 0.0f, 0.0f, 0.0f);
}

void PIDKF_InitArrhenius(PIDKF_Handle_t *h, float soc_init, float Q_nom, float R0, float R1, float C1, float R2, float C2,
                         float temp_init, float gamma_r_cold, float gamma_r_hot, float gamma_q)
{
    init_common(h, soc_init, Q_nom, R0, R1, C1, R2, C2, temp_init, gamma_r_cold, gamma_r_hot, gamma_q);
}

float PIDKF_Step(PIDKF_Handle_t *h, float current, float voltage, float temperature, float *out_R0, float *out_Qact)
{
    h->k_step++;
    h->temp_core = temperature;

    float x_prev[3] = { h->x[0], h->x[1], h->x[2] };
    float so = h->theta[0];
    float sp = so;
    float qic = h->theta[1];
    float qact = 1.0f / qic;

    /* Pillar I: Butler-Volmer scaling & ZOH 2-RC state propagation */
    float f_bv = 1.0f;
    if (h->i_bv > 0.0f && fabsf(current) > 1e-6f) {
        float u = fabsf(current) / h->i_bv;
        f_bv = asinhf(u) / u;
    }

    float bt = tanhf(fabsf(temperature - 25.0f) / 8.0f);
    float st = powf(sp, bt);
    float t1 = fmaxf(st * h->R1_base * h->C1_base, 1e-9f);
    float t2 = fmaxf(st * h->R2_base * h->C2_base, 1e-9f);
    float a1 = expf(-h->dt / t1);
    float a2 = expf(-h->dt / t2);
    float eta = (current >= 0.0f) ? 1.0f : 0.995f;

    float zp = x_prev[0] - eta * h->dt * qic * current / 3600.0f;
    if (zp < 0.0f) zp = 0.0f;
    if (zp > 1.0f) zp = 1.0f;
    float u1p = a1 * x_prev[1] + sp * f_bv * h->R1_base * (1.0f - a1) * current;
    float u2p = a2 * x_prev[2] + sp * f_bv * h->R2_base * (1.0f - a2) * current;

    /* Pillar IV (Forward): Regime gate [19C, 31C] + erf-GELU MLP + Clarke subgradient */
    float r0e = so * h->R0_base;
    float sn = (h->s0 > 1.0f) ? h->s0 : 1.0f;
    float r0_rel = (so / ((h->s0 > 0.5f) ? h->s0 : 0.5f)) * h->R0_base;
    float dt_cold = fmaxf(0.0f, 19.0f - temperature) / 5.0f;
    float dt_hot = fmaxf(0.0f, temperature - 31.0f) / 5.0f;
    float dr_d = fmaxf(0.0f, fabsf(so / ((h->s0 > 0.5f) ? h->s0 : 0.5f) - 1.0f) - 0.20f) / 0.15f;
    float g_reg = tanhf(2.5f * sqrtf(dt_cold * dt_cold + dt_hot * dt_hot + dr_d * dr_d));

    float dvc = 0.0f;
    float g_feat[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    uint8_t has_nn = 0;
    if (g_reg > 1e-3f) {
        float c_nn = PIDKF_NeuralCompensator_ForwardGrad(current, temperature, zp, u1p / sn, u2p / sn, r0_rel, h->R0_base, g_feat);
        dvc = g_reg * c_nn;
        has_nn = 1;
    }

    float vocv_p = 0.0f, docv_tan = 0.0f;
    PIDKF_OCV_NMC(zp, &vocv_p, &docv_tan);
    float vp = vocv_p - current * r0e - u1p - u2p + dvc;
    float ek = voltage - vp;
    uint8_t is_rest = (fabsf(current) < 0.010f) ? 1 : 0;
    float eta_k = fabsf(current) * r0e + fabsf(u1p) + fabsf(u2p);

    /* Pillar III: Startup shock detection & conservative Secant linearization */
    if (h->k_step <= 3 && !h->shock) {
        float ek_ocv = fmaxf(0.0f, fabsf(ek) - 3.0f * r0e * fabsf(current) - 0.06f);
        if (ek_ocv > 0.10f) {
            float z_inv0 = ocv_inv_lut(vocv_p + ek);
            float dz0 = fmaxf(fabsf(z_inv0 - zp), 0.05f);
            float p_shock = fminf(0.25f, 4.0f * dz0 * dz0);
            if (p_shock > h->P_x[0]) h->P_x[0] = p_shock;
            h->shock = 1;
        }
    }

    float ek_exc = (temperature > 10.0f) ? fmaxf(0.0f, fabsf(ek) - (0.035f + 1.8f * eta_k + fabsf(dvc))) : 0.0f;
    float docv_eff = docv_tan;
    if (h->shock && fabsf(ek) > 0.03f) {
        float z_cons = ocv_inv_lut(vocv_p + ek);
        float dz_s = fabsf(z_cons - zp);
        if (dz_s > 1e-3f) docv_eff = fminf(6.0f, fmaxf(docv_tan, fabsf(ek) / dz_s));
    } else if (ek_exc > 1e-4f) {
        float sgn_ek = (ek > 0.0f) ? 1.0f : -1.0f;
        float z_cons = ocv_inv_lut(vocv_p + sgn_ek * ek_exc);
        float dz_s = fabsf(z_cons - zp);
        if (dz_s > 1e-3f) docv_eff = fminf(6.0f, fmaxf(docv_tan, ek_exc / dz_s));
    }

    /* Pillar IV: Analytical Clarke subgradient Jacobian in H (C_x), physical H_phys for C_theta */
    float H_phys[3] = { docv_eff, -1.0f, -1.0f };
    float H[3] = { H_phys[0], H_phys[1], H_phys[2] };
    if (has_nn && h->jac_lam > 0.0f && !h->shock) {
        float gam_j = h->jac_lam * g_reg;
        H[0] = fmaxf(0.3f * docv_eff, docv_eff + gam_j * g_feat[2]);
        H[1] = -1.0f + gam_j * g_feat[3] * (15.0f / sn);
        H[2] = -1.0f + gam_j * g_feat[4] * (15.0f / sn);
    }

    /* Pillar III: OU ZOH process covariance & depletion observation variance */
    float qz_eff = powf(h->q_z_25, 1.0f - h->alpha_cold) * powf(h->q_z_cold, h->alpha_cold);
    float q1_eff = 1e-5f * (1.0f - a1 * a1) / fmaxf(1.0f - h->a1b2, 1e-9f);
    float q2_eff = 1e-5f * (1.0f - a2 * a2) / fmaxf(1.0f - h->a2b2, 1e-9f);

    float Pxp[9];
    Pxp[0] = h->P_x[0] + qz_eff;
    Pxp[1] = a1 * h->P_x[1];
    Pxp[2] = a2 * h->P_x[2];
    Pxp[3] = a1 * h->P_x[3];
    Pxp[4] = a1 * a1 * h->P_x[4] + q1_eff;
    Pxp[5] = a1 * a2 * h->P_x[5];
    Pxp[6] = a2 * h->P_x[6];
    Pxp[7] = a1 * a2 * h->P_x[7];
    Pxp[8] = a2 * a2 * h->P_x[8] + q2_eff;

    if (h->shock && fabsf(ek) < 0.025f && Pxp[0] < 1.5e-3f) {
        h->shock = 0;
    }

    float r_dep_std = h->k_dep * fabsf(current) * r0e * expf(-zp / h->z_dep);
    float r_dep = r_dep_std * r_dep_std;
    float alpha_n = 0.10277f;
    float chi = fmaxf(0.0f, 1.0f - docv_eff / alpha_n);
    float rx_e = h->r_v + (g_reg * h->sigma_nn) * (g_reg * h->sigma_nn)
                 + (chi * 2.2f * eta_k) * (chi * 2.2f * eta_k) + r_dep;

    float Kx[3] = { 0.0f, 0.0f, 0.0f };
    if (!is_rest || h->shock) {
        float PH_T[3] = {
            Pxp[0] * H[0] + Pxp[1] * H[1] + Pxp[2] * H[2],
            Pxp[3] * H[0] + Pxp[4] * H[1] + Pxp[5] * H[2],
            Pxp[6] * H[0] + Pxp[7] * H[1] + Pxp[8] * H[2]
        };
        float Sx = fmaxf(H[0] * PH_T[0] + H[1] * PH_T[1] + H[2] * PH_T[2] + rx_e, 1e-12f);
        Kx[0] = PH_T[0] / Sx;
        if (!(is_rest && h->shock)) {
            Kx[1] = PH_T[1] / Sx;
            Kx[2] = PH_T[2] / Sx;
        }
    }

    h->x[0] = zp + Kx[0] * ek;
    if (h->x[0] < 0.0f) h->x[0] = 0.0f;
    if (h->x[0] > 1.0f) h->x[0] = 1.0f;
    h->x[1] = u1p + Kx[1] * ek;
    h->x[2] = u2p + Kx[2] * ek;

    float IKH[9], tmp3[9];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            IKH[i * 3 + j] = ((i == j) ? 1.0f : 0.0f) - Kx[i] * H[j];
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            tmp3[i * 3 + j] = IKH[i * 3 + 0] * Pxp[0 * 3 + j]
                            + IKH[i * 3 + 1] * Pxp[1 * 3 + j]
                            + IKH[i * 3 + 2] * Pxp[2 * 3 + j];
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            h->P_x[i * 3 + j] = tmp3[i * 3 + 0] * IKH[j * 3 + 0]
                              + tmp3[i * 3 + 1] * IKH[j * 3 + 1]
                              + tmp3[i * 3 + 2] * IKH[j * 3 + 2]
                              + rx_e * Kx[i] * Kx[j];
        }
    }

    /* Pillar II: Faradaic |I|/Q_nom capacity process noise & physical parameter filter */
    float qth_q_scale = fabsf(current) / fmaxf(h->Q_nom, 0.1f);
    float Pthp[4] = {
        h->P_theta[0] + h->Q_theta[0],
        h->P_theta[1] + h->Q_theta[1],
        h->P_theta[2] + h->Q_theta[2],
        h->P_theta[3] + h->Q_theta[3] * qth_q_scale
    };

    float dst = (bt > 1e-6f) ? (bt * powf(sp, bt - 1.0f)) : 0.0f;
    float df01 = -eta * h->dt * current / 3600.0f;
    float df10 = f_bv * h->R1_base * (1.0f - a1) * current
                 + a1 * (h->dt * dst / (st * t1)) * (x_prev[1] - sp * f_bv * h->R1_base * current);
    float df20 = f_bv * h->R2_base * (1.0f - a2) * current
                 + a2 * (h->dt * dst / (st * t2)) * (x_prev[2] - sp * f_bv * h->R2_base * current);

    float dxm[6] = {
        h->dx_dtheta[0],                 h->dx_dtheta[1] + df01,
        a1 * h->dx_dtheta[2] + df10,     a1 * h->dx_dtheta[3],
        a2 * h->dx_dtheta[4] + df20,     a2 * h->dx_dtheta[5]
    };

    float C_th[2] = {
        -current * h->R0_base + (H_phys[0] * dxm[0] + H_phys[1] * dxm[2] + H_phys[2] * dxm[4]),
        (H_phys[0] * dxm[1] + H_phys[1] * dxm[3] + H_phys[2] * dxm[5])
    };
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 2; c++) {
            h->dx_dtheta[r * 2 + c] = dxm[r * 2 + c] - Kx[r] * C_th[c];
        }
    }

    float rth_e = h->r_theta + (g_reg * h->sigma_nn) * (g_reg * h->sigma_nn) + h->rth_dep_mult * r_dep;
    float Kth[2] = { 0.0f, 0.0f };
    if (!is_rest && !h->shock) {
        float PC_T[2] = {
            Pthp[0] * C_th[0] + Pthp[1] * C_th[1],
            Pthp[2] * C_th[0] + Pthp[3] * C_th[1]
        };
        float Sth = fmaxf(C_th[0] * PC_T[0] + C_th[1] * PC_T[1] + rth_e, 1e-12f);
        Kth[0] = PC_T[0] / Sth;
        Kth[1] = PC_T[1] / Sth;
    }

    h->theta[0] += Kth[0] * ek;
    h->theta[1] += Kth[1] * ek;
    if (h->theta[0] < 0.3f) h->theta[0] = 0.3f;
    if (h->theta[0] > 25.0f) h->theta[0] = 25.0f;
    float q_inv_min = 1.0f / (1.5f * h->Q_nom);
    float q_inv_max = 1.0f / (0.5f * h->Q_nom);
    if (h->theta[1] < q_inv_min) h->theta[1] = q_inv_min;
    if (h->theta[1] > q_inv_max) h->theta[1] = q_inv_max;

    float IKCt[4] = {
        1.0f - Kth[0] * C_th[0], -Kth[0] * C_th[1],
        -Kth[1] * C_th[0],        1.0f - Kth[1] * C_th[1]
    };
    float tmp2[4] = {
        IKCt[0] * Pthp[0] + IKCt[1] * Pthp[2], IKCt[0] * Pthp[1] + IKCt[1] * Pthp[3],
        IKCt[2] * Pthp[0] + IKCt[3] * Pthp[2], IKCt[2] * Pthp[1] + IKCt[3] * Pthp[3]
    };
    h->P_theta[0] = tmp2[0] * IKCt[0] + tmp2[1] * IKCt[1] + rth_e * Kth[0] * Kth[0];
    h->P_theta[1] = tmp2[0] * IKCt[2] + tmp2[1] * IKCt[3] + rth_e * Kth[0] * Kth[1];
    h->P_theta[2] = tmp2[2] * IKCt[0] + tmp2[3] * IKCt[1] + rth_e * Kth[1] * Kth[0];
    h->P_theta[3] = tmp2[2] * IKCt[2] + tmp2[3] * Pthp[3] * 0.0f + tmp2[3] * IKCt[3] + rth_e * Kth[1] * Kth[1];

    if (out_R0) *out_R0 = h->theta[0] * h->R0_base;
    if (out_Qact) *out_Qact = 1.0f / h->theta[1];
    return h->x[0];
}
