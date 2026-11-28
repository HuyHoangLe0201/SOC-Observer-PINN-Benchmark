/**
 * @file pidkf.h
 * @brief Canonical Four-Pillar Physics-Informed Dual Kalman Filter (PIDKF-v14) for Embedded BMS
 */

#ifndef PIDKF_H
#define PIDKF_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

#define PIDKF_STATE_DIM 3
#define PIDKF_PARAM_DIM 2

typedef struct {
    /* Core 3-state vector x = [z, U1, U2]^T and 3x3 covariance */
    float x[PIDKF_STATE_DIM];
    float P_x[PIDKF_STATE_DIM * PIDKF_STATE_DIM];

    /* Normalized 2-parameter manifold theta = [s_k, 1/Q_act]^T and 2x2 covariances */
    float theta[PIDKF_PARAM_DIM];
    float P_theta[PIDKF_PARAM_DIM * PIDKF_PARAM_DIM];
    float Q_theta[PIDKF_PARAM_DIM * PIDKF_PARAM_DIM];
    float dx_dtheta[PIDKF_STATE_DIM * PIDKF_PARAM_DIM];

    /* Nominal room-temperature ECM baseline */
    float Q_nom;
    float R0_base;
    float R1_base;
    float C1_base;
    float R2_base;
    float C2_base;
    float dt;
    float a1b2;
    float a2b2;

    /* Pillar I: Two-sided Batch-A Arrhenius & Butler-Volmer priors */
    float gamma_r_cold;
    float gamma_r_hot;
    float gamma_q;
    float t_ref_k;
    float cold_thresh_c;
    float hot_thresh_c;
    float alpha_cold;
    float alpha_hot;
    float s0;
    float i_bv;

    /* Pillar II & III: Uncertainty, depletion & shock state */
    float p0_z_25;
    float p0_z_cold;
    float q_z_25;
    float q_z_cold;
    float r_v;
    float r_theta;
    float k_dep;
    float z_dep;
    float rth_dep_mult;
    uint32_t k_step;
    uint8_t shock;

    /* Pillar IV: Passivity-projected residual MLP & Clarke subgradient */
    float kappa_0;
    float kappa_1;
    float i_max;
    float scale_out;
    float sigma_nn;
    float jac_lam;
    float temp_core;
} PIDKF_Handle_t;

void PIDKF_Init(PIDKF_Handle_t *h, float soc_init, float Q_nom, float R0, float R1, float C1, float R2, float C2, float temp_init);
void PIDKF_InitArrhenius(PIDKF_Handle_t *h, float soc_init, float Q_nom, float R0, float R1, float C1, float R2, float C2,
                         float temp_init, float gamma_r_cold, float gamma_r_hot, float gamma_q);

float PIDKF_Step(PIDKF_Handle_t *h, float current, float voltage, float temperature, float *out_R0, float *out_Qact);

void PIDKF_OCV_NMC(float soc, float *Vocv, float *dVocv);
float PIDKF_NeuralCompensator_ForwardGrad(float I, float T, float z_ocv, float u1_rel, float u2_rel,
                                          float r0_rel, float r0_base, float *out_grad6);
float PIDKF_NeuralCompensator_Forward(float I, float T, float soc_prior, float U1_prior, float U2_prior, float R0_est);

#ifdef __cplusplus
}
#endif

#endif /* PIDKF_H */
