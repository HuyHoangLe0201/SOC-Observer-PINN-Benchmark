# PIDKF reproducibility files

These files accompany “Physics-Informed Dual Kalman Filtering for Lithium-Ion Battery State-of-Charge Estimation under Aging and Cold Conditions” by Huy Hoang Le and Kim-Anh Nguyen.

- `lab_controls/` contains the primary scores for 17 public laboratory records, post hoc controls, paired ablation scores and the Table S14 verification script. `lab_controls/replay/` contains the frozen scripts and observer source for regenerating the two single-component branches of the common-covariance comparison in Table 7.
- `external_benchmark/` contains the frozen startup selector and observer files, source file identifiers, run instructions, and scores and decision logs for the exploratory UCCS comparison in Table 9 and the external Borealis and Stanford results in Table 10 and Tables S12–S13.

From the extracted archive, run `python lab_controls/verify_metrics.py` to check the archived laboratory scores and `python lab_controls/verify_sensitivity.py` to check Table S14 and the absence of knee-based capacity updates on the nine WLTP records. The subdirectory README files give raw-data links, dependency details and replay commands. Raw third-party measurements are obtained from their original repositories.
