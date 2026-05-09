# DGCNN + Input-level Stratified Normalization Add-on

This add-on does not overwrite existing baseline scripts or output folders.

New scripts:

- `scripts/04_build_features_sn_input.py`
- `scripts/05_train_cv_sn_input.py`
- `scripts/06_train_final_predict_sn_input.py`

New source package:

- `src/dgcnn_sn_input/`

New output folders:

- `data/features_sn_input/`
- `outputs/metrics_sn_input/`
- `outputs/checkpoints_sn_input/`
- `outputs/submissions_sn_input/`

The experiment uses DE features and applies subject-level z-score normalization before the DGCNN model. The DGCNN variant removes the original input BatchNorm layer so that the precomputed per-subject stratified normalization is not immediately replaced by batch-level normalization.
