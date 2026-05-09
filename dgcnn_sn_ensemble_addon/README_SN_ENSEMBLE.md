# DGCNN SN-input Ensemble Addon

Adds CV-level probability-average ensemble evaluation for SN-input DGCNN checkpoints.

New files:

- `scripts/07_ensemble_cv_sn_input.py`
- `scripts/08_summarize_ensemble_cv_sn_input.py`

New outputs:

- `outputs/ensembles_sn_input/`

The script does not overwrite previous scripts, checkpoints, metrics, or submissions. By default it only loads existing checkpoints. Use `--train-missing` only when you explicitly want missing checkpoints to be trained.
