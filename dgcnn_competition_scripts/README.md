# DGCNN 比赛适配脚本

把本压缩包解压到服务器项目根目录 `/home/uu202313427/DGCNN` 后运行。

## 目录假设

支持两种 raw 结构：

```text
DGCNN/data/raw/DEP/*.mat
DGCNN/data/raw/HC/*.mat
DGCNN/data/raw/test/*.mat
```

或：

```text
DGCNN/data/raw/train/DEP/*.mat
DGCNN/data/raw/train/HC/*.mat
DGCNN/data/raw/test/*.mat
```

训练 mat 需要包含：`EEG_data_neu`, `EEG_data_pos`。
测试 mat 需要包含：`test_eeg_c`。

## 推荐运行顺序

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate dgcnn
cd /home/uu202313427/DGCNN

python scripts/00_check_dataset.py --root .
python scripts/01_build_features.py --root . --window-sec 5 --stride-sec 5 --norm subject_minmax --overwrite
python scripts/02_train_cv.py --root . --window-sec 5 --stride-sec 5 --norm subject_minmax --epochs 80 --folds 5
python scripts/03_train_final_predict.py --root . --window-sec 5 --stride-sec 5 --norm subject_minmax --epochs 80
```

长时间运行：

```bash
mkdir -p outputs/logs
nohup python -u scripts/02_train_cv.py --root . --window-sec 5 --stride-sec 5 --norm subject_minmax --epochs 80 --folds 5 > outputs/logs/train_cv_de_5s.log 2>&1 &
tail -f outputs/logs/train_cv_de_5s.log
```

生成提交文件位置：

```text
outputs/submissions/submission_dgcnn_de_w5p0_s5p0_subject_minmax_seed42.xlsx
```
