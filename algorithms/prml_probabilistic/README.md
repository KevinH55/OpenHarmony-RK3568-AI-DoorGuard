# Stage 2: PRML Post-Hoc Probabilistic Framework (`ARD-HST-PLDA` + `UP-BLR` + `VB-tLDS`)

This module contains the complete zero-retraining **Pattern Recognition & Machine Learning (PRML)** post-hoc probabilistic framework, RK3568 C++ feature extraction / microsecond edge benchmark tools, verified JSON results, and 300-DPI figures (see full technical report in [`docs/08_prml_heteroscedastic_vb_tlds.md`](../../docs/08_prml_heteroscedastic_vb_tlds.md)).

## Highlights (Evaluated on Physical RK3568 NPU: 8,606 Clean + 7,485 Degraded LFW + 60-Frame Track)
- **`ARD-HST-PLDA` (PX-EM + Unnormalized Norm Heteroscedasticity + ARD Pruning)**: Compresses `512-D → M* = 96.9 ± 0.3` (`5.28×` gallery compression, `388 B/ID`), achieves 0 ELBO monotonicity violations, decouples `Spearman(E[u], norm): +0.3414 → +0.0139`, and eliminates INT8 vs FP16 quantization accuracy gap (`0.9896` vs `0.9892`).
- **`UP-BLR` (Dual-Uncertainty Laplace-Probit + Closed-Form Asymmetric Ternary Reject)**: Raises 10-fold LFW INT8 `AUC 0.9582 → 0.9914`, cuts `EER` by **`62.4%`** (`10.65% → 4.00%`), boosts `TAR@FAR=0.1%` by **`+26.73 pp`** (`54.90% → 81.63%`), cuts `NLL` by **`55.2%`** (`0.2564 → 0.1149`), achieves lowest NLL on all 4 real degradation shifts, and lowers asymmetric Bayes risk by **`42%–53%`**.
- **`UW-SeqES` (Quality-Gated Multi-Frame Sequential Early Stopping)**: Reaches `98.00%` accuracy in `1.86` avg frames (`76.3 ms`) on clean streams and `96.67%` in `2.30` avg frames (`94.4 ms`) under corruptions.
- **`VB-tLDS` (Online Variational Heavy-Tailed Student-t LDS, `nu=2`)**: Lowers 60-frame RK3568 RMSE from `5.917 → 3.693 (Std KF) → 3.221 px` (`-12.8%` vs Std KF), cuts frame-23 blur spike by **`50.4%`** (`7.85 → 3.89 px`), and frame-45 lag by **`79.8%`** (`3.26 → 0.66 px`).
- **RK3568 Cortex-A55 C++ Overhead**: Full 1:1 post-hoc pipeline (`M*=96`) takes **`147.5 μs/frame`** (`0.35%` of `41.03 ms` INT8 frame cycle) with 4-decimal parity against Python.

## Directory Layout
```text
prml_probabilistic/
├── cpp/
│   ├── prml_feat_dump.cpp     # RK3568 NPU batch feature & raw-norm extractor (FP16 + INT8)
│   ├── prml_infer_bench.cpp   # RK3568 Cortex-A55 microsecond benchmark & VB-tLDS parity test
│   ├── build.sh               # Cross-compilation script (aarch64-linux-gnu-g++)
│   ├── run_board1000.sh       # Board helper: extract 1,000-pair LFW subset via hdc
│   └── run_lfw_full.sh        # Board helper: extract 8,606 clean + 7,485 degraded LFW via hdc
├── python/
│   ├── ard_hst_plda.py        # PX-EM Heteroscedastic Student-t PLDA + ARD pruning
│   ├── up_blr.py              # Dual-Uncertainty Laplace-Probit BLR + ternary reject bounds
│   ├── seq_early_stop.py      # Quality-gated multi-frame sequential early stopping (UW-SeqES)
│   ├── vb_tlds.py             # Online VB-tLDS, Huber-KF, standard KF, and RTS smoother
│   ├── baselines.py           # PCA/PPCA/KPCA, EM-GMM/VB-GMM, LDA/LR/SVM/GPC/GBDT/Stacking
│   ├── prepare_lfw_sets.py    # Build LFW View-2 union + 6 doorway degradation packs
│   ├── run_all_experiments.py # Leak-free 10-fold Exp 1–4 benchmark suite
│   ├── run_exp5_tracking.py   # Exp 5 VB-tLDS 60-frame tracking benchmark (runs offline!)
│   ├── plot_architecture.py   # Generate Fig 0 (3-layer post-hoc PRML architecture)
│   ├── plot_figures.py        # Generate Figs 1–5 (300 DPI composite figures)
│   └── requirements.txt
├── results/                   # Verified RK3568 JSON outputs (exp1..exp5*.json)
└── figures/                   # 300-DPI publication figures (fig0..fig5)
```

## Quick Reproduction

### 1. Re-run Exp 5 (`VB-tLDS` Tracking) & Architecture Diagram Immediately (No Board or LFW Download Needed)
```bash
cd algorithms/prml_probabilistic/python
pip install -r requirements.txt
python3 run_exp5_tracking.py
python3 plot_architecture.py
```

### 2. Re-run Full 10-Fold Exp 1–4 Suite
Place the RK3568-extracted `lfw_prep/`, `lfw_clean/`, and `lfw_deg/` folders inside `algorithms/prml_probabilistic/data/` (or set `PRML_DATA_DIR=/path/to/data`), then run:
```bash
python3 run_all_experiments.py
python3 plot_figures.py
```

### 3. Cross-Compile RK3568 Board C++ Tools
```bash
cd algorithms/prml_probabilistic/cpp
chmod +x build.sh
./build.sh
# Push prml_infer_bench and kalman_board_track.csv to RK3568 /data/rknn_env/ and run:
#   ./run_glibc.sh ./prml_infer_bench 96 /data/rknn_env/kalman_board_track.csv
```
