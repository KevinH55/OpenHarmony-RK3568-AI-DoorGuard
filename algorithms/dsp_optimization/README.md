# Stage 1: Modern Digital Signal Processing (DSP) Optimization

This module contains the complete RK3568 board C++ benchmark, real hardware CSV logs, analysis scripts, and publication figures for the **Modern Digital Signal Processing** optimization stage (see full technical report in [`docs/07_dsp_signal_detection_kalman.md`](../../docs/07_dsp_signal_detection_kalman.md)).

## Highlights
- **Quantization Noise & Zero-Mean Normalization**: Eliminates UINT8 DC offset (`~127.5`) causing INT8 activation saturation / feature collapse.
- **Hypersphere Matched Filtering + AR(1)-Aware Multi-Frame Neyman-Pearson (NP) LLR Detector**: Under `FAR <= 0.2%` on real RK3568 NPU INT8 1,000-pair LFW scores, improves `PD` from `53.60%` (empirical `eta=0.55`) / `75.67%` (1-frame NP) to **`97.81%` (3-frame NP, `Acc=98.81%`)** and **`99.81%` (5-frame NP @ `FAR=0.1%`, `Acc=99.86%`)**.
- **6-D State-Space Kalman Filter (`C++` on RK3568 Cortex-A55)**: `2.04 μs/frame` real execution time (10,000-run avg), reducing 60-frame steady-state center RMSE by **`34.5%`** (`5.95 → 3.89 px`), frame-23 motion-blur spike from `17.69 → 6.80 px`, and width/height jitter std by **`43.0% / 46.1%`**.

## Directory Layout
```text
dsp_optimization/
├── cpp/
│   ├── dsp_board_eval.cpp   # RK3568 NPU + Cortex-A55 hardware evaluation binary source
│   └── build.sh             # Cross-compilation script (aarch64-linux-gnu-g++)
├── python/
│   ├── analyze_board_data.py     # Recompute exact LFW/NP/Kalman statistics from board CSVs
│   ├── plot_fig1_dsp.py          # Generate Fig 1 (2-stage DSP model diagram)
│   └── plot_real_board_figures.py # Generate Fig 2 (LFW ROC) & Fig 3 (Kalman tracking)
├── data/
│   ├── lfw_scores_int8.csv       # Real RK3568 NPU 1,000-pair LFW INT8 cosine scores
│   ├── kalman_board_track.csv    # Real RK3568 60-frame 640x480 RetinaFace + Kalman track
│   ├── multiframe_board_eval.csv # Real RK3568 200 multi-frame sequences (1,000 NPU runs)
│   └── kalman_cpu_timing.txt     # Cortex-A55 10,000-run Kalman timing (2.04 us)
└── figures/
    ├── fig1_dsp_model.png
    ├── fig2_detection_roc.png
    └── fig3_kalman_tracking.png
```

## Quick Reproduction

### 1. Re-run Statistical Analysis & Plot Figures (No Board Needed)
```bash
cd algorithms/dsp_optimization/python
python3 analyze_board_data.py
python3 plot_fig1_dsp.py
python3 plot_real_board_figures.py
```

### 2. Cross-Compile RK3568 Board Evaluation Binary
```bash
cd algorithms/dsp_optimization/cpp
chmod +x build.sh
./build.sh
# Deploy dsp_board_eval to /data/rknn_env/ on RK3568 and run with ./run_glibc.sh ./dsp_board_eval
```
