# KineGuard-CP v2 — Reproducible Experimental Codebase

## Requirements
```bash
pip install numpy scipy pandas matplotlib
```

## 1. Phase 1 (Controlled Physics-Grounded Simulation + Delayed-Feedback Sensitivity)
```bash
python kineguard_experiment.py
```
Outputs are saved to `./results/`.

## 2. Phase 2 (Real-World Human Biomechanics Validation — PAMAP2 / OpenCap)
- Self-test (no download required):
```bash
python phase2_real_data_validation.py --mode demo --occlusion-rate 0.15 --delay 1
```
- PAMAP2 (download from https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring):
```bash
python phase2_real_data_validation.py --mode pamap2 --data-dir ./PAMAP2_Dataset/Protocol --occlusion-rate 0.15 --delay 1
```
- OpenCap `.mot` files (download from https://simtk.org/projects/opencap):
```bash
python phase2_real_data_validation.py --mode opencap --data-dir ./opencap_mot_files --occlusion-rate 0.15 --delay 1
```
Outputs are saved to `./results_phase2/`.
