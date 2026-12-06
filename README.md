# EdgeTS-C2F

Code and data for the paper *Scale-Matched Coarse-to-Fine Traffic Sign Detection on Edge GPUs: End-to-End Latency, Energy, and Break-Even Analysis*. [Supplementary_Data_S1.zip](supplementary/Supplementary_Data_S1.zip) contains the scale-control results, TT100K competitor comparisons, Jetson measurements, and driving-video evaluation results. The [anonymized 590-frame driving-video benchmark](https://github.com/jucken58/EdgeTS-C2F/releases/download/v1.0/video_590_benchmark_anonymized.zip) is available as a Release asset with COCO-format annotations and documentation.

It compares full-frame inference (640–1280 px), SAHI slicing and a scale-matched coarse-to-fine (c2f) scheme for YOLO11 on TT100K (the refinement stage reuses an existing full-frame model and needs no additional training), measures their end-to-end latency and energy on an NVIDIA Jetson Xavier NX, and fits the stage-level cost model of the paper.

## Contents

| Path | Purpose | Paper |
|---|---|---|
| `evaluation/protolib.py` | Inference and evaluation helpers (deployment protocol: exact S×S input, multi-label NMS, conf 0.001, IoU 0.7, 300 boxes), greedy window selection, replacement fusion, SAHI merge, COCO AP, recall by size | Sections 3.1–3.3 and 3.6 |
| `evaluation/evaluate.py` | Accuracy of full-frame, c2f and SAHI on a split, per seed; `--cache` stores the detections for the post-hoc scripts | Table 2 (PyTorch FP32), Figure 5a, Table S2 |
| `deployment/gpu_pipe.py` | Standard GPU-resident TensorRT pipeline: timing (`valtime`, with `--nosync` and `--events`), predictions (`valacc`, with `--deploy`), decode-only energy baseline (`decodeonly`) | Section 3.4, Tables 1, 4 and A.1 |
| `deployment/gpu_pipe_fused.py` | Fused pipeline with pre-processing and EfficientNMS inside the engines | Section 3.4, Tables 5 and 6, Figure 4b |
| `deployment/fuse_onnx.py` | Adds the input stage and EfficientNMS to an exported ONNX model | Section 3.4 |
| `deployment/build_engines.sh` | Exports ONNX models and builds all FP16 engines (standard and fused) | Section 3.4, Table S20 |
| `deployment/measure.sh` | One gated timing session with energy logging (`sync` or `events` mode) | Section 3.6, Table B.2, Tables S4, S4b and S10 |
| `deployment/deploy_accuracy.sh` | Test predictions of the standard pipeline with the post-processing of the timing runs | Section 4.1, Table 2 (standard TensorRT FP16), Tables A.2 and S18 |
| `analysis/cost_model.py` | T = U + E + O with CUDA-event engine times, ρ(k), break-even and 15 % factors, back-solved k, out-of-sample predictions | Section 3.5, Table 6, Figures 4 and 8, Tables A.1 and S16–S17 |
| `analysis/energy.py` | Run energy per image, decode-only baseline and decoding-corrected energy | Sections 3.6 and 4.3, Tables 4, 5 and 8, Tables S4, S4b, S8b and S11 |
| `analysis/deploy_metrics.py` | Precision, recall and F1 at the deployment threshold (class-aware, IoU ≥ 0.5) | Table A.2, Tables S14 and S18 |
| `analysis/paired_stats.py` | Paired comparison of c2f with the other methods over seeds (Welch as sensitivity analysis) | Table B.1, Figure 2 |
| `analysis/bootstrap.py` | Latency or energy at matched accuracy (linear and PCHIP) with a seed-level bootstrap | Supplementary Table S22 |
| `analysis/posthoc/coverage.py` | P/R/F1 at 0.25 (five seeds), two-stage coverage, signs outside the refined windows | Supplementary Tables S14, S15 and S19 |
| `analysis/posthoc/ablation.py` | Refiner-scale and window-selection ablations (validation, five seeds) | Figure 7, Table S6 |
| `analysis/posthoc/refiner_scale_scan.py` | Refiner input scan with fixed 1280-trained weights (validation) | Figure 7a, Table S12 |
| `analysis/posthoc/neardup_hash.py`, `neardup.py` | Near-duplicate test scenes (pHash/dHash) and the test results without them | Section 4.7, Tables S13, S13b and S21 |
| `data/neardup_test_vs_trainval.csv` | Output of `neardup_hash.py` for TT100K45 (nearest train/val image and Hamming distances) | Section 4.7 |
| `supplementary/Supplementary_Tables.xlsx` | Supplementary data Tables S1–S22 (per-seed results, per-session timing, configuration grids, energy audit, cost-model components, bootstrap); sheet README describes every table | Appendix A and Data availability statement |
| `supplementary/Document_S1_protocol.docx` | English translation of the experimental protocol fixed before the test evaluation, with addenda and timeline | Section 3.6 and Data availability statement |

## Data

TT100K (45 classes) with the split of our companion repository: download TT100K as described in [EdgeTS-YOLO](https://github.com/jucken58/EdgeTS-YOLO) (`data/DOWNLOAD.md`), use the split lists in `data/splits/`, and create the COCO ground truth with `evaluation/make_coco_gt.py` there. Images are 2048 × 2048; the scripts expect `images/{val,test}/*.jpg`.

## Weights

The release contains the seed-0 weights needed to reproduce c2f and the timing: `yolo11n_{640,896,1024,1280}_s0.pt` and `yolo11s_{640,1280}_s0.pt`, with SHA-256 sums in `SHA256SUMS.txt`. The YOLO11n weights are the same as in EdgeTS-YOLO. The [v1.0 release](https://github.com/jucken58/EdgeTS-C2F/releases/tag/v1.0) also provides 16 YOLO11n checkpoints for seeds 1–4 in four ZIP archives, one per training resolution (640, 896, 1024, and 1280 px).

## Environment

- Accuracy (`evaluation/`): Python 3.11, `pip install -r requirements.txt`.
- Jetson Xavier NX: JetPack 5 (L4T R35.6.5), TensorRT 8.5.2 (`trtexec`), PyTorch 2.1 and torchvision 0.16 from NVIDIA, `ultralytics==8.4.166`, `onnx`. Power mode 8 (20 W, 6 cores), `jetson_clocks`, desktop disabled, passwordless `sudo` for `nvpmodel`, `jetson_clocks` and `tegrastats`.

## Reproducing the results

```bash
# 1. Accuracy (any machine): five seeds of every method
python evaluation/evaluate.py --images TT100K45/images/test --gt gt_test.json --weights weights \
       --methods full640 full896 full1024 full1280 c2f sahiA sahiB --seeds 0 1 2 3 4 --cache cache_test --out acc_test.csv

# 2. Engines (Jetson)
bash deployment/build_engines.sh weights engines            # YOLO11n
bash deployment/build_engines.sh weights engines_s yolo11s  # YOLO11s: full 640, full 1280 and refiner only

# 3. Timing and energy (Jetson): three synchronized sessions per pipeline, two uninstrumented sessions with CUDA events
for s in 1 2 3; do bash deployment/measure.sh engines TT100K45/images/test timing $s standard; done
for s in 1 2 3; do bash deployment/measure.sh engines TT100K45/images/test timing $s fused; done
for s in 1 2;   do bash deployment/measure.sh engines TT100K45/images/test timing $s standard events; done

# 4. Deployment predictions (Jetson)
bash deployment/deploy_accuracy.sh engines TT100K45/images/test deploy

# 5. Analysis (any machine)
python analysis/cost_model.py --standard timing/standard_s{1,2,3} --events timing/events_s{1,2} --fused timing/fused_s{1,2,3}
python analysis/energy.py --runs timing/standard_s{1,2,3} --runs-fused timing/fused_s{1,2,3} --decode timing/events_s{1,2} --out energy.csv
python analysis/bootstrap.py --acc acc_test.csv --cost energy.csv --pipeline standard   # --col mJ_corrected for energy
python analysis/bootstrap.py --acc acc_test.csv --cost energy.csv --pipeline fused
python analysis/deploy_metrics.py --gt gt_test.json --preds deploy/test_*_preds.json
python analysis/paired_stats.py --acc acc_test.csv

# 6. Post-hoc analyses (any machine; these were added after the main test evaluation, see Document S1)
python analysis/posthoc/coverage.py --gt gt_test.json --cache cache_test --out-dir posthoc
python analysis/posthoc/neardup.py --gt gt_test.json --cache cache_test --neardup data/neardup_test_vs_trainval.csv --out-dir posthoc
python evaluation/evaluate.py --images TT100K45/images/val --gt gt_val.json --weights weights --methods full640 --seeds 0 1 2 3 4 --cache cache_val --out acc_val.csv
python analysis/posthoc/ablation.py --images TT100K45/images/val --gt gt_val.json --weights weights --cache cache_val --out ablation_val.csv
python analysis/posthoc/refiner_scale_scan.py --images TT100K45/images/val --gt gt_val.json --weights weights --out scale_scan_val.csv
```

The five-seed accuracy and the ablations need the weights of seeds 1–4 (see Weights).

For YOLO11s, run `cost_model.py` on its sessions with `--k 0.610` to predict its fused latency with the factor calibrated on YOLO11n (Table 6, Figure 8). With the measurements of the paper, step 5 gives for YOLO11n ΔE = 7.12 ms, ΔO = 7.78 ms, ρ(1) = 1.018, k_be = 0.91, k_15 = 0.32 and back-solved k = 0.611 (full-frame 1280) and 0.608 (c2f), and for YOLO11s back-solved k = 0.628 and 0.596 and fused-latency errors of −0.4 % and +0.7 % with k = 0.610. The paper reports ΔO = 7.79 ms, 0.595 and +0.6 %; these last-digit differences arise because the paper computes from session means rounded to 0.01 ms and, for YOLO11s, uses one common upload time for both methods.

Configurations (c2f: τ = 0.05, 1024-px windows, K ≤ 2, refinement at 640 px with the 1280-trained model; SAHI-A: 9 tiles of 1024 px, GREEDYNMM; SAHI-B: 4 tiles of 1280 px, NMS) are the defaults of the scripts.

## License

AGPL-3.0 (as Ultralytics).
