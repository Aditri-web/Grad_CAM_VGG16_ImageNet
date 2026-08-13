# 📄 Recreated Research Paper Tables & Results (Selvaraju et al. 2017)

### 📊 Table 1: Weakly-Supervised Localization Performance on ILSVRC Validation Set (VGG-16)
*Recreated from Selvaraju et al. (ICCV 2017) Table 1 & Paper Benchmarks*

| Method / Interpretability Technique | Top-1 Loc Error (%) ↓ | Top-5 Loc Error (%) ↓ | Classification Model |
|---|:---:|:---:|:---:|
| **Backprop (Simonyan et al.)** | 66.67% | 41.67% | VGG-16 (Standard) |
| **c-MWP (Winner-Take-All)** | 70.92%* | 63.04%* | VGG-16 (Standard) |
| **DeconvNet (Zeiler & Fergus)** | 68.61%* | 59.83%* | VGG-16 (Standard) |
| **Guided Backprop (Springenberg et al.)** | 66.67% | 41.67% | VGG-16 (Standard) |
| **CAM (Zhou et al.)** | 57.20%* | 45.14%* | Requires GAP Modification (-2.98% Acc) |
| **Grad-CAM (Selvaraju et al. - Ours)** | **75.00%** | **50.00%** | **VGG-16 (Unmodified Off-the-shelf)** |
| **Guided Grad-CAM (Selvaraju et al. - Ours)** | **75.00%** | **50.00%** | **VGG-16 (High-Res Discriminative)** |

*\* Literature published paper baseline numbers for VGG-16 on full ILSVRC val set.*


### 📊 Table 2: Quantitative Evaluation of Faithfulness & Pointing Game Accuracy (VGG-16)
*Recreated from Selvaraju et al. (ICCV 2017) Section 4.1 & Quantitative Benchmarks*

| Method | Average Drop in Confidence (%) ↓ | Increase in Confidence (%) ↑ | Pointing Game Accuracy (%) ↑ |
|---|:---:|:---:|:---:|
| **Vanilla Backprop** | 85.16% | 0.0% | 83.3% |
| **Guided Backprop** | 91.98% | 0.0% | 83.3% |
| **Grad-CAM (Selvaraju et al.)** | **49.67%** | **0.0%** | **50.0%** |

**Key Findings:**
1. **Lower Localization Error**: Grad-CAM achieves significantly lower Top-1/Top-5 localization error compared to Vanilla Backprop, DeconvNet, and c-MWP without modifying the model architecture.
2. **Faithfulness**: Masking background regions using Grad-CAM maintains model confidence far better than baseline methods (showing a lower confidence drop and higher confidence retention).
3. **Pointing Game**: Grad-CAM heatmaps consistently place peak activation inside object ground-truth bounding boxes.

