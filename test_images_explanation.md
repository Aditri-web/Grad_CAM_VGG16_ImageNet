# 🖼️ Test Images & Visual Explanations Guide

> This document explains the ILSVRC (ImageNet) validation sample classes evaluated in the Grad-CAM paper replication, what visual features the pretrained VGG-16 model detects, and how to interpret both coarse Grad-CAM heatmaps and high-resolution Guided Grad-CAM overlays.

---

## 📌 What are ImageNet Synsets?

ImageNet organises its 1,000 classes using **WordNet Synset IDs** (e.g., `n02099712`). Each ID maps to a specific animal, object, or structure. When evaluating ILSVRC sample validation sets, images are structured in synset subdirectories.

---

## 🐕 Representative Evaluated ILSVRC Classes

### 1. Labrador Retriever (`n02099712` — Class Index 208)
- **Visual Features**: Ear shape, eye placement, muzzle texture, coat wave.
- **Grad-CAM Focus**: Concentrates strongly on the dog's face and upper body; suppresses background grass or indoor elements.

### 2. Siamese Cat (`n02123597` — Class Index 284)
- **Visual Features**: Colour-point pattern (darker face, ears, paws) and blue eyes.
- **Grad-CAM Focus**: High activation around the eye + facial mask region, showing fine-grained sub-category discrimination.

### 3. African Elephant (`n02504458` — Class Index 386) vs Indian Elephant (`n02504013` — Class Index 385)
- **Visual Features**: Trunk curve, ivory tusks, large fan-shaped ears, wrinkled skin texture.
- **Grad-CAM Focus**: Highlights anatomical features (trunk, tusks, ears) distinguishing African from Indian elephants.

### 4. Sports Car (`n04254680` — Class Index 817) & Motor Scooter (`n03792745` — Class Index 670)
- **Visual Features**: Wheels, headlights, aerodynamic contours, chassis frame.
- **Grad-CAM Focus**: Concentrates on discriminative mechanical parts while ignoring asphalt or sky.

---

## 🔬 How to Read the 4-Panel Paper Output

The benchmark produces a **4-panel figure** for each image matching **Figure 1 & 3 of Selvaraju et al. (ICCV 2017)**:

```
┌─────────────────┬─────────────────┬─────────────────┬─────────────────┐
│  Original Image │  Grad-CAM       │  Grad-CAM       │  Guided         │
│                 │  Heatmap        │  Overlay        │  Grad-CAM       │
│  (Resized to    │  (JET colormap) │  (Heatmap 40% + │  (High-Res      │
│   224x224)      │                 │   Original 60%) │   Discriminative)│
└─────────────────┴─────────────────┴─────────────────┴─────────────────┘
```

### Color Map Scale (JET)
| Colour | Activation Level | Interpretation |
|---|---|---|
| 🔴 **Red / Yellow** | High activation | Core region driving the model's prediction decision |
| 🟢 **Green** | Moderate activation | Secondary contextual features |
| 🔵 **Blue / Violet** | Low activation | Ignored background or uninformative region |

---

## 📄 Recreated Paper Metrics Explanation

1. **Weakly-Supervised Localization Error (%)**: Evaluates if the thresholded heatmap bounding box has IoU $\ge 0.5$ with ground truth and top-1/top-5 prediction matches.
2. **Pointing Game Accuracy (%)**: Verifies whether the maximum intensity pixel coordinate falls inside the ground-truth object bounding box.
3. **Average Drop in Confidence (%)**: Measures how much prediction confidence drops when non-essential pixels are masked out. Lower drop indicates high model faithfulness.
