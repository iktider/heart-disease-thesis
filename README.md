# 🫀 Machine Learning & Deep Learning Based Disease Prediction
### Heart Disease Prediction Using Ensemble Learning, Deep Learning, and Facial Image Analysis: A Multimodal Machine Learning Approach

> **B.Sc. Thesis Project**  
> Department of Computer Science and Engineering  
> **North South University**  
> **Supervisor:** Dr. Mohammad Shifat-E-Rabbi [MSRb]

---

## 👥 Authors

| Student ID | Name |
|---|---|
| 2212423042 | Farhan Iktider |
| 2212851042 | Fahima Jinnurine Sami |
| 2212225042 | Tanushree Das |

---

## 📌 Project Overview
This thesis presents a dual-domain, multimodal cardiovascular disease prediction system built using machine learning and deep learning techniques. The system approaches heart disease detection from two independent but complementary angles — clinical tabular features and facial image analysis.
**Part A — Heart Disease Prediction (Tabular ML)**  
Binary classification on the UCI Cleveland Heart Disease dataset using six classical ML models, four ensemble strategies, deep learning MLP models, and SHAP-based Explainable AI. The Meta-Stacking ensemble achieved the best test accuracy of **90.16%**.

**Part B —  Cardiovascular Disease Detection from Facial Images
Stroke and coronary heart disease share the same root cause — atherosclerosis — and produce overlapping visible facial biomarkers including Frank's Sign (diagonal earlobe crease), xanthelasma (fatty deposits around the eyes), arcus corneae, and facial asymmetry. Based on this established medical connection, we leverage a stroke facial image dataset as a proxy for cardiovascular pathology detection. Four CNN architectures were trained and evaluated: a custom CNN baseline and three transfer learning models (VGG16, ResNet50, EfficientNet-B0). VGG16 achieved the highest post-deduplication accuracy of **100.00%** on a verified leakage-free test set.

---

## 📊 Datasets

### 1. Heart Disease (Cleveland) — Part A
- **Kaggle Link:** [Heart Disease Cleveland Dataset](https://www.kaggle.com/datasets/ritwikb3/heart-disease-cleveland)
- **Size:** 303 patients × 14 clinical features
- **Target:** Binary — `0` = No Disease, `1` = Disease
- **File included in repo:** `data/Heart_disease_cleveland_new.csv`

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG results |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression (exercise vs rest) |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels (0–3) |
| `thal` | Thalassemia type |
| `target` | **Label:** 0 = No Disease, 1 = Disease |

### 2. Stroke Facial Images for Cardiovascular Detection — Part B
**Source:** Elhanashi et al. — "Annotation Facial Images for Stroke Classification Acute vs Non Acute", IEEE ICDS 2024
- **Kaggle Link:** [Annotated Facial Images for Stroke Classification](https://www.kaggle.com/datasets/abdussalamelhanashy/annotated-facial-images-for-stroke-classification)
- **Size:** 3,749 images — 1,249 Stroke / 2,500 Non-Stroke
- **Class imbalance:** 33.3% stroke / 66.7% non-stroke → handled with class weights
- **Cross-domain framing:** Stroke patients and heart disease patients share visible facial biomarkers arising from common cardiovascular pathology (atherosclerosis). The model trained on stroke facial images therefore functions as a proxy detector for cardiovascular risk in general.
- **Note:** Images are **not included** in this repo due to size. Download directly from Kaggle.

---

## 🏗️ Repository Structure

```
heart-disease-thesis/
│
├── 📓 notebook/
│   └── heart-disease-thesis.ipynb     ← Full notebook (67 cells, all outputs)
│
├── 📁 data/
│   └── Heart_disease_cleveland_new.csv  ← Cleveland dataset (303 rows)
│
├── 📁 results/                          ← Auto-generated when notebook runs
│   ├── phase3_leaderboard.csv
│   ├── phase4_threshold_results.csv
│   ├── phase5_model_comparison.csv
│   ├── phase6_dl_results.csv
│   ├── phase6B_cnn_results.csv
│   └── phase6B_robustness_check.csv
│
├── 📁 figures/                          ← Auto-generated when notebook runs
│   ├── threshold_curve.png
│   ├── cm_stacking.png
│   ├── cm_meta_stacking.png
│   ├── shap_bar_importance.png
│   ├── shap_beeswarm_summary.png
│   ├── mlp_model1_history.png
│   ├── mlp_model2_history.png
│   └── cnn_training_curves.png
│
├── 📄 README.md
└── 📄 .gitignore
```

---

## 🔬 Methodology

### Part A — Heart Disease (ML Pipeline)

```
Cleveland Dataset (303 records, 14 features)
            ↓
Data Pre-processing
(80/20 stratified split · ColumnTransformer · StandardScaler + OneHotEncoder)
            ↓
Phase 3 — Single Model Training & Tuning
(6 Classifiers · RandomizedSearchCV · 10-Fold Stratified CV)
            ↓
Phase 4 — Threshold Optimization
(LogReg OOF threshold scan · 0.1 to 0.9)
            ↓
Phase 5 — Ensemble Modeling
(Soft Voting · Stacking · Optuna LightGBM · Weighted Blend · Meta-Stacking)
            ↓
Phase 6 — Deep Learning MLP
(Model 1: 13→64→32→1 · Model 2: 13→64→32→16→1 + BatchNorm)
            ↓
SHAP — Explainable AI
(Global feature importance · Beeswarm plot on Optuna LightGBM)
```

### Part B —Cardiovascular Disease Detection from Facial Images (CNN Pipeline)

```
Stroke Facial Dataset (3,749 images — used as cardiovascular proxy)
            ↓
Pre-Augmentation Leakage Detection
(pHash analysis — 59.9% train/test overlap discovered)
            ↓
Group-Aware Deduplication
(pHash clustering → whole duplicate groups assigned to single split)
            ↓
Image Preprocessing & Augmentation
(224×224 · Normalize · Flip · Rotation · Zoom · Brightness — train only)
            ↓
Model Training (4 architectures — all with class_weight balancing)
(Custom CNN · VGG16 · ResNet50 · EfficientNet-B0)
            ↓
Two-Stage Transfer Learning Fine-tuning
(Stage 1: frozen base, train head · Stage 2: unfreeze top layers, lr=1e-5)
            ↓
Post-Dedup Leakage Robustness Verification
(pHash check at hash_size=8 and hash_size=16 · Confirmed 0.0% leakage)
            ↓
Grad-CAM Explainability
(VGG16 — heatmaps confirm activation on biomarker-relevant facial regions)
```

---

## 📈 Results

### Part A — Heart Disease

#### Phase 3 — Single Model CV Leaderboard (10-Fold)

| Rank | Model | CV Accuracy |
|---|---|---|
| 1 | Logistic Regression | 84.72% |
| 2 | ExtraTrees | 83.43% |
| 3 | HistGradientBoosting | 83.03% |
| 4 | SVC | 82.63% |
| 5 | XGBoost | 82.18% |
| 6 | LightGBM | 81.78% |

#### Phase 4 — Threshold Optimization (Logistic Regression)

| Setting | Value | 
|---|---|
| Best OOF threshold | 0.505 |
| OOF Accuracy | 85.12% |
| Final Test Accuracy | 88.52% |

#### Phase 5 — Ensemble Model Comparison (Test Accuracy)

| Model | Test Accuracy |
|---|---|
| Logistic Regression (threshold tuned) | 88.52% |
| Soft Voting (top 3 models) | 86.89% |
| Stacking Classifier | 86.89% |
| Optuna-Tuned LightGBM + PolyFeatures | 86.89% |
| Weighted Blend | 88.52% |
| **Meta-Stacking ← Best** | **90.16%** |

#### Meta-Stacking Confusion Matrix (Test Set — 61 samples)

|  | Predicted: No Disease | Predicted: Disease |
|---|---|---|
| **Actual: No Disease** | 29 (TN) | 4 (FP) |
| **Actual: Disease** | 2 (FN) | 26 (TP) |

#### Phase 6 — Deep Learning MLP (Heart Disease)

| Model | Architecture | Test Accuracy |
|---|---|---|
| MLP Model 1 | 13 → 64 → 32 → 1 | 85.25% |
| MLP Model 2 | 13 → 64 → 32 → 16 → 1 + BatchNorm | 80.33% |

#### SHAP — Top 5 Most Important Features

rank	feature	            mean_abs_shap
1	cat__cp_3	            0.47118744
2	cat__ca_0	            0.42316182
3	cat__thal_1	            0.395488489
4	cat__thal_3	            0.190367189
5	num__chol oldpeak	0.101172551
6	cat__slope_1	0.078089442
7	num__age chol	0.072259339
8	cat__exang_0	0.054211224
9	num__age oldpeak	0.051016659
10	cat__sex_0	            0.038629096

---

### Part B — Cardiovascular Disease Detection from Facial Images

#### Pre deduplication CNN Model Comparison (Test Accuracy)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Custom CNN | 97.69% | 96.30% | 96.81% | 96.55% |
| VGG16 (Transfer Learning) | 99.64% | 100.00% | 98.94% | 99.47% |
| ResNet50 (Transfer Learning) | 78.33% | 65.00% | 76.06% | 70.10% |
| **EfficientNet-B0 ← Best** | **99.82%** | **100.00%** | **99.47%** | **99.73%** |

#### Post deduplication CNN Model Comparison (Test Accuracy)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Custom CNN | 99.65% | 100.00% | 98.95% | 99.47% |
| **VGG16 (Transfer Learning)← Best Clean Model** | **100.00%** | **100.00%** | **100.00%** | **100.00%** |
| ResNet50 (Transfer Learning) | 85.13% | 74.21% | 85.86% | 79.61% |
| EfficientNet-B0  | 100.00% | 100.00% | 100.00% | 100.00% |

#### Data Integrity
- Pre-dedup leakage rate: **59.9%** (near-duplicate images detected and removed)
- Post-dedup leakage rate: **0.0%** (confirmed via pHash at hash_size=16)
- All reported accuracies represent **genuine generalization performance**

---

## 🧠 Key Technical Details

| Setting | Value |
|---|---|
| Random Seed | `42` throughout |
| Cross-Validation | `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` |
| Train/Test Split (Heart Disease) | 80% / 20% stratified (242 train, 61 test) |
| Train/Val/Test Split (Stroke Images) | 70% / 15% / 15% |
| Preprocessor | `ColumnTransformer` — `StandardScaler` + `OneHotEncoder` |
| Poly Preprocessor | `PolynomialFeatures(degree=2)` → `StandardScaler` |
| Optuna Trials | 50 trials for LightGBM |
| CNN Image Size | 224 × 224 px |
| Batch Size | 32 |
| Platform | Kaggle Notebooks (GPU T4 x2) |
| Python Version | 3.12 |

---

## ⚙️ How to Run

### Kaggle (Recommended)

1. Go to [kaggle.com](https://www.kaggle.com) and create a free account
2. Create a new Notebook and upload `heart-disease-thesis.ipynb`
3. Add both datasets via **+ Add Data**:
   - [Heart Disease Cleveland](https://www.kaggle.com/datasets/ritwikb3/heart-disease-cleveland)
   - [Stroke Face Dataset](https://www.kaggle.com/datasets/abdussalamelhanashy/annotated-facial-images-for-stroke-classification)
4. Set **Settings → Accelerator → GPU T4 x2**
5. Click **Run All**

### Dependencies

```bash
pip install lightgbm optuna shap xgboost imagehash tensorflow scikit-learn pandas numpy matplotlib seaborn Pillow
```

---

## 📋 Notebook Cell Map (67 Cells)

| Phase | Cells | Description |
|---|---|---|
| Phase 1 | 1–5 | Environment setup, Kaggle paths, library install |
| Phase 2 | 6–15 | Data loading, EDA, feature/target split, train/test split |
| Phase 3 | 16–26 | 6 ML models + RandomizedSearchCV + CV leaderboard |
| Phase 4 | 27–30 | Threshold optimization on best single model (LogReg) |
| Phase 5 | 31–38 | SoftVoting, Stacking, Optuna-LGBM, WeightedBlend, MetaStacking + SHAP |
| Phase 6 | 39–47 | MLP deep learning on heart disease (tabular) |
| Phase 6B | 48–67 | Stroke face CNN — preprocessing, dedup, Custom CNN, VGG16, ResNet50, EfficientNet-B0, robustness check |

---

## 📚 References

1. A. S. Osei-Nkwantabisa and R. Ntumy, "Classification and Prediction of Heart Diseases using Machine Learning Algorithms," arXiv, 2024.
2. M. M. Rahman et al., "Feature-Limited Prediction on the UCI Heart Disease Dataset," Computers, Materials & Continua, vol. 74, no. 3, 2023.
3. M. A. Qureshi and S. U. Rehman, "Machine learning-based approach to the diagnosis of cardiovascular diseases," Heliyon, vol. 9, 2023.
4. R. Zakaria et al., "A Hybrid Framework for Heart Disease Prediction using Classical and Deep Learning Approaches," Scientific Reports, 2025.
5. S. Gautam and V. Khanduja, "Early Heart Disease Prediction using Feature Engineering and Machine Learning," Procedia Computer Science, vol. 216, 2023.
6. G. V. R. Teja, "Optimizing Heart Disease Diagnosis with Advanced Machine Learning Models," Computers in Biology and Medicine, 2025.
7. R. A. Khan et al., "Heart disease detection using machine learning methods," Journal of Medical AI, vol. 5, 2023.

---

## 📝 License

This project was developed as an academic thesis at **North South University**. The repository is made available for academic and research purposes only.

---

*Supervised by Dr. Mohammad Shifat-E-Rabbi [MSRb], Department of CSE, North South University*
