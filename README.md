# 🫀 Machine Learning & Deep Learning Based Disease Prediction
### Heart Disease Classification and Stroke Face Detection — A Comparative Study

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

This thesis presents a dual-domain disease prediction system built using machine learning and deep learning techniques:

**Part A — Heart Disease Prediction (Tabular ML)**  
Binary classification on the UCI Cleveland Heart Disease dataset using six classical ML models, four ensemble strategies, deep learning MLP models, and SHAP-based Explainable AI. The Meta-Stacking ensemble achieved the best test accuracy of **90.16%**.

**Part B — Stroke Face Detection (Computer Vision / Deep Learning)**  
Binary image classification (Stroke vs Non-Stroke) using a custom CNN and three transfer learning models: VGG16, ResNet50, and EfficientNet-B0. EfficientNet-B0 achieved the highest accuracy of **99.82%**.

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

### 2. Stroke Face Classification — Part B
- **Kaggle Link:** [Annotated Facial Images for Stroke Classification](https://www.kaggle.com/datasets/abdussalamelhanashy/annotated-facial-images-for-stroke-classification)
- **Size:** 3,749 images — 1,249 Stroke / 2,500 Non-Stroke
- **Class imbalance:** 33.3% stroke / 66.7% non-stroke → handled with class weights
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

### Part B — Stroke Face Detection (CNN Pipeline)

```
Stroke Face Dataset (3,749 images)
            ↓
Image Preprocessing & Deduplication
(pHash near-duplicate removal · 70/15/15 train/val/test split)
            ↓
Data Augmentation
(Horizontal flip · Rotation · Zoom · Brightness · Shift)
            ↓
Model Training (4 architectures)
(Custom CNN · VGG16 · ResNet50 · EfficientNet-B0)
            ↓
Transfer Learning Fine-tuning
(Stage 1: frozen base · Stage 2: top 30% unfrozen)
            ↓
Leakage Robustness Check
(pHash post-dedup validation · hash_size=8 and 16)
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

#### Phase 5 — Ensemble Model Comparison (Test Accuracy)

| Model | Test Accuracy |
|---|---|
| Logistic Regression (threshold tuned) | 86.89% |
| Soft Voting (top 3 models) | ~86–88% |
| Stacking Classifier | 88.52% |
| Optuna-Tuned LightGBM + PolyFeatures | 86.89% |
| Weighted Blend | 86.89% |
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

| Rank | Feature | Clinical Meaning |
|---|---|---|
| 1 | `cat__thal_1` | Thalassemia type |
| 2 | `cat__cp_3` | Chest pain type |
| 3 | `cat__ca_0` | Number of major vessels |
| 4 | `num__thalach` | Maximum heart rate |
| 5 | `num__age` | Patient age |

---

### Part B — Stroke Face Detection

#### CNN Model Comparison (Test Accuracy)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Custom CNN | 97.69% | 96.30% | 96.81% | 96.55% |
| VGG16 (Transfer Learning) | 99.64% | 100.00% | 98.94% | 99.47% |
| ResNet50 (Transfer Learning) | 78.33% | 65.00% | 76.06% | 70.10% |
| **EfficientNet-B0 ← Best** | **99.82%** | **100.00%** | **99.47%** | **99.73%** |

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
