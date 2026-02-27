# Forest Cover Type Classification

> **Can we predict the type of trees covering a forest area using only cartographic data — no satellite imagery, no field surveys?**

---

## Problem Statement

Forest management agencies need accurate, up-to-date maps of vegetation cover across vast wilderness areas. Traditional methods rely on expensive remote sensing or manual field surveys, which are time-consuming and difficult to scale across millions of acres of terrain.

This project tackles that challenge using **machine learning**: given a set of cartographic variables (elevation, slope, distance to water and roads, soil type, etc.), can we accurately classify which of 7 forest cover types exists at any given location?

Solving this problem has real-world implications — from wildlife conservation planning and fire risk assessment to resource allocation in national forests. By automating cover type prediction from existing cartographic data, land managers can get accurate vegetation maps at a fraction of the cost and time.

**Our approach:** Train and compare two powerful ensemble classifiers — Random Forest and XGBoost — on the UCI Covertype dataset, then systematically improve both through hyperparameter tuning to find the best-performing model.

---

## Dataset

- **Source:** [Covertype Dataset via KaggleHub](https://www.kaggle.com/datasets/abdullahahmedattahir/covtype)
- **Original Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/31/covertype) — Blackard, J.A. (1998)
- **Size:** 581,012 samples, 54 features
- **Target:** 7 forest cover types (multi-class classification)
- **Key Features:** Elevation, Horizontal Distance to Hydrology, Horizontal Distance to Roadways, Slope, and binary wilderness/soil type indicators

---

## Project Structure

```
Forest_Cover_Type_Classification.ipynb
│
├── Libraries
├── Dataset
├── Exploratory Data Analysis
├── Splitting the Data
├── Random Forest
│   ├── Model Training
│   ├── Model Evaluation
│   └── Hyperparameter Tuning
├── XGBoost
│   ├── Model Training
│   ├── Model Evaluation
│   └── Hyperparameter Tuning
└── Comparison
```

---

## Exploratory Data Analysis

- The dataset has a moderate class imbalance, dominated by **Cover Type 2** (Lodgepole Pine).
- **Elevation** is the most discriminative feature, showing distinct value ranges across cover types.
- Distance-based features show moderate correlations but no problematic multicollinearity for tree-based models.

---

## Models & Results

### Random Forest

**What it is:**
Random Forest is an ensemble learning method that builds a large number of decision trees during training and outputs the class that is the mode of the individual trees' predictions. Each tree is trained on a random bootstrap sample of the data, and at each split, only a random subset of features is considered — a technique called **feature bagging**. This controlled randomness reduces overfitting and makes the model robust to noise, which is especially valuable on a large, high-dimensional dataset like Covertype.

**Why it suits this problem:**
- Handles mixed feature types (continuous + binary) naturally
- Robust to class imbalance with stable recall across minority classes
- Scales well to 581K samples without requiring feature normalization

**Hyperparameter Tuning:**
We used `GridSearchCV` with cross-validation to systematically search over combinations of key hyperparameters: `n_estimators` (number of trees), `max_depth` (controls overfitting), `min_samples_split`, and `min_samples_leaf`. Tuning allowed us to find the sweet spot between model complexity and generalization, pushing accuracy above the already-strong baseline.

| Configuration | Accuracy |
|---|---|
| Baseline | 95.30% |
| Tuned (GridSearchCV) | **95.42%** |

---

### XGBoost

**What it is:**
XGBoost (Extreme Gradient Boosting) is a gradient boosting framework that builds trees **sequentially** — each new tree is trained to correct the errors made by the previous ones. It uses a regularized objective function that penalizes model complexity, making it less prone to overfitting than traditional gradient boosting. XGBoost is well-known for its performance on tabular data and has powered many top results in competitive machine learning.

**Why it suits this problem:**
- Sequential boosting captures complex patterns that parallel ensembles like Random Forest might miss
- Built-in regularization (L1/L2) helps handle the 54-feature space efficiently
- Flexible objective functions and evaluation metrics allow fine-grained control over training

**Hyperparameter Tuning:**
XGBoost's baseline performance (86.82%) was significantly below Random Forest, indicating that default settings left a lot of room for improvement. We used `GridSearchCV` to tune: `n_estimators`, `max_depth`, `learning_rate` (step size shrinkage), `subsample`, and `colsample_bytree`. After tuning, XGBoost improved by nearly **7 percentage points**, demonstrating how sensitive gradient boosting is to its hyperparameters compared to Random Forest.

| Configuration | Accuracy |
|---|---|
| Baseline | 86.82% |
| Tuned (GridSearchCV) | **93.77%** |

---

### Final Comparison

| Model | Accuracy | Improvement from Tuning |
|---|---|---|
| Tuned Random Forest | **95.42%** | +0.12% |
| Tuned XGBoost | 93.77% | +6.95% |

> **Random Forest** outperformed XGBoost overall, with more stable recall across minority classes. XGBoost showed the largest improvement from tuning (+6.95%) but did not surpass Random Forest on this dataset.

---

## Conclusion

This project demonstrated that **cartographic variables alone are sufficient** to predict forest cover types with high accuracy — no satellite imagery or field surveys required.

- **Random Forest** proved to be the stronger model out of the box, benefiting from its ensemble of independent trees and resilience to class imbalance. With tuning, it achieved **95.42% accuracy** and maintained stable performance across all 7 cover types.

- **XGBoost** had a weaker baseline (86.82%) but responded dramatically to hyperparameter tuning, closing much of the gap with a final accuracy of **93.77%**. This highlights that gradient boosting methods are more sensitive to default settings and benefit greatly from careful optimization.

- **Elevation** emerged as the most discriminative feature by a significant margin, reflecting the strong relationship between altitude and vegetation type in Rocky Mountain ecosystems.

- **Class imbalance** (Cover Type 2 dominates the dataset) is an important consideration — accuracy alone can be misleading, and per-class recall metrics provide a more complete picture of model performance.

Future directions could include experimenting with class balancing techniques (SMOTE, class weights), exploring neural network approaches, incorporating additional geographic features, or applying the trained model to unseen wilderness areas for real-world validation.

---

## Libraries Used

```python
numpy, pandas, matplotlib, seaborn
scikit-learn (RandomForestClassifier, GridSearchCV)
xgboost (XGBClassifier)
kagglehub
```

---

## How to Run

1. Clone this repository:
   ```bash
   git clone https://github.com/Moamen-Elgohary/Forest-Cover-Type-Classification
   ```

2. Install the required dependencies:
   ```bash
   pip install xgboost kaggle kagglehub scikit-learn pandas numpy matplotlib seaborn
   ```

3. Open and run the notebook — the dataset will be downloaded automatically via KaggleHub:
   ```bash
   jupyter notebook Forest_Cover_Type_Classification.ipynb
   ```
   Alternatively, the notebook can be run directly in **Google Colab**.

---

## License

Dataset: Blackard, J. (1998). *Covertype* [Dataset]. UCI Machine Learning Repository. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). https://doi.org/10.24432/C50K5N


This project was completed as part of the Elevvo Pathways internship program.
