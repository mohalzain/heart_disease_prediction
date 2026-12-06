# Heart Disease Prediction Using Machine Learning

Predicting heart disease from 11 routine clinical measurements, and comparing seven models to see how much the choice of model actually matters.

Course project for CS 435 Machine Learning at Qassim University.

## Results

| Model | Test accuracy | Test recall | 5-fold CV accuracy | 5-fold CV ROC-AUC |
| --- | --- | --- | --- | --- |
| Gradient Boosting | **0.929** | **0.97** | 0.871 ± 0.025 | 0.929 ± 0.016 |
| Random Forest | 0.913 | 0.96 | 0.866 ± 0.011 | 0.926 ± 0.008 |
| CatBoost | 0.896 | 0.93 | 0.873 ± 0.013 | 0.925 ± 0.010 |
| Neural Network (PyTorch) | 0.896 | 0.94 | not run | not run |
| AdaBoost | 0.885 | 0.88 | 0.866 ± 0.020 | 0.918 ± 0.016 |
| Logistic Regression | 0.885 | 0.92 | 0.860 ± 0.026 | 0.921 ± 0.023 |
| KNN | 0.880 | 0.93 | 0.868 ± 0.028 | 0.921 ± 0.022 |

Test results are on a held-out set of 183 patients. Recall is for the heart disease class.

**Main finding:** in 5-fold cross-validation all six classical models land between 0.860 and 0.873 accuracy, and their ranges overlap. On this dataset, how the data is prepared matters more than which model you pick. Gradient Boosting was our final model: it missed only 3 of the 101 heart disease patients in the test set.

## Dataset

[Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) by fedesoriano on Kaggle. It merges five public heart disease datasets into 918 patients with 11 features:

- **Numeric:** Age, RestingBP, Cholesterol, MaxHR, Oldpeak
- **Categorical:** Sex, ChestPainType, RestingECG, ST_Slope
- **Binary:** FastingBS, ExerciseAngina
- **Target:** HeartDisease (1 = heart disease, 0 = normal), 55% positive

The dataset is not included in this repo. The notebook downloads it with `kagglehub`.

## What we did

### 1. Cleaning

The dataset has no empty cells, but some values are impossible:

| Problem | Patients | What we did |
| --- | --- | --- |
| RestingBP of 0 | 1 | Dropped |
| Cholesterol of 0 | 171 (18.6%) | Filled (see below) |
| Cholesterol above 600 mg/dL | 1 | Dropped |
| Oldpeak of 6 mm or more | 1 | Dropped |

Final dataset: 915 patients.

### 2. The missing cholesterol

All 171 zeros sit in one block of rows, which suggests one of the source hospitals never recorded cholesterol. Dropping them would lose almost a fifth of the data, so we tested three ways to fill them:

1. **Predict them** with four tuned regressors (Random Forest, AdaBoost, Gradient Boosting, CatBoost), trained only on patients with a real value and without the target as an input. Best R² was 0.049: the other features explain about 5% of cholesterol, so this was rejected.
2. **Keep the zeros and add a missing flag.** About 0.82 accuracy, rejected.
3. **Group median:** replace each zero with the median cholesterol of patients with the same Sex and ChestPainType. This performed best and is what all final models use.

### 3. Modeling

- One-hot encoding with the first category dropped (15 input features)
- Stratified 80/20 split (732 train, 183 test) with a fixed seed, shared by every model
- `StandardScaler` fitted on the training set, used for Logistic Regression, KNN and the neural network
- Classical models tuned with `GridSearchCV` on the training data only
- Neural network in PyTorch: 15 → 16 → 16 → 8 → 1 with ReLU, `BCEWithLogitsLoss`, Adam (lr 0.001), batch size 32, 70 epochs

### 4. Cross-validation

A single test split of 183 patients is noisy: one patient is worth 0.55 accuracy points. To check the results we ran 5-fold stratified cross-validation on all 915 patients, reporting accuracy, recall, precision, F1 and ROC-AUC as mean ± standard deviation. For Logistic Regression and KNN the scaler sits inside a pipeline, so each fold scales on its own training part only.

## Key findings

- **The models are tied.** Cross-validation puts all six classical models within 1.3 accuracy points of each other.
- **Cholesterol was the biggest data problem.** The zeros could not be predicted from the other features.
- **Scaling matters for some models only.** No effect on trees; needed for KNN and the neural network.
- **Deep learning has no advantage here.** With about 730 training patients, bigger networks overfit quickly, and even our small network stopped improving after about 20 epochs.
- **Recall is the metric that matters.** A missed patient goes home untreated; a false alarm only means more tests.

## How to run

```bash
git clone https://github.com/mohalzain/heart_disease_prediction.git
cd heart_disease_prediction
pip install -r requirements.txt
jupyter notebook heart_disease_prediction.ipynb
```

`requirements.txt`:

```
pandas
numpy
matplotlib
seaborn
scikit-learn
catboost
torch
kagglehub
joblib
```

The notebook also runs on Google Colab without any setup.

## Repository structure

```
├── heart_disease_prediction.ipynb   # full analysis: EDA, cleaning, models, evaluation
├── docs/
│   └── report.pdf                   # project report
├── requirements.txt
└── README.md
```

## Future work

- Run the neural network through the same 5-fold cross-validation
- Feature importance with SHAP, to show which measurements drive each prediction
- A simple web interface where a doctor enters the 11 values and gets a risk prediction

## Team

- Mohammed Abdullah Alzain
- Jawad Bader Al-Daijy
- Azzam Saleh Alamil
- Abdulmajeed Aldosari

## References

1. fedesoriano (2021). Heart Failure Prediction Dataset. Kaggle.
2. Chulde-Fernández, B., et al. (2025). Classification of Heart Failure Using Machine Learning: A Comparative Study. *Life*, 15(3), 496.
3. Mahmud, I., et al. (2023). Cardiac Failure Forecasting Based on Clinical Data Using a Lightweight Machine Learning Metamodel. *Diagnostics*, 13(15), 2540.
4. Cheng, D. (2025). Heart Disease Prediction Using Machine Learning Models. *Proceedings of IWADIC 2025*, Atlantis Press.
