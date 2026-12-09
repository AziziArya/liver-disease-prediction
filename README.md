# Liver Disease Prediction with Machine Learning & Deep Learning

Predicting whether a patient has liver disease from routine blood tests, age and gender on the
**Indian Liver Patient Dataset (ILPD)**. The project covers EDA, statistical tests and feature
engineering, then compares **12 machine-learning models and 3 deep-learning (MLP) models**.

> 🇮🇷 خلاصه‌ی فارسی در [انتهای همین فایل](#فارسی) آمده است.

## Results

570 unique patients (406 with liver disease, 164 without). Stratified 80 / 20 split; models
compared by **5-fold cross-validated ROC-AUC (repeated 3×)** on the training set, then
reported once on the held-out test set (114 patients).

| model | CV ROC-AUC | test ROC-AUC | balanced acc. | recall (patients) | specificity (healthy) |
|---|---|---|---|---|---|
| **Extra Trees** (selected) | **0.731 ± 0.047** | 0.816 | 0.770 | 0.691 | 0.848 |
| SVM (RBF) | 0.725 | 0.823 | 0.548 | 0.975 | 0.121 |
| Gaussian NB | 0.724 | 0.801 | 0.791 | 0.642 | 0.939 |
| Logistic Regression | 0.723 | 0.807 | 0.733 | 0.679 | 0.788 |
| DL Model 3 (Regularized MLP) | – | 0.821 | 0.719 | 0.802 | 0.636 |
| *Baseline: always "patient"* | – | 0.500 | 0.500 | 1.000 | 0.000 |

All 16 rows: [results/model_comparison.csv](results/model_comparison.csv).

![Test ROC-AUC of all models](docs/figures/model_comparison.png)

**What this means:** every model beats the "always patient" baseline, but separation is moderate
(ROC-AUC about 0.7–0.8). The top models are within one standard deviation of each other in
cross-validation, and the test set is small, so the ranking between them is not reliable. The
most informative features are bilirubin and the liver enzymes (ALP, ALT, AST).

## Important fixes compared with the first version of this project

1. **Wrong column names in the CSV.** The values follow the official UCI order
   (… Alkphos, Sgpt, Sgot, TP, ALB, A/G), but the header lists the last six in another order.
   For example, the column called `albumin` contains values up to 2000, which can only be the
   ALT enzyme. The code renames the columns and checks the physiological ranges
   ([data/README.md](data/README.md)).
2. **Inverted target.** In the data, `1` = liver patient and `2` = healthy. The old notebook
   mapped them to 0 / 1, so its "class 1" was actually the *healthy* group. Now
   `liver_disease = 1` means patient.
3. **Deep-learning model that could only predict one class.** It used a linear output with MSE
   and `argmax` over one column, so every prediction was 0. Now: sigmoid output,
   binary cross-entropy, class weights, a validation split taken from the training data,
   EarlyStopping, and checkpoints on validation AUC.
4. **Evaluation.** Accuracy alone was misleading (71 % of patients are positive). Now the
   comparison uses ROC-AUC, balanced accuracy, recall and specificity, with cross-validation.
   13 duplicate rows are removed before splitting, and imputation and scaling are fitted on
   the training data only.
5. **Outliers.** High enzyme values are real clinical signals, so they are log-transformed
   instead of being clipped.

## Project contents

```
notebooks/liver_disease_prediction.ipynb   full analysis (executed, with outputs)
src/liver_prediction/
  data.py       load the CSV with the corrected header, recode the target, range checks
  features.py   log1p of skewed labs, indirect bilirubin, AST/ALT ratio, is_male
  predict.py    predict for new patients with the saved best model
data/ilpd.csv   UCI ILPD dataset (CC BY 4.0, unchanged) + data/README.md
results/model_comparison.csv
docs/figures/   ROC curves, confusion matrix, feature importance, DL training curves
tests/          pytest checks for the data fix, features and prediction
```

### Notebook outline

Dataset guide → first look → header fix → data types → missing values → duplicates →
univariate (histograms, KDE, ECDF, count plots) → bivariate (box / violin plots, crosstab) →
multivariate (Spearman heatmap, pair plot) → outliers (IQR) → statistics (Mann-Whitney U,
Chi-square) → feature engineering → preparation → 12 ML models (Logistic Regression, KNN,
Gaussian NB, SVM, Decision Tree, Random Forest, Extra Trees, AdaBoost, Gradient Boosting,
XGBoost, LightGBM, CatBoost) → ROC curves, confusion matrix, permutation importance →
3 Keras MLPs (baseline / improved / regularized) → final comparison → saved model and inference.

## How to run

```bash
git clone https://github.com/AziziArya/liver-disease-prediction.git
cd liver-disease-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

jupyter notebook notebooks/liver_disease_prediction.ipynb   # Run All: about 5–6 minutes on CPU
```

Running the notebook creates `models/best_model.joblib` (Extra Trees) and the three Keras
models. Then, for new patients (CSV with the corrected column names):

```bash
python -m liver_prediction.predict --csv new_patients.csv
#  age gender  liver_disease_probability       prediction
#   62   Male                      0.892    liver patient
```

Tests: `pip install -r requirements-dev.txt` and then `pytest -q` (8 tests, about 2 seconds).

## Limitations

- **Small dataset:** 570 patients from one region of India; the test set has 114 people, so its
  scores vary noticeably with the split (see the CV standard deviations).
- **Moderate separation** (ROC-AUC about 0.73 in cross-validation): many patients and healthy
  people have similar lab values.
- At the default 0.5 threshold the selected model misses about 31 % of patients in the test
  set; a screening use would need a lower threshold and clinical validation.
- **Educational project, not a medical tool.** It must not be used for diagnosis.
- Run on Linux CPU (Python 3.13, scikit-learn 1.9, TensorFlow 2.22); not tested on Windows.

## Data and license

Dataset: Ramana, B. & Venkateswarlu, N. (2022). *ILPD (Indian Liver Patient Dataset)*.
UCI Machine Learning Repository. DOI [10.24432/C5D02C](https://doi.org/10.24432/C5D02C) —
CC BY 4.0. Code: see [LICENSE](LICENSE).

---

<a id="فارسی"></a>
## فارسی

**پیش‌بینی بیماری کبد با یادگیری ماشین و یادگیری عمیق.** این پروژه از روی آزمایش خون، سن و
جنسیت پیش‌بینی می‌کند که فرد بیماری کبد دارد یا نه. داده، دیتاست ILPD از مخزن UCI است.

- **نتیجه:** از ۱۲ مدل یادگیری ماشین و ۳ مدل یادگیری عمیق، **Extra Trees** با ROC-AUC برابر
  0.731 در اعتبارسنجی متقاطع (و 0.816 روی داده‌ی تست) انتخاب شد. همه‌ی مدل‌ها از حالت
  «همه بیمارند» بهترند، ولی جداسازی متوسط است.
- **اصلاح‌های مهم:**
  - نام شش ستون آخر در فایل CSV جابه‌جا بود و درست شد.
  - جهت برچسب در نسخه‌ی قبلی برعکس بود و «کلاس ۱» در واقع افراد سالم بودند.
  - مدل یادگیری عمیق قبلی همیشه ۰ پیش‌بینی می‌کرد.
  - ارزیابی حالا با ROC-AUC، Recall و Specificity و اعتبارسنجی متقاطع انجام می‌شود.
- **اجرا:** نوت‌بوک `notebooks/liver_disease_prediction.ipynb` را از اول تا آخر اجرا کنید
  (حدود ۵ دقیقه).
- **محدودیت:** داده کوچک است (۵۷۰ بیمار). این پروژه آموزشی است و ابزار تشخیص پزشکی نیست.
