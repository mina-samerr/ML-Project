# 🤖 ML Intelligence Hub

One Streamlit app, three machine learning projects:

| # | Project | Task | Data | Models |
|---|---------|------|------|--------|
| 01 | 🚗 Used Car Price Prediction | Regression | Tabular | KNN Regressor (final), Linear Regression from scratch (NumPy) |
| 02 | 🍎 Fruit Image Classification | 5-class classification | Images (64×64 RGB) | Logistic Regression + PCA (final), KNN, Decision Tree, Random Forest, Voting, Stacking, K-Means |
| 03 | 💬 SMS Spam Detection | Binary classification | Text | Logistic Regression, Linear SVM (TF-IDF) |

---

## ✨ Features

- **Car Price Prediction:** enter brand, model, year, mileage, horsepower, engine size, cylinders, fuel, transmission, colors, accident history and clean title, and get an estimated price in dollars.
- **Fruit Classification:** upload a `jpg` / `png` image and get the predicted fruit, the confidence, and a bar chart of the class probabilities.
- **Spam Detection:** type an SMS, choose **SVM** or **Logistic Regression**, and get a Spam / Ham verdict (with confidence for Logistic Regression).

---

## 📁 Project Structure

```
.
├── app.py                          # Streamlit application
├── car_price_model.joblib          # KNN model + preprocessor + dropdown options
├── fruits_360_best_pipeline.pkl    # Logistic Regression + PCA + class names (+ K-Means)
├── spam_lr_model.pkl               # Logistic Regression spam model
├── spam_svm_model.pkl              # Linear SVM spam model
├── tfidf_vectorizer.pkl            # Fitted TF-IDF vectorizer
├── car_price.ipynb                 # Part A notebook (regression)
├── image.ipynb                     # Part B notebook (fruit images)
├── project.ipynb                   # Part C notebook (spam detection)
├── requirements.txt
└── README.md
```

> All model files must be in the **same folder as `app.py`** (the app loads them relative to its own location).

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
streamlit
pandas
numpy
scikit-learn
joblib
nltk
pillow
```

> ⚠️ The `.pkl` / `.joblib` files were saved with a specific scikit-learn version. If you see a version warning or a loading error, install the same scikit-learn version that was used to train the models (check it with `pip show scikit-learn` in the environment where you ran the notebooks).

### 4. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. The NLTK stop-words list is downloaded automatically the first time you open the Spam Detection page.

---

## 📊 Projects in Detail

### 🚗 Part A – Used Car Price Prediction

- **Dataset:** [Used Car Price Prediction (Kaggle)](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) – 4,009 cars, 12 columns.
- **Preprocessing:** price and mileage converted to numbers; HP, engine size and cylinders extracted from the engine text; transmission grouped into 4 categories; `age = 2026 − model_year`; median / most-frequent imputation, scaling, and one-hot encoding (**104 features** after the pipeline).
- **Split:** 60% train / 20% validation / 20% test.
- **Models:** Linear Regression from scratch (gradient descent, NumPy) and KNN Regressor (best **K = 5**, chosen on validation RMSE).

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Linear Regression (scratch) | $25,293.82 | $137,760.13 | 0.0715 |
| **KNN (K = 5)** | **$19,865.03** | **$135,514.23** | **0.1015** |
| KNN, cars ≤ $300K only | $10,870.75 | $20,184.13 | 0.6800 |

The low R² on the full test set is caused by a few extremely expensive cars; for cars up to $300K, KNN reaches R² = 0.68.

### 🍎 Part B – Fruit Image Classification

- **Dataset:** [Fruits-360](https://www.kaggle.com/datasets/moltean/fruits) – 5 classes: Apple Red 1, Avocado 1, Orange 1, Strawberry 1, Watermelon 1 (2,365 training and 788 test images).
- **Preprocessing:** RGB → resize to 64×64 → divide by 255 → flatten (12,288 features) → **PCA to 100 components** (≈ 95.9% variance).
- **Split:** 1,892 train / 473 validation / 788 test.

| Model | Test accuracy |
|-------|---------------|
| **Logistic Regression (C = 0.01)** | **1.0000** |
| Random Forest (50 trees, depth 6) | 1.0000 |
| Voting Ensemble | 1.0000 |
| Stacking Ensemble | 0.9987 |
| KNN (k = 1) | 0.9949 |
| Decision Tree (depth 6) | 0.9251 |
| K-Means (mapped to labels) | 0.5647 (silhouette 0.339) |

### 💬 Part C – SMS Spam Detection

- **Dataset:** [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) – 5,572 messages, 5,169 after removing duplicates.
- **Preprocessing:** lowercase, remove HTML tags and non-letters, remove stop words → **TF-IDF (6,758 features)**.
- **Split:** 70% train / 15% validation / 15% test (stratified).

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|-------|----------|------------------|---------------|-----------|
| **Logistic Regression (C = 100)** | **0.9820** | 0.9667 | 0.8878 | 0.9255 |
| Linear SVM (C = 1) | 0.9807 | 0.9663 | 0.8776 | 0.9198 |

---

## 🛠️ Tech Stack

Python · Streamlit · scikit-learn · pandas · NumPy · NLTK · Pillow · joblib

---

## 🔁 Retraining the Models

Open the notebooks, run all cells, and replace the saved model files next to `app.py`:

- `car_price.ipynb` → `car_price_model.joblib`
- `image.ipynb` → `fruits_360_best_pipeline.pkl`
- `project.ipynb` → `spam_lr_model.pkl`, `spam_svm_model.pkl`, `tfidf_vectorizer.pkl`

The datasets are not included in the repository; download them from the Kaggle links above.

---
