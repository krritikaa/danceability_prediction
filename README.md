# Spotify Danceability Predictor

A machine learning web app that predicts whether a Spotify track is danceable or not, built with Python, scikit-learn, and Streamlit.

## Overview

This project uses Spotify [track.csv](https://www.kaggle.com/datasets/nimishasen27/spotify-dataset?select=tracks.csv) data to build a binary classification model that predicts whether a song is danceable based on its audio characteristics.

The dataset contains approximately 586,672 tracks.

**Approach**

- **Exploratory Data Analysis:** Analyzed feature distributions, missing values, class distribution, and correlations between audio features.
- **Feature Engineering:** Created a binary target variable, `danceable`, using Spotify's danceability score.
- **Target Definition:** Tracks with a danceability score >= 0.50 are classified as Danceable (1), while tracks below 0.50 are classified as Not Danceable (0).
- **Preprocessing:** Used `StandardScaler` for numerical features, `OneHotEncoder` for categorical features, and `ColumnTransformer` to combine preprocessing steps.
- **Models:** Trained and compared Logistic Regression, Decision Tree, and Random Forest classifiers.
- **Model Selection:** Selected Random Forest based on its overall classification performance.
- **Deployment:** Saved the trained model and preprocessing pipeline using `joblib` and deployed them through a Streamlit application.

*Note: The 0.50 threshold is a project-defined classification threshold, not an official Spotify classification.*

## Results

The models were evaluated using a stratified 80/20 train-test split.

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.78 | 0.8363 |
| Decision Tree | 0.80 | 0.8589 |
| Random Forest | 0.8226 | 0.8915 |

**Random Forest was selected as the final model.**

### Random Forest Validation

- **Training Accuracy:** 85.81%
- **Testing Accuracy:** 82.26%
- **Cross-Validation Accuracy:** 82.28% (+/- 0.09%)
- **Cross-Validation Macro F1:** 78.83% (+/- 0.11%)
- **Cross-Validation ROC-AUC:** 0.8907 (+/- 0.0008)

Cross-validation was performed using 3-fold Stratified Cross-Validation on a 20% sample of the training data.

### Feature Importance

The most influential features identified by the Random Forest model were:

| Feature | Importance |
|---|---:|
| Valence | 30.10% |
| Tempo | 12.68% |
| Speechiness | 9.41% |
| Acousticness | 8.99% |
| Release Year | 7.62% |
| Energy | 7.01% |

Valence was the most important feature, contributing approximately 30.10% of the model's total feature importance.

## Project Structure

```text
Spotify-Danceability-Prediction/
├── app.py                          # Streamlit application
├── eda.ipynb                       # EDA, preprocessing, model training and evaluation
├── preprocessor.pkl                # Saved preprocessing pipeline
├── random_forest_model.pkl         # Trained Random Forest model
├── requirements.txt                # Project dependencies
├── README.md
├── feature_engineering.ipynb       # Feature engineering
└── tracks.csv                      # Spotify dataset
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/krritikaa/danceability_prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

The application opens at `http://localhost:8501`.

Enter the song's audio characteristics, select its musical properties, and click **Predict Danceability** to get the prediction.

## Retraining the Model

The trained model and preprocessing pipeline are included in the repository.

To retrain the model:

1. Download the Spotify tracks dataset from kaggle and save it as `tracks.csv` in the project folder.
2. Open `eda.ipynb` and `feature_engineering.ipynb`.
3. Run the notebook cells to perform EDA, preprocessing, model training, and evaluation.
4. Save the trained preprocessing pipeline and Random Forest model using `joblib`.

The notebook generates the following files:

- `preprocessor.pkl`
- `random_forest_model.pkl`

## Notes

- The target variable is derived from Spotify's danceability score using a threshold of 0.50. Therefore, the model learns to approximate this threshold-based classification rather than independently judging whether a song is danceable.
- The original `danceability` feature is excluded from model inputs to prevent target leakage.
- Feature importance indicates predictive usefulness, not causation.
- Model predictions depend on the accuracy of the input audio features.
- Popularity and release year may influence predictions and may not always be available for new or unreleased tracks.
- The model's performance on other datasets may differ from the reported results.

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Streamlit, Jupyter Notebook
