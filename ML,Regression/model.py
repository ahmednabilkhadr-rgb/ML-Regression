import pandas as pd
import joblib

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


MODEL_PATH = "heart_logistic_model.pkl"

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]

NUMERICAL_FEATURES = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]

CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal"
]


def load_dataset():

    print("Loading UCI Heart Disease Dataset...")

    heart_disease = fetch_ucirepo(id=45)

    X = heart_disease.data.features.copy()
    y = heart_disease.data.targets.copy()

    X = X[FEATURES]

    # Convert features to numeric values
    for column in FEATURES:
        X[column] = pd.to_numeric(
            X[column], errors="coerce"
        )

    # Convert target to binary classification
    y = pd.to_numeric(y.iloc[:, 0], errors="coerce")

    valid_rows = y.notna()

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)

    y = (y > 0).astype(int)

    return X, y


def build_model():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            NUMERICAL_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    return model


def train_model():

    X, y = load_dataset()

    print("\nDataset Information")
    print("-------------------")
    print("Number of records:", len(X))
    print("Number of features:", len(FEATURES))
    print("No Heart Disease:", (y == 0).sum())
    print("Heart Disease:", (y == 1).sum())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = build_model()

    print("\nTraining Logistic Regression...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

    print("\nModel Evaluation")
    print("----------------")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    # Retrain on the complete dataset
    model.fit(X, y)

    joblib.dump({
        "model": model,
        "features": FEATURES,
        "metrics": metrics
    }, MODEL_PATH)

    print("\nModel saved successfully!")
    print("File:", MODEL_PATH)

    return metrics


def load_model():

    saved_data = joblib.load(MODEL_PATH)

    return saved_data


def predict_patient(patient_data):

    saved_data = load_model()

    model = saved_data["model"]

    patient_df = pd.DataFrame(
        [patient_data],
        columns=FEATURES
    )

    prediction = model.predict(patient_df)[0]

    probability = model.predict_proba(patient_df)[0][1]

    return {
        "prediction": int(prediction),
        "probability": float(probability)
    }


if __name__ == "__main__":

    train_model()