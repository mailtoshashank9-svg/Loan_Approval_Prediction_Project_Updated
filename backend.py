from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "loan_approval_dataset.csv"

EXPECTED_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
]


def load_dataset():
    """Load and validate the local loan-approval CSV."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run download_dataset.bat or place the CSV in the data folder."
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    required_columns = EXPECTED_FEATURES + ["Loan_Status"]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    return df


def build_model():
    """Build the same preprocessing and Logistic Regression pipeline
    used for the selected model in the project notebook.
    """
    numerical_features = [
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
    ]

    categorical_features = [
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self_Employed",
        "Property_Area",
    ]

    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    return Pipeline(steps=[
        ("preprocessing", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=1000, random_state=42),
        ),
    ])


def train_model():
    """Train the application model on every labelled dataset record.

    Note: the notebook's 86.2% accuracy is from its separate 80:20
    train/test experiment. This function fits a final app model on
    all available labelled rows for inference.
    """
    df = load_dataset()

    df["Loan_Status"] = df["Loan_Status"].astype(str).str.strip()
    df = df.dropna(subset=["Loan_Status"]).copy()

    X = df[EXPECTED_FEATURES].copy()
    y = df["Loan_Status"].map({"N": 0, "Y": 1})

    valid_rows = y.notna()
    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].astype(int)

    if y.nunique() != 2:
        raise ValueError(
            "Loan_Status must contain both Y and N target classes."
        )

    model = build_model()
    model.fit(X, y)

    return model, EXPECTED_FEATURES.copy(), len(X)


def predict_application(model, feature_columns, applicant_data):
    """Return class prediction and estimated approval probability."""
    input_df = pd.DataFrame([applicant_data])
    input_df = input_df.reindex(columns=feature_columns)

    prediction = int(model.predict(input_df)[0])

    classes = list(model.named_steps["classifier"].classes_)
    approved_class_index = classes.index(1)
    probabilities = model.predict_proba(input_df)[0]
    approval_probability = float(
        probabilities[approved_class_index]
    )

    return {
        "prediction": prediction,
        "approval_probability": approval_probability,
    }
