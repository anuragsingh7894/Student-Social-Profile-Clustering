"""Train and export the student-interest clustering pipeline."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "03_Clustering_Marketing.csv"
MODEL_PATH = ROOT / "student_clustering.joblib"
DEMOGRAPHIC_COLUMNS = {"gradyear", "age"}


class StudentFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Impute, transform, and cap count features using training-set statistics."""

    def fit(self, X: pd.DataFrame, y=None):
        X = X.copy()
        self.feature_columns_ = [
            column
            for column in X.select_dtypes(include=np.number).columns
            if column not in DEMOGRAPHIC_COLUMNS
        ]
        if not self.feature_columns_:
            raise ValueError("No numeric interest/network features were found.")

        numeric = X.reindex(columns=self.feature_columns_).apply(pd.to_numeric, errors="coerce")
        self.medians_ = numeric.median().fillna(0)
        numeric = numeric.fillna(self.medians_).clip(lower=0).astype(float)

        binary = [column for column in self.feature_columns_ if numeric[column].nunique() <= 2]
        self.skew_columns_ = [
            column for column in self.feature_columns_
            if column not in binary and numeric[column].skew() > 1
        ]
        numeric.loc[:, self.skew_columns_] = np.log1p(numeric[self.skew_columns_])

        self.lower_bounds_ = {}
        self.upper_bounds_ = {}
        for column in self.feature_columns_:
            q1, q3 = numeric[column].quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            else:
                low, high = numeric[column].min(), numeric[column].quantile(0.99)
            self.lower_bounds_[column] = max(0.0, float(low))
            self.upper_bounds_[column] = max(float(high), self.lower_bounds_[column])
        return self

    def transform(self, X: pd.DataFrame):
        numeric = X.reindex(columns=self.feature_columns_).apply(pd.to_numeric, errors="coerce")
        numeric = numeric.fillna(self.medians_).clip(lower=0).astype(float)
        numeric.loc[:, self.skew_columns_] = np.log1p(numeric[self.skew_columns_])
        for column in self.feature_columns_:
            numeric[column] = numeric[column].clip(
                self.lower_bounds_[column], self.upper_bounds_[column]
            )
        # Match the notebook's final log1p + StandardScaler feature preparation.
        return np.log1p(numeric).to_numpy(dtype=float)


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    if "age" in data:
        data["age"] = pd.to_numeric(data["age"], errors="coerce")
    for column in data.select_dtypes(include=np.number):
        data[column] = data[column].fillna(data[column].median())
    if "gender" in data:
        data["gender"] = data["gender"].fillna("Unknown")
    if data.isna().any().any():
        raise ValueError("Missing values remain after training-data imputation.")
    return data


def train_and_export() -> dict:
    data = load_data()
    pipeline = Pipeline([
        ("features", StudentFeaturePreprocessor()),
        ("scaler", StandardScaler()),
        ("cluster", KMeans(n_clusters=4, random_state=42, n_init=10)),
    ])
    labels = pipeline.fit_predict(data)
    data["cluster"] = labels
    feature_columns = pipeline.named_steps["features"].feature_columns_
    interest_columns = [column for column in feature_columns if column != "NumberOffriends"]

    profile = data.groupby("cluster").agg(
        students=("cluster", "size"),
        mean_age=("age", "mean"),
        female_pct=("gender", lambda s: 100 * (s == "F").sum() / max(s.isin(["F", "M"]).sum(), 1)),
    )
    profile["share_pct"] = 100 * profile["students"] / len(data)
    interest_means = data.groupby("cluster")[interest_columns].mean()
    top_interests = {
        int(cluster): list(row.nlargest(5).index)
        for cluster, row in interest_means.iterrows()
    }
    trend = (
        pd.crosstab(data["gradyear"], data["cluster"], normalize="index")
        .rename_axis("gradyear")
        .reset_index()
        .melt(id_vars="gradyear", var_name="cluster", value_name="share")
    )

    bundle = {
        "pipeline": pipeline,
        "feature_columns": feature_columns,
        "interest_columns": interest_columns,
        "profile": profile.round(2),
        "interest_means": interest_means,
        "top_interests": top_interests,
        "trend": trend,
        "dataset_rows": len(data),
        "dataset_columns": len(data.columns) - 1,
        "missing_treated": True,
    }
    joblib.dump(bundle, MODEL_PATH)
    return bundle


if __name__ == "__main__":
    artifact = train_and_export()
    print(f"Saved model bundle to {MODEL_PATH}")
    print(f"Trained on {artifact['dataset_rows']:,} records across {len(artifact['feature_columns'])} features.")
    print(artifact["profile"].round(1).to_string())
