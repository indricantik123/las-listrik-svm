"""Skrip eksperimen standalone SVM untuk dokumentasi laporan Tugas Akhir.

Menjalankan seluruh tahapan pipeline ML tanpa server web:
1. Memuat dataset SMAW (data/sample_las_smaw.csv atau path kustom).
2. Preprocessing bebas data leakage (SimpleImputer + OneHotEncoder + StandardScaler).
3. Split data 80:20 (stratified) + Stratified K-Fold CV (k=5).
4. Membandingkan SVM Default vs SVM Teroptimasi (GridSearchCV).
5. Menampilkan Classification Report, Confusion Matrix, dan Permutation Importance.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report

from backend.config import SAMPLE_DATASET_PATH
from backend.services.dataset_service import generate_sample_dataset, load_dataframe, normalize_target_series
from backend.services.ml_service import _build_preprocessor, _sort_class_labels
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
import pandas as pd


def main() -> None:
    if not SAMPLE_DATASET_PATH.exists():
        generate_sample_dataset(SAMPLE_DATASET_PATH)

    df = load_dataframe(SAMPLE_DATASET_PATH)
    target_col = "tingkat_kekuatan"
    feature_cols = [c for c in df.columns if c != target_col]

    df[target_col] = normalize_target_series(df[target_col])
    df = df.dropna(subset=[target_col])

    X = df[feature_cols]
    y = df[target_col].astype(str)

    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    labels = _sort_class_labels(sorted(y.unique().tolist()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=== 1. SVM DEFAULT ===")
    pipe_default = Pipeline([
        ("preprocessor", _build_preprocessor(numeric_cols, categorical_cols, "standard")),
        (
            "classifier",
            CalibratedClassifierCV(
                estimator=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
                cv=3,
                ensemble=False,
            ),
        ),
    ])
    pipe_default.fit(X_train, y_train)
    pred_def = pipe_default.predict(X_test)
    print(classification_report(y_test, pred_def, labels=labels, digits=4))

    print("=== 2. SVM TEROPTIMASI (GridSearchCV) ===")
    param_grid = {
        "classifier__estimator__kernel": ["linear", "rbf", "poly"],
        "classifier__estimator__C": [0.1, 1.0, 10.0, 100.0],
        "classifier__estimator__gamma": ["scale", "auto", 0.01, 0.1],
    }
    pipe_base = Pipeline([
        ("preprocessor", _build_preprocessor(numeric_cols, categorical_cols, "standard")),
        (
            "classifier",
            CalibratedClassifierCV(
                estimator=SVC(random_state=42),
                cv=3,
                ensemble=False,
            ),
        ),
    ])
    grid = GridSearchCV(pipe_base, param_grid=param_grid, cv=cv, scoring="f1_weighted", n_jobs=1)
    grid.fit(X_train, y_train)
    print(f"Parameter terbaik: {grid.best_params_}")
    print(f"Skor CV terbaik (F1-weighted): {grid.best_score_:.4f}")
    pred_opt = grid.best_estimator_.predict(X_test)
    print(classification_report(y_test, pred_opt, labels=labels, digits=4))

    print("=== 3. ANALISIS PENGARUH VARIABEL (Permutation Importance) ===")
    perm = permutation_importance(
        grid.best_estimator_, X_test, y_test, n_repeats=15, random_state=42, scoring="f1_weighted"
    )
    ranking = sorted(
        zip(feature_cols, perm.importances_mean, perm.importances_std),
        key=lambda item: item[1],
        reverse=True,
    )
    for col, mean_imp, std_imp in ranking:
        print(f"  - {col:<24}: {mean_imp:.4f} (+/- {std_imp:.4f})")


if __name__ == "__main__":
    main()
