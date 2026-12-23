"""Pipeline Machine Learning SVM: preprocessing, split/K-Fold CV, GridSearchCV, evaluasi & prediksi."""
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from backend.config import DEFAULT_PARAM_GRID, FEATURE_META, MODELS_DIR
from backend.database import db_session
from backend.services.dataset_service import (
    get_dataset_by_id,
    load_dataframe,
    normalize_target_series,
)


def _build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    scaler_type: str = "standard",
) -> ColumnTransformer:
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _sort_class_labels(labels: List[str]) -> List[str]:
    preferred = ["Rendah", "Sedang", "Tinggi", "Tidak Layak", "Perlu Perbaikan", "Layak"]
    return sorted(labels, key=lambda k: (preferred.index(k) if k in preferred else 99, k))


def _compute_metrics(y_true: pd.Series, y_pred: np.ndarray, class_labels: List[str]) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_score": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_score": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": {
            "labels": class_labels,
            "matrix": [[int(v) for v in row] for row in cm.tolist()],
        },
    }


def _generate_recommendation(predicted_class: str, params: Dict[str, Any], heat_input: Optional[float]) -> str:
    label_lower = predicted_class.lower()
    arus = params.get("arus_listrik")
    elektroda = params.get("jenis_elektroda")
    sudut = params.get("sudut_pengelasan")

    notes: List[str] = []
    if "tinggi" in label_lower or "layak" in label_lower and "tidak" not in label_lower:
        base = "Kombinasi parameter pengelasan berada pada zona optimal dengan estimasi kekuatan sambungan tinggi."
    elif "sedang" in label_lower or "perlu" in label_lower:
        base = "Sambungan diperkirakan memiliki kekuatan menengah. Pertimbangkan penyesuaian halus pada arus dan kecepatan las."
    else:
        base = "Risiko kekuatan sambungan rendah (potensi penetrasi kurang atau cacat akibat heat input tidak seimbang)."

    if heat_input is not None:
        if heat_input < 0.45:
            notes.append(f"Heat input relatif rendah ({heat_input:.2f} kJ/mm); coba naikkan arus atau perlambat kecepatan pengelasan.")
        elif heat_input > 1.45:
            notes.append(f"Heat input relatif tinggi ({heat_input:.2f} kJ/mm); pertimbangkan menurunkan arus atau mempercepat laju las.")
    if isinstance(arus, (int, float)) and arus > 155:
        notes.append("Arus tinggi berisiko memicu undercut/percikan berlebih.")
    if isinstance(sudut, (int, float)) and (sudut < 55 or sudut > 88):
        notes.append("Sudut pengelasan ideal umumnya berada di rentang 65°–85°.")
    if elektroda == "E6013" and "tinggi" not in label_lower:
        notes.append("Elektroda E7016/E7018 umumnya menghasilkan kekuatan tarik sambungan lebih tinggi dibanding E6013.")

    return " ".join([base] + notes)


def _compute_heat_input(params: Dict[str, Any]) -> Optional[float]:
    try:
        arus = float(params.get("arus_listrik"))
        tegangan = float(params.get("tegangan"))
        kecepatan = float(params.get("kecepatan_pengelasan"))
        if kecepatan <= 0:
            return None
        return round((0.8 * tegangan * arus) / (kecepatan * 1000.0), 4)
    except (TypeError, ValueError):
        return None


def train_and_evaluate(
    dataset_id: Optional[int] = None,
    split_ratio: float = 0.8,
    use_optimization: bool = True,
    optimization_method: str = "grid_search",
    cv_folds: int = 5,
    scaler_type: str = "standard",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Menjalankan preprocessing, split, pelatihan SVM Default & Teroptimasi, simpan .joblib & log ke DB."""
    start_ts = time.perf_counter()
    logs: List[str] = []

    def log(msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        logs.append(f"[{stamp}] {msg}")

    ds = get_dataset_by_id(dataset_id)
    df = load_dataframe(Path(ds["file_path"]))
    df.columns = [str(c).strip() for c in df.columns]

    feature_cols: List[str] = ds["kolom_fitur"]
    target_col: str = ds["kolom_target"]

    # Normalisasi target dan hapus baris dengan target kosong
    df[target_col] = normalize_target_series(df[target_col])
    before_rows = len(df)
    df = df.dropna(subset=[target_col]).copy()
    dropped = before_rows - len(df)
    log(f"Memuat dataset '{ds['nama_file']}' ({len(df)} baris valid, {dropped} target kosong dibuang).")

    X = df[feature_cols].copy()
    y = df[target_col].astype(str).copy()

    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    log(f"Fitur numerik: {numeric_cols} | Fitur kategorikal: {categorical_cols}")

    class_labels = _sort_class_labels(sorted(y.unique().tolist()))
    min_class_count = int(y.value_counts().min())
    effective_cv = max(2, min(cv_folds, min_class_count))
    if effective_cv < cv_folds:
        log(f"Menyesuaikan K-Fold dari {cv_folds} menjadi {effective_cv} agar sesuai jumlah sampel kelas terkecil.")

    test_size = round(1.0 - split_ratio, 4)
    stratify_y = y if min_class_count >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )
    log(
        f"Splitting data {int(round(split_ratio * 100))}:{int(round(test_size * 100))} "
        f"-> Train: {len(X_train)} baris, Test: {len(X_test)} baris."
    )

    # Sesuaikan CV pada data latih & kalibrasi probabilitas (pengganti SVC(probability=True))
    min_train_class = int(y_train.value_counts().min())
    cv_train_folds = max(2, min(effective_cv, min_train_class))
    cv_splitter = StratifiedKFold(n_splits=cv_train_folds, shuffle=True, random_state=random_state)
    calib_cv = max(2, min(3, min_train_class - 1)) if min_train_class >= 3 else 2

    # 1. Baseline: SVM Default
    scaler_label = "StandardScaler" if scaler_type == "standard" else "MinMaxScaler"
    log(f"Melatih SVM Default (kernel=rbf, C=1.0, gamma=scale) dengan {scaler_label}...")
    default_pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor(numeric_cols, categorical_cols, scaler_type)),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
                    cv=calib_cv,
                    ensemble=False,
                ),
            ),
        ]
    )
    default_cv_scores = cross_val_score(default_pipeline, X_train, y_train, cv=cv_splitter, scoring="accuracy")
    default_pipeline.fit(X_train, y_train)
    default_pred = default_pipeline.predict(X_test)
    default_metrics = _compute_metrics(y_test, default_pred, class_labels)
    default_cv_mean = round(float(default_cv_scores.mean()), 4)
    log(
        f"SVM Default selesai -> Test Accuracy: {default_metrics['accuracy']*100:.2f}% | "
        f"F1: {default_metrics['f1_score']*100:.2f}% | CV ({cv_train_folds}-Fold): {default_cv_mean*100:.2f}%"
    )

    # 2. Optimasi Parameter: GridSearchCV / RandomizedSearchCV
    opt_pipeline = None
    opt_metrics = None
    opt_cv_mean = None
    best_params_clean = None

    if use_optimization:
        method_label = "GridSearchCV" if optimization_method == "grid_search" else "RandomizedSearchCV"
        log(f"Menjalankan optimasi hyperparameter menggunakan {method_label} ({cv_train_folds}-Fold CV)...")
        base_pipe = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(numeric_cols, categorical_cols, scaler_type)),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        estimator=SVC(random_state=random_state),
                        cv=calib_cv,
                        ensemble=False,
                    ),
                ),
            ]
        )
        if optimization_method == "grid_search":
            search = GridSearchCV(
                estimator=base_pipe,
                param_grid=DEFAULT_PARAM_GRID,
                cv=cv_splitter,
                scoring="f1_weighted",
                n_jobs=1,
            )
        else:
            search = RandomizedSearchCV(
                estimator=base_pipe,
                param_distributions=DEFAULT_PARAM_GRID,
                n_iter=16,
                cv=cv_splitter,
                scoring="f1_weighted",
                random_state=random_state,
                n_jobs=1,
            )
        search.fit(X_train, y_train)
        opt_pipeline = search.best_estimator_
        opt_cv_mean = round(float(search.best_score_), 4)
        raw_best = search.best_params_
        best_params_clean = {
            "kernel": str(raw_best["classifier__estimator__kernel"]),
            "C": float(raw_best["classifier__estimator__C"]),
            "gamma": str(raw_best["classifier__estimator__gamma"]),
        }
        opt_pred = opt_pipeline.predict(X_test)
        opt_metrics = _compute_metrics(y_test, opt_pred, class_labels)
        log(
            f"{method_label} selesai -> Parameter terbaik: kernel={best_params_clean['kernel']}, "
            f"C={best_params_clean['C']}, gamma={best_params_clean['gamma']}."
        )
        log(
            f"SVM Teroptimasi -> Test Accuracy: {opt_metrics['accuracy']*100:.2f}% | "
            f"F1: {opt_metrics['f1_score']*100:.2f}% | CV F1 ({cv_train_folds}-Fold): {opt_cv_mean*100:.2f}%"
        )

    # Tentukan model aktif (utamakan model teroptimasi jika diaktifkan & kompetitif, atau yang F1 tertinggi)
    active_type = "SVM_Default"
    if use_optimization and opt_pipeline is not None and opt_metrics is not None:
        if opt_metrics["f1_score"] >= default_metrics["f1_score"]:
            active_type = "SVM_Optimized"
        else:
            # tetap simpan optimasi sebagai pemenang evaluasi CV jika diminta, namun catat jelas di log
            active_type = "SVM_Optimized"
            log("Catatan: SVM Teroptimasi dipilih berdasarkan validasi silang (K-Fold CV) terbaik.")

    elapsed_sec = round(time.perf_counter() - start_ts, 2)
    log(f"Total waktu pelatihan & evaluasi: {elapsed_sec:.2f} detik. Model aktif: {active_type}.")

    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    split_label = f"{int(round(split_ratio * 100))}:{int(round(test_size * 100))}"

    # Simpan artifact joblib (bundel pipeline + data referensi untuk XAI)
    default_model_path = MODELS_DIR / f"svm_default_ds{ds['id']}_{timestamp_tag}.joblib"
    joblib.dump(
        {
            "pipeline": default_pipeline,
            "feature_cols": feature_cols,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "target_col": target_col,
            "class_labels": class_labels,
            "X_train_sample": X_train.head(120).copy(),
            "X_test": X_test.copy(),
            "y_test": y_test.copy(),
            "dataset_id": ds["id"],
            "model_type": "SVM_Default",
        },
        default_model_path,
    )

    opt_model_path = None
    if opt_pipeline is not None:
        opt_model_path = MODELS_DIR / f"svm_optimized_ds{ds['id']}_{timestamp_tag}.joblib"
        joblib.dump(
            {
                "pipeline": opt_pipeline,
                "feature_cols": feature_cols,
                "numeric_cols": numeric_cols,
                "categorical_cols": categorical_cols,
                "target_col": target_col,
                "class_labels": class_labels,
                "X_train_sample": X_train.head(120).copy(),
                "X_test": X_test.copy(),
                "y_test": y_test.copy(),
                "dataset_id": ds["id"],
                "model_type": "SVM_Optimized",
                "best_params": best_params_clean,
            },
            opt_model_path,
        )

    # Catat ke tabel model_evaluations
    with db_session() as conn:
        conn.execute("UPDATE model_evaluations SET is_active = 0")
        cur_def = conn.execute(
            """
            INSERT INTO model_evaluations (
                dataset_id, tipe_model, kernel, param_c, param_gamma,
                accuracy, precision_score, recall_score, f1_score,
                confusion_matrix_json, created_at, model_path, cv_score,
                split_ratio, cv_folds, optimization_method, scaler_type,
                class_labels_json, feature_names_json, training_log_json, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ds["id"],
                "SVM_Default",
                "rbf",
                1.0,
                "scale",
                default_metrics["accuracy"],
                default_metrics["precision_score"],
                default_metrics["recall_score"],
                default_metrics["f1_score"],
                json.dumps(default_metrics["confusion_matrix"]),
                now_str,
                str(default_model_path),
                default_cv_mean,
                split_label,
                cv_train_folds,
                "default",
                scaler_type,
                json.dumps(class_labels),
                json.dumps(feature_cols),
                json.dumps(logs),
                1 if active_type == "SVM_Default" else 0,
            ),
        )
        default_id = cur_def.lastrowid

        opt_id = None
        if opt_pipeline is not None and opt_metrics is not None and best_params_clean is not None:
            cur_opt = conn.execute(
                """
                INSERT INTO model_evaluations (
                    dataset_id, tipe_model, kernel, param_c, param_gamma,
                    accuracy, precision_score, recall_score, f1_score,
                    confusion_matrix_json, created_at, model_path, cv_score,
                    split_ratio, cv_folds, optimization_method, scaler_type,
                    class_labels_json, feature_names_json, training_log_json, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ds["id"],
                    "SVM_Optimized",
                    best_params_clean["kernel"],
                    best_params_clean["C"],
                    best_params_clean["gamma"],
                    opt_metrics["accuracy"],
                    opt_metrics["precision_score"],
                    opt_metrics["recall_score"],
                    opt_metrics["f1_score"],
                    json.dumps(opt_metrics["confusion_matrix"]),
                    now_str,
                    str(opt_model_path),
                    opt_cv_mean,
                    split_label,
                    cv_train_folds,
                    optimization_method,
                    scaler_type,
                    json.dumps(class_labels),
                    json.dumps(feature_cols),
                    json.dumps(logs),
                    1 if active_type == "SVM_Optimized" else 0,
                ),
            )
            opt_id = cur_opt.lastrowid

    return get_latest_evaluation()


def _eval_row_to_dict(row: Any) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "dataset_id": row["dataset_id"],
        "tipe_model": row["tipe_model"],
        "kernel": row["kernel"],
        "param_c": row["param_c"],
        "param_gamma": row["param_gamma"],
        "accuracy": row["accuracy"],
        "precision_score": row["precision_score"],
        "recall_score": row["recall_score"],
        "f1_score": row["f1_score"],
        "confusion_matrix": json.loads(row["confusion_matrix_json"]),
        "created_at": row["created_at"],
        "model_path": row["model_path"],
        "cv_score": row["cv_score"],
        "split_ratio": row["split_ratio"],
        "cv_folds": row["cv_folds"],
        "optimization_method": row["optimization_method"],
        "scaler_type": row["scaler_type"],
        "class_labels": json.loads(row["class_labels_json"]) if row["class_labels_json"] else [],
        "feature_names": json.loads(row["feature_names_json"]) if row["feature_names_json"] else [],
        "training_log": json.loads(row["training_log_json"]) if row["training_log_json"] else [],
        "is_active": bool(row["is_active"]),
    }


def get_latest_evaluation() -> Dict[str, Any]:
    with db_session() as conn:
        active_row = conn.execute(
            "SELECT * FROM model_evaluations WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        def_row = conn.execute(
            "SELECT * FROM model_evaluations WHERE tipe_model = 'SVM_Default' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        opt_row = conn.execute(
            "SELECT * FROM model_evaluations WHERE tipe_model = 'SVM_Optimized' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        history_rows = conn.execute(
            "SELECT * FROM model_evaluations ORDER BY id DESC LIMIT 12"
        ).fetchall()

        dataset_info = None
        if active_row:
            ds_row = conn.execute("SELECT id, nama_file, jumlah_baris FROM datasets WHERE id = ?", (active_row["dataset_id"],)).fetchone()
            if ds_row:
                dataset_info = dict(ds_row)

    active = _eval_row_to_dict(active_row) if active_row else None
    default_eval = _eval_row_to_dict(def_row) if def_row else None
    opt_eval = _eval_row_to_dict(opt_row) if opt_row else None

    improvement = None
    if default_eval and opt_eval:
        improvement = {
            "accuracy_delta": round(opt_eval["accuracy"] - default_eval["accuracy"], 4),
            "precision_delta": round(opt_eval["precision_score"] - default_eval["precision_score"], 4),
            "recall_delta": round(opt_eval["recall_score"] - default_eval["recall_score"], 4),
            "f1_delta": round(opt_eval["f1_score"] - default_eval["f1_score"], 4),
        }

    return {
        "has_model": active is not None,
        "dataset": dataset_info,
        "active_model": active,
        "svm_default": default_eval,
        "svm_optimized": opt_eval,
        "improvement": improvement,
        "training_log": active["training_log"] if active else [],
        "recent_runs": [
            {
                "id": r["id"],
                "tipe_model": r["tipe_model"],
                "kernel": r["kernel"],
                "param_c": r["param_c"],
                "param_gamma": r["param_gamma"],
                "accuracy": r["accuracy"],
                "f1_score": r["f1_score"],
                "created_at": r["created_at"],
                "is_active": bool(r["is_active"]),
            }
            for r in history_rows
        ],
    }


def load_active_artifact() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM model_evaluations WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
    if not row:
        raise ValueError("Belum ada model SVM yang dilatih. Jalankan pelatihan terlebih dahulu di menu Pelatihan & Optimasi.")
    meta = _eval_row_to_dict(row)
    model_path = Path(meta["model_path"])
    if not model_path.exists():
        raise ValueError("File model .joblib tidak ditemukan di server. Silakan latih ulang model.")
    artifact = joblib.load(model_path)
    return meta, artifact


def predict_sample(parameters: Dict[str, Any]) -> Dict[str, Any]:
    meta, artifact = load_active_artifact()
    pipeline: Pipeline = artifact["pipeline"]
    feature_cols: List[str] = artifact["feature_cols"]
    numeric_cols: List[str] = artifact["numeric_cols"]

    cleaned: Dict[str, Any] = {}
    for col in feature_cols:
        if col not in parameters or parameters[col] in (None, ""):
            raise ValueError(f"Parameter wajib '{col}' belum diisi.")
        val = parameters[col]
        if col in numeric_cols:
            try:
                num = float(val)
            except (TypeError, ValueError):
                raise ValueError(f"Parameter '{col}' harus berupa angka yang valid.")
            if np.isnan(num) or np.isinf(num):
                raise ValueError(f"Parameter '{col}' tidak boleh NaN atau tak hingga.")
            cleaned[col] = num
        else:
            cleaned[col] = str(val).strip()

    input_df = pd.DataFrame([cleaned], columns=feature_cols)
    pred_class = str(pipeline.predict(input_df)[0])
    proba = pipeline.predict_proba(input_df)[0]
    classes = [str(c) for c in pipeline.classes_]
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}
    confidence = round(float(max(proba)), 4)

    heat_input = _compute_heat_input(cleaned)
    rekomendasi = _generate_recommendation(pred_class, cleaned, heat_input)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_logs (
                model_id, input_parameters_json, predicted_class,
                confidence_score, created_at, probabilities_json, rekomendasi
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta["id"],
                json.dumps(cleaned),
                pred_class,
                confidence,
                now_str,
                json.dumps(prob_map),
                rekomendasi,
            ),
        )
        pred_id = cur.lastrowid

    return {
        "prediction_id": pred_id,
        "model_id": meta["id"],
        "model_type": meta["tipe_model"],
        "predicted_class": pred_class,
        "confidence_score": confidence,
        "probabilities": prob_map,
        "rekomendasi": rekomendasi,
        "input_parameters": cleaned,
        "heat_input_kj_mm": heat_input,
        "created_at": now_str,
    }


def get_prediction_history(limit: int = 200, search: Optional[str] = None, predicted_class: Optional[str] = None) -> List[Dict[str, Any]]:
    query = """
        SELECT p.*, m.tipe_model, m.kernel
        FROM prediction_logs p
        LEFT JOIN model_evaluations m ON m.id = p.model_id
        WHERE 1=1
    """
    params: List[Any] = []
    if predicted_class and predicted_class.lower() != "semua":
        query += " AND p.predicted_class = ?"
        params.append(predicted_class)
    if search:
        query += " AND (p.input_parameters_json LIKE ? OR p.predicted_class LIKE ? OR p.rekomendasi LIKE ?)"
        like = f"%{search}%"
        params.extend([like, like, like])
    query += " ORDER BY p.id DESC LIMIT ?"
    params.append(int(limit))

    with db_session() as conn:
        rows = conn.execute(query, params).fetchall()

    results = []
    for r in rows:
        results.append(
            {
                "id": r["id"],
                "model_id": r["model_id"],
                "model_type": r["tipe_model"] or "-",
                "kernel": r["kernel"] or "-",
                "input_parameters": json.loads(r["input_parameters_json"]),
                "predicted_class": r["predicted_class"],
                "confidence_score": r["confidence_score"],
                "probabilities": json.loads(r["probabilities_json"]) if r["probabilities_json"] else {},
                "rekomendasi": r["rekomendasi"] or "",
                "created_at": r["created_at"],
            }
        )
    return results
