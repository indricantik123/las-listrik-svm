"""Analisis pengaruh variabel (XAI): Permutation Importance + arah efek & beeswarm plot (SHAP bila tersedia)."""
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from backend.config import FEATURE_META
from backend.services.ml_service import load_active_artifact

# Cache in-memory sederhana berdasarkan model_id agar halaman analisis cepat dibuka
_IMPORTANCE_CACHE: Dict[int, Dict[str, Any]] = {}


def _target_strength_scores(classes: List[str], proba_matrix: np.ndarray) -> np.ndarray:
    """Mengubah distribusi probabilitas kelas menjadi skor kekuatan kontinu 0..1 untuk analisis arah."""
    preferred = ["Rendah", "Sedang", "Tinggi", "Tidak Layak", "Perlu Perbaikan", "Layak"]
    if len(classes) == 1:
        return proba_matrix[:, 0]
    ordered = sorted(classes, key=lambda c: (preferred.index(c) if c in preferred else 99, c))
    weights = np.array([ordered.index(c) / (len(ordered) - 1) for c in classes], dtype=float)
    return proba_matrix @ weights


def _compute_marginal_beeswarm(
    pipeline: Any,
    X_bg: pd.DataFrame,
    X_eval: pd.DataFrame,
    feature_cols: List[str],
    numeric_cols: List[str],
) -> List[Dict[str, Any]]:
    """Menghitung kontribusi marginal per titik data (mirip beeswarm plot) terhadap skor kelas tertinggi."""
    classes = [str(c) for c in pipeline.classes_]
    sample_df = X_eval.head(45).reset_index(drop=True).copy()
    base_proba = pipeline.predict_proba(sample_df)
    base_score = _target_strength_scores(classes, base_proba)

    # Buat nilai referensi (median untuk numerik, modus untuk kategorikal)
    ref_values: Dict[str, Any] = {}
    for col in feature_cols:
        if col in numeric_cols:
            ref_values[col] = float(X_bg[col].median())
        else:
            mode = X_bg[col].mode()
            ref_values[col] = str(mode.iloc[0]) if not mode.empty else ""

    points: List[Dict[str, Any]] = []
    for col in feature_cols:
        perturbed = sample_df.copy()
        perturbed[col] = ref_values[col]
        pert_proba = pipeline.predict_proba(perturbed)
        pert_score = _target_strength_scores(classes, pert_proba)
        deltas = base_score - pert_score

        if col in numeric_cols:
            raw_vals = pd.to_numeric(sample_df[col], errors="coerce").fillna(ref_values[col]).to_numpy(dtype=float)
            vmin, vmax = float(raw_vals.min()), float(raw_vals.max())
            norm_vals = (raw_vals - vmin) / (vmax - vmin) if vmax > vmin else np.full_like(raw_vals, 0.5)
            for i in range(len(sample_df)):
                points.append(
                    {
                        "feature": col,
                        "impact": round(float(deltas[i]), 4),
                        "feature_value_norm": round(float(norm_vals[i]), 3),
                        "feature_value_raw": round(float(raw_vals[i]), 3),
                    }
                )
        else:
            cats = sorted(sample_df[col].fillna("").astype(str).unique().tolist())
            cat_map = {c: (i / max(len(cats) - 1, 1)) for i, c in enumerate(cats)}
            for i in range(len(sample_df)):
                val_str = str(sample_df.loc[i, col]) if pd.notna(sample_df.loc[i, col]) else ""
                points.append(
                    {
                        "feature": col,
                        "impact": round(float(deltas[i]), 4),
                        "feature_value_norm": round(float(cat_map.get(val_str, 0.5)), 3),
                        "feature_value_raw": val_str,
                    }
                )
    return points


def _try_shap_summary(
    pipeline: Any,
    X_bg: pd.DataFrame,
    X_eval: pd.DataFrame,
    feature_cols: List[str],
    numeric_cols: List[str],
) -> Any:
    """Opsional: gunakan SHAP KernelExplainer apabila pustaka shap terpasang."""
    try:
        import shap  # type: ignore
    except Exception:
        return None

    try:
        classes = [str(c) for c in pipeline.classes_]
        bg_sample = X_bg.head(20).copy()
        eval_sample = X_eval.head(20).copy()

        def predict_score(data_arr: Any) -> np.ndarray:
            df_in = pd.DataFrame(data_arr, columns=feature_cols)
            for c in numeric_cols:
                df_in[c] = pd.to_numeric(df_in[c], errors="coerce")
            return _target_strength_scores(classes, pipeline.predict_proba(df_in))

        explainer = shap.KernelExplainer(predict_score, bg_sample)
        shap_vals = explainer.shap_values(eval_sample, silent=True)
        arr = np.asarray(shap_vals, dtype=float)
        return arr, eval_sample
    except Exception:
        return None


def compute_feature_importance(force_refresh: bool = False) -> Dict[str, Any]:
    meta, artifact = load_active_artifact()
    model_id = meta["id"]
    if not force_refresh and model_id in _IMPORTANCE_CACHE:
        return _IMPORTANCE_CACHE[model_id]

    pipeline = artifact["pipeline"]
    feature_cols: List[str] = artifact["feature_cols"]
    numeric_cols: List[str] = artifact["numeric_cols"]
    X_bg: pd.DataFrame = artifact["X_train_sample"]
    X_test: pd.DataFrame = artifact["X_test"]
    y_test: pd.Series = artifact["y_test"]

    # 1. Permutation Importance pada data uji (akurat, cepat & model-agnostic)
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=15,
        random_state=42,
        scoring="f1_weighted",
        n_jobs=1,
    )
    raw_means = np.maximum(perm.importances_mean, 0.0)
    total_perm = float(raw_means.sum())

    # 2. Coba SHAP jika terpasang; jika tidak, pakai aproksimasi kontribusi marginal per titik
    shap_result = _try_shap_summary(pipeline, X_bg, X_test, feature_cols, numeric_cols)
    if shap_result is not None:
        shap_arr, eval_sample = shap_result
        method_used = "SHAP (KernelExplainer) + Permutation Importance"
        beeswarm_points: List[Dict[str, Any]] = []
        for idx, col in enumerate(feature_cols):
            vals = shap_arr[:, idx]
            if col in numeric_cols:
                raw_col = pd.to_numeric(eval_sample[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                vmin, vmax = float(raw_col.min()), float(raw_col.max())
                norm_col = (raw_col - vmin) / (vmax - vmin) if vmax > vmin else np.full_like(raw_col, 0.5)
                for i in range(len(eval_sample)):
                    beeswarm_points.append(
                        {
                            "feature": col,
                            "impact": round(float(vals[i]), 4),
                            "feature_value_norm": round(float(norm_col[i]), 3),
                            "feature_value_raw": round(float(raw_col[i]), 3),
                        }
                    )
            else:
                cats = sorted(eval_sample[col].fillna("").astype(str).unique().tolist())
                cat_map = {c: (i / max(len(cats) - 1, 1)) for i, c in enumerate(cats)}
                for i in range(len(eval_sample)):
                    s_val = str(eval_sample.iloc[i][col])
                    beeswarm_points.append(
                        {
                            "feature": col,
                            "impact": round(float(vals[i]), 4),
                            "feature_value_norm": round(float(cat_map.get(s_val, 0.5)), 3),
                            "feature_value_raw": s_val,
                        }
                    )
        shap_available = True
    else:
        method_used = "Permutation Importance + Kontribusi Marginal (Baseline-Delta)"
        beeswarm_points = _compute_marginal_beeswarm(pipeline, X_bg, X_test, feature_cols, numeric_cols)
        shap_available = False

    # Hitung rata-rata dampak absolut & korelasi arah untuk tiap fitur
    by_feat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in feature_cols}
    for pt in beeswarm_points:
        by_feat[pt["feature"]].append(pt)

    features_out: List[Dict[str, Any]] = []
    for idx, col in enumerate(feature_cols):
        pts = by_feat[col]
        impacts = np.array([p["impact"] for p in pts], dtype=float) if pts else np.array([0.0])
        norms = np.array([p["feature_value_norm"] for p in pts], dtype=float) if pts else np.array([0.5])
        mean_abs_impact = float(np.mean(np.abs(impacts)))
        direction_corr = 0.0
        if len(impacts) > 2 and np.std(impacts) > 1e-9 and np.std(norms) > 1e-9:
            direction_corr = float(np.corrcoef(norms, impacts)[0, 1])

        if direction_corr > 0.15:
            direction = "Positif"
            direction_note = "Nilai lebih tinggi cenderung menaikkan skor kekuatan."
        elif direction_corr < -0.15:
            direction = "Negatif"
            direction_note = "Nilai lebih tinggi cenderung menurunkan skor kekuatan."
        else:
            direction = "Non-Linear / Kompleks"
            direction_note = "Memiliki zona nilai optimal (tidak searah linear)."

        perm_mean = float(perm.importances_mean[idx])
        perm_std = float(perm.importances_std[idx])
        norm_pct = round((max(perm_mean, 0.0) / total_perm * 100.0), 2) if total_perm > 0 else 0.0

        features_out.append(
            {
                "feature": col,
                "label": FEATURE_META.get(col, {}).get("label", col.replace("_", " ").title()),
                "unit": FEATURE_META.get(col, {}).get("unit", ""),
                "importance_mean": round(perm_mean, 4),
                "importance_std": round(perm_std, 4),
                "importance_pct": norm_pct,
                "mean_abs_impact": round(mean_abs_impact, 4),
                "direction": direction,
                "direction_corr": round(direction_corr, 3),
                "direction_note": direction_note,
            }
        )

    features_out.sort(key=lambda x: (x["importance_mean"], x["mean_abs_impact"]), reverse=True)
    dominant = features_out[0] if features_out else None

    result = {
        "model_id": meta["id"],
        "model_type": meta["tipe_model"],
        "kernel": meta["kernel"],
        "method": method_used,
        "shap_available": shap_available,
        "features": features_out,
        "beeswarm": beeswarm_points,
        "insight_summary": (
            f"Variabel paling dominan memengaruhi prediksi kekuatan sambungan adalah "
            f"{dominant['label']} (kontribusi relatif {dominant['importance_pct']:.1f}%, "
            f"arah pengaruh: {dominant['direction']})."
            if dominant
            else "Belum cukup data untuk menyimpulkan variabel dominan."
        ),
    }
    _IMPORTANCE_CACHE[model_id] = result
    return result
