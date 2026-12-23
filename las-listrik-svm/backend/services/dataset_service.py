"""Manajemen dataset: pembuatan data contoh, upload CSV/XLSX, validasi, statistik & korelasi."""
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.config import (
    ALLOWED_UPLOAD_EXTENSIONS,
    CLASS_LABEL_MAP,
    DEFAULT_TARGET_COL,
    EXPECTED_FEATURES,
    FEATURE_META,
    SAMPLE_DATASET_PATH,
    UPLOADS_DIR,
)
from backend.database import db_session


def generate_sample_dataset(output_path: Path = SAMPLE_DATASET_PATH, n_samples: int = 240, seed: int = 42) -> Path:
    """Membuat dataset SIMULASI SMAW yang realistis untuk demo awal & pengujian pipeline."""
    rng = np.random.default_rng(seed)
    electrodes = np.array(["E6013", "E7016", "E7018"])
    electrode_bonus = {"E6013": 0.0, "E7016": 6.0, "E7018": 11.5}

    rows: List[Dict[str, Any]] = []
    for _ in range(n_samples):
        ketebalan = float(np.round(rng.uniform(3.0, 12.0), 1))
        elektroda = str(rng.choice(electrodes, p=[0.35, 0.30, 0.35]))
        # Arus bervariasi lebar sehingga mencakup under-penetration, optimal, dan overheating
        arus_base = 65.0 + 7.5 * ketebalan
        arus = float(np.round(np.clip(rng.normal(arus_base, 26.0), 65.0, 185.0), 1))
        tegangan = float(np.round(np.clip(rng.normal(20.0 + 0.055 * arus, 2.4), 17.5, 32.0), 1))
        kecepatan = float(np.round(np.clip(rng.uniform(1.6, 6.2), 1.6, 6.2), 2))
        sudut = float(np.round(np.clip(rng.normal(73.0, 11.5), 40.0, 90.0), 1))

        # Heat input (kJ/mm) untuk SMAW (efisiensi termal ~0.8)
        heat_input = (0.8 * tegangan * arus) / (kecepatan * 1000.0)
        optimal_heat = 0.25 + 0.095 * ketebalan
        heat_penalty = 36.0 * ((heat_input - optimal_heat) / max(optimal_heat, 0.35)) ** 2

        # Penalti arus non-linear (kurang penetrasi vs cacat berlebih)
        arus_opt = 70.0 + 8.0 * ketebalan
        arus_penalty = 0.011 * (arus - arus_opt) ** 2

        # Penalti sudut pengelasan (optimal di ~75°)
        sudut_penalty = 0.028 * (sudut - 75.0) ** 2

        # Skor kekuatan sintetis (analogi UTS relatif) + noise eksperimental kecil
        score = (
            82.0
            + electrode_bonus[elektroda]
            - heat_penalty
            - arus_penalty
            - sudut_penalty
            - 0.7 * max(0.0, ketebalan - 9.5)
            + rng.normal(0.0, 4.2)
        )

        rows.append(
            {
                "arus_listrik": arus,
                "tegangan": tegangan,
                "kecepatan_pengelasan": kecepatan,
                "jenis_elektroda": elektroda,
                "ketebalan_plat": ketebalan,
                "sudut_pengelasan": sudut,
                "_score": score,
            }
        )

    df = pd.DataFrame(rows)
    # Bagi kuantil agar ketiga kelas seimbang (~80 baris per kelas)
    q1, q2 = df["_score"].quantile([1 / 3, 2 / 3]).tolist()

    def map_class(val: float) -> str:
        if val < q1:
            return "Rendah"
        if val < q2:
            return "Sedang"
        return "Tinggi"

    df[DEFAULT_TARGET_COL] = df["_score"].apply(map_class)
    df = df.drop(columns=["_score"])

    # Sisipkan beberapa missing value kecil untuk mendemonstrasikan imputasi preprocessing
    missing_idx = rng.choice(len(df), size=4, replace=False)
    df.loc[missing_idx[0], "tegangan"] = np.nan
    df.loc[missing_idx[1], "kecepatan_pengelasan"] = np.nan
    df.loc[missing_idx[2], "sudut_pengelasan"] = np.nan
    df.loc[missing_idx[3], "jenis_elektroda"] = np.nan

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def _sanitize_filename(filename: str) -> str:
    stem = Path(filename).stem
    ext = Path(filename).suffix.lower()
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._") or "dataset"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_{safe_stem}{ext}"


def load_dataframe(file_path: Path) -> pd.DataFrame:
    ext = file_path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(file_path)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    raise ValueError(f"Format file tidak didukung: {ext}. Gunakan .csv atau .xlsx.")


def normalize_target_series(series: pd.Series) -> pd.Series:
    def _convert(val: Any) -> Any:
        if pd.isna(val):
            return val
        if isinstance(val, (int, np.integer)):
            return CLASS_LABEL_MAP.get(int(val), str(val))
        if isinstance(val, (float, np.floating)) and float(val).is_integer():
            return CLASS_LABEL_MAP.get(int(val), str(int(val)))
        text = str(val).strip()
        return CLASS_LABEL_MAP.get(text, text)

    return series.apply(_convert)


def validate_and_infer_columns(df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[List[str], str]:
    if df.empty:
        raise ValueError("File dataset kosong (0 baris).")
    if len(df) < 15:
        raise ValueError(f"Jumlah baris terlalu sedikit ({len(df)}). Minimal 15 baris untuk pelatihan & K-Fold CV.")

    df.columns = [str(c).strip() for c in df.columns]
    if target_col and target_col in df.columns:
        chosen_target = target_col
    elif DEFAULT_TARGET_COL in df.columns:
        chosen_target = DEFAULT_TARGET_COL
    else:
        # Coba deteksi nama kolom target yang umum
        candidates = [
            c for c in df.columns
            if c.lower() in {"target", "label", "kelas", "kualitas", "kelas_kekuatan", "strength_class", "tingkat_kekuatan"}
        ]
        if candidates:
            chosen_target = candidates[0]
        else:
            chosen_target = df.columns[-1]

    feature_cols = [c for c in df.columns if c != chosen_target]
    if not feature_cols:
        raise ValueError("Dataset harus memiliki minimal 1 kolom fitur selain kolom target.")

    clean_target = df[chosen_target].dropna()
    if clean_target.nunique() < 2:
        raise ValueError(f"Kolom target '{chosen_target}' harus memiliki minimal 2 kelas unik.")

    return feature_cols, chosen_target


def register_dataset_record(
    nama_file: str,
    file_path: Path,
    feature_cols: List[str],
    target_col: str,
    jumlah_baris: int,
    set_active: bool = True,
) -> Dict[str, Any]:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with db_session() as conn:
        if set_active:
            conn.execute("UPDATE datasets SET is_active = 0")
        cur = conn.execute(
            """
            INSERT INTO datasets (nama_file, jumlah_baris, tanggal_upload, file_path, kolom_fitur_json, kolom_target, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                nama_file,
                int(jumlah_baris),
                now,
                str(file_path),
                json.dumps(feature_cols),
                target_col,
                1 if set_active else 0,
            ),
        )
        dataset_id = cur.lastrowid
    return {
        "id": dataset_id,
        "nama_file": nama_file,
        "jumlah_baris": int(jumlah_baris),
        "tanggal_upload": now,
        "file_path": str(file_path),
        "kolom_fitur": feature_cols,
        "kolom_target": target_col,
        "is_active": set_active,
    }


def ensure_sample_dataset_seeded() -> Dict[str, Any]:
    """Memastikan minimal ada 1 dataset contoh saat aplikasi pertama kali dijalankan."""
    with db_session() as conn:
        row = conn.execute("SELECT * FROM datasets ORDER BY is_active DESC, id DESC LIMIT 1").fetchone()
        if row:
            return _row_to_dict(row)

    if not SAMPLE_DATASET_PATH.exists():
        generate_sample_dataset(SAMPLE_DATASET_PATH)

    df = load_dataframe(SAMPLE_DATASET_PATH)
    feature_cols, target_col = validate_and_infer_columns(df, DEFAULT_TARGET_COL)
    return register_dataset_record(
        nama_file="sample_las_smaw.csv (Data Simulasi Awal)",
        file_path=SAMPLE_DATASET_PATH,
        feature_cols=feature_cols,
        target_col=target_col,
        jumlah_baris=len(df),
        set_active=True,
    )


def _row_to_dict(row: Any) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "nama_file": row["nama_file"],
        "jumlah_baris": row["jumlah_baris"],
        "tanggal_upload": row["tanggal_upload"],
        "file_path": row["file_path"],
        "kolom_fitur": json.loads(row["kolom_fitur_json"]),
        "kolom_target": row["kolom_target"],
        "is_active": bool(row["is_active"]),
    }


def list_datasets() -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY is_active DESC, id DESC").fetchall()
    return [_row_to_dict(r) for r in rows]


def get_dataset_by_id(dataset_id: Optional[int] = None) -> Dict[str, Any]:
    with db_session() as conn:
        if dataset_id is not None:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if not row:
                raise ValueError(f"Dataset dengan id={dataset_id} tidak ditemukan.")
        else:
            row = conn.execute("SELECT * FROM datasets WHERE is_active = 1 ORDER BY id DESC LIMIT 1").fetchone()
            if not row:
                row = conn.execute("SELECT * FROM datasets ORDER BY id DESC LIMIT 1").fetchone()
            if not row:
                raise ValueError("Belum ada dataset yang tersedia. Silakan unggah dataset terlebih dahulu.")
    return _row_to_dict(row)


def activate_dataset(dataset_id: int) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if not row:
            raise ValueError(f"Dataset dengan id={dataset_id} tidak ditemukan.")
        conn.execute("UPDATE datasets SET is_active = 0")
        conn.execute("UPDATE datasets SET is_active = 1 WHERE id = ?", (dataset_id,))
    return get_dataset_by_id(dataset_id)


def save_uploaded_dataset(filename: str, content: bytes, target_col: Optional[str] = None) -> Dict[str, Any]:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(f"Format file '{ext}' tidak didukung. Unggah file .csv atau .xlsx.")
    if not content:
        raise ValueError("File yang diunggah kosong.")

    safe_name = _sanitize_filename(filename)
    saved_path = UPLOADS_DIR / safe_name
    saved_path.write_bytes(content)

    try:
        df = load_dataframe(saved_path)
        feature_cols, chosen_target = validate_and_infer_columns(df, target_col)
    except Exception:
        if saved_path.exists():
            saved_path.unlink()
        raise

    record = register_dataset_record(
        nama_file=filename,
        file_path=saved_path,
        feature_cols=feature_cols,
        target_col=chosen_target,
        jumlah_baris=len(df),
        set_active=True,
    )
    record["matched_blueprint_columns"] = [c for c in EXPECTED_FEATURES if c in feature_cols]
    record["missing_count"] = int(df.isna().sum().sum())
    return record


def _safe_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    except (TypeError, ValueError):
        return None


def get_dataset_summary(dataset_id: Optional[int] = None, preview_rows: int = 50) -> Dict[str, Any]:
    ds = get_dataset_by_id(dataset_id)
    file_path = Path(ds["file_path"])
    if not file_path.exists():
        raise ValueError(f"File dataset '{ds['nama_file']}' tidak ditemukan di disk.")

    df = load_dataframe(file_path)
    df.columns = [str(c).strip() for c in df.columns]
    target_col = ds["kolom_target"]
    feature_cols = ds["kolom_fitur"]

    df_target_norm = normalize_target_series(df[target_col])

    # Statistik deskriptif kolom numerik
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    descriptive_stats: List[Dict[str, Any]] = []
    for col in numeric_cols:
        s = df[col].dropna()
        descriptive_stats.append(
            {
                "column": col,
                "label": FEATURE_META.get(col, {}).get("label", col.replace("_", " ").title()),
                "unit": FEATURE_META.get(col, {}).get("unit", ""),
                "type": "numeric",
                "count": int(s.count()),
                "missing": int(df[col].isna().sum()),
                "mean": _safe_float(s.mean()),
                "std": _safe_float(s.std()),
                "min": _safe_float(s.min()),
                "median": _safe_float(s.median()),
                "max": _safe_float(s.max()),
            }
        )

    categorical_stats: List[Dict[str, Any]] = []
    for col in categorical_cols:
        vc = df[col].fillna("(kosong)").astype(str).value_counts().to_dict()
        categorical_stats.append(
            {
                "column": col,
                "label": FEATURE_META.get(col, {}).get("label", col.replace("_", " ").title()),
                "type": "categorical",
                "unique": int(df[col].nunique(dropna=True)),
                "missing": int(df[col].isna().sum()),
                "counts": {str(k): int(v) for k, v in vc.items()},
            }
        )

    # Distribusi kelas target
    target_counts = df_target_norm.dropna().astype(str).value_counts().to_dict()
    preferred_order = ["Rendah", "Sedang", "Tinggi", "Tidak Layak", "Perlu Perbaikan", "Layak"]
    sorted_target_keys = sorted(
        target_counts.keys(),
        key=lambda k: (preferred_order.index(k) if k in preferred_order else 99, k),
    )
    class_distribution = {k: int(target_counts[k]) for k in sorted_target_keys}

    # Matriks korelasi antar variabel numerik (+ target ter-encode untuk insight tambahan)
    corr_df = df[numeric_cols].copy()
    if len(sorted_target_keys) >= 2:
        order_map = {k: i for i, k in enumerate(sorted_target_keys)}
        corr_df[target_col] = df_target_norm.map(order_map)
    corr_matrix_raw = corr_df.corr(numeric_only=True).fillna(0.0)
    corr_labels = list(corr_matrix_raw.columns)
    corr_values = [
        [round(float(corr_matrix_raw.iloc[i, j]), 4) for j in range(len(corr_labels))]
        for i in range(len(corr_labels))
    ]

    # Preview baris data (ubah NaN -> None agar valid JSON)
    preview_df = df.head(preview_rows).copy()
    preview_df[target_col] = df_target_norm.head(preview_rows)
    preview_records = []
    for _, row in preview_df.iterrows():
        rec = {}
        for c in df.columns:
            val = row[c]
            if pd.isna(val):
                rec[c] = None
            elif isinstance(val, (np.integer,)):
                rec[c] = int(val)
            elif isinstance(val, (np.floating,)):
                rec[c] = round(float(val), 4)
            else:
                rec[c] = val
        preview_records.append(rec)

    # Metadata form prediksi dinamis sesuai dataset aktif
    feature_schema: List[Dict[str, Any]] = []
    for col in feature_cols:
        base_meta = dict(FEATURE_META.get(col, {}))
        if col in numeric_cols:
            s = df[col].dropna()
            feature_schema.append(
                {
                    "name": col,
                    "label": base_meta.get("label", col.replace("_", " ").title()),
                    "unit": base_meta.get("unit", ""),
                    "type": "number",
                    "min": _safe_float(s.min()),
                    "max": _safe_float(s.max()),
                    "default": _safe_float(s.median()),
                    "step": base_meta.get("step", 0.1),
                }
            )
        else:
            opts = sorted(df[col].dropna().astype(str).unique().tolist())
            feature_schema.append(
                {
                    "name": col,
                    "label": base_meta.get("label", col.replace("_", " ").title()),
                    "unit": "",
                    "type": "category",
                    "options": opts,
                    "default": opts[0] if opts else "",
                }
            )

    return {
        "dataset": ds,
        "columns": list(df.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "target_column": target_col,
        "total_rows": int(len(df)),
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "is_simulated_sample": "sample_las_smaw.csv" in str(ds["nama_file"]).lower(),
        "descriptive_stats": descriptive_stats,
        "categorical_stats": categorical_stats,
        "class_distribution": class_distribution,
        "correlation": {
            "labels": corr_labels,
            "matrix": corr_values,
        },
        "feature_schema": feature_schema,
        "preview": preview_records,
    }
