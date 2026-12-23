"""FastAPI Backend: Sistem Klasifikasi Tingkat Kekuatan Sambungan Las Listrik (SVM)."""
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.config import BASE_DIR, EXPLORER_IGNORE_NAMES, FRONTEND_DIR, SAMPLE_DATASET_PATH
from backend.database import db_session, init_db
from backend.schemas import PredictRequest, TrainRequest
from backend.services.dataset_service import (
    activate_dataset,
    ensure_sample_dataset_seeded,
    get_dataset_summary,
    list_datasets,
    save_uploaded_dataset,
)
from backend.services.export_service import export_history_csv, export_history_pdf
from backend.services.ml_service import (
    get_latest_evaluation,
    get_prediction_history,
    predict_sample,
    train_and_evaluate,
)
from backend.services.xai_service import _IMPORTANCE_CACHE, compute_feature_importance


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    ensure_sample_dataset_seeded()
    # Pastikan ada model awal agar Dashboard, Prediksi & Analisis langsung hidup saat pertama dibuka
    eval_state = get_latest_evaluation()
    if not eval_state["has_model"]:
        try:
            train_and_evaluate(
                split_ratio=0.8,
                use_optimization=True,
                optimization_method="grid_search",
                cv_folds=5,
                scaler_type="standard",
            )
        except Exception:
            pass
    yield


app = FastAPI(
    title="API Klasifikasi Kekuatan Sambungan Las Listrik (SVM)",
    description=(
        "REST API berbasis arsitektur Client-Server untuk manajemen dataset SMAW, "
        "pelatihan & optimasi parameter SVM (GridSearchCV/RandomizedSearchCV), "
        "prediksi kekuatan sambungan, dan analisis pengaruh variabel (XAI)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoint inti sesuai Blueprint (halaman 5)
# ---------------------------------------------------------------------------

@app.post("/api/dataset/upload", tags=["Dataset"])
async def upload_dataset(
    file: UploadFile = File(...),
    target_column: Optional[str] = Form(default=None),
):
    """Mengunggah dataset pengelasan (.csv / .xlsx) dan memvalidasi kolom."""
    try:
        content = await file.read()
        record = save_uploaded_dataset(file.filename or "dataset.csv", content, target_column)
        return {
            "status": "success",
            "message": f"Dataset '{record['nama_file']}' berhasil diunggah ({record['jumlah_baris']} baris).",
            "dataset": record,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memproses file dataset: {exc}")


@app.get("/api/dataset/summary", tags=["Dataset"])
def dataset_summary(dataset_id: Optional[int] = Query(default=None), preview_rows: int = Query(default=50, ge=5, le=200)):
    """Mengambil statistik deskriptif, pratinjau data, dan matriks korelasi."""
    try:
        return get_dataset_summary(dataset_id=dataset_id, preview_rows=preview_rows)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menghitung ringkasan dataset: {exc}")


@app.post("/api/model/train", tags=["Model SVM"])
def train_model(payload: TrainRequest):
    """Menjalankan preprocessing, split/K-Fold, SVM Default & optimasi, lalu menyimpan model .joblib."""
    try:
        result = train_and_evaluate(
            dataset_id=payload.dataset_id,
            split_ratio=payload.split_ratio,
            use_optimization=payload.use_optimization,
            optimization_method=payload.optimization_method,
            cv_folds=payload.cv_folds,
            scaler_type=payload.scaler_type,
            random_state=payload.random_state,
        )
        _IMPORTANCE_CACHE.clear()
        return {"status": "success", "evaluation": result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal melatih model SVM: {exc}")


@app.get("/api/model/evaluation", tags=["Model SVM"])
def model_evaluation():
    """Mengambil perbandingan performa SVM Default vs Teroptimasi untuk ditampilkan di Frontend."""
    return get_latest_evaluation()


@app.get("/api/analysis/feature-importance", tags=["Analisis Variabel"])
def feature_importance(refresh: bool = Query(default=False)):
    """Menghitung dan mengembalikan skor pengaruh setiap variabel pengelasan."""
    try:
        return compute_feature_importance(force_refresh=refresh)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menghitung analisis pengaruh variabel: {exc}")


@app.post("/api/predict", tags=["Prediksi"])
def predict(payload: PredictRequest):
    """Menerima input variabel pengelasan (JSON), menjalankan prediksi, dan menyimpan ke log."""
    try:
        return predict_sample(payload.parameters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal menjalankan prediksi: {exc}")


@app.get("/api/predictions/history", tags=["Prediksi"])
def prediction_history(
    limit: int = Query(default=200, ge=1, le=1000),
    search: Optional[str] = Query(default=None),
    predicted_class: Optional[str] = Query(default=None),
):
    """Mengambil daftar riwayat prediksi beserta filter pencarian."""
    rows = get_prediction_history(limit=limit, search=search, predicted_class=predicted_class)
    return {"total": len(rows), "items": rows}


# ---------------------------------------------------------------------------
# Endpoint pendukung UI (Dashboard, manajemen dataset, ekspor & file explorer)
# ---------------------------------------------------------------------------

@app.get("/api/health", tags=["System"])
def health_check():
    return {"status": "ok", "service": "las-listrik-svm"}


@app.get("/api/dashboard/overview", tags=["Dashboard"])
def dashboard_overview():
    ds_list = list_datasets()
    active_ds = ds_list[0] if ds_list else None
    eval_data = get_latest_evaluation()
    with db_session() as conn:
        total_preds = conn.execute("SELECT COUNT(*) AS cnt FROM prediction_logs").fetchone()["cnt"]
        recent_preds = conn.execute(
            "SELECT predicted_class, COUNT(*) AS cnt FROM prediction_logs GROUP BY predicted_class"
        ).fetchall()
    pred_breakdown = {r["predicted_class"]: int(r["cnt"]) for r in recent_preds}

    feat_summary = None
    if eval_data["has_model"]:
        try:
            fi = compute_feature_importance(force_refresh=False)
            feat_summary = {
                "method": fi["method"],
                "features": fi["features"][:6],
                "insight_summary": fi["insight_summary"],
            }
        except Exception:
            feat_summary = None

    return {
        "active_dataset": active_ds,
        "total_datasets": len(ds_list),
        "total_predictions": int(total_preds),
        "prediction_breakdown": pred_breakdown,
        "evaluation": eval_data,
        "feature_importance_summary": feat_summary,
    }


@app.get("/api/datasets", tags=["Dataset"])
def get_all_datasets():
    return {"datasets": list_datasets()}


@app.post("/api/dataset/activate/{dataset_id}", tags=["Dataset"])
def set_active_dataset(dataset_id: int):
    try:
        ds = activate_dataset(dataset_id)
        return {"status": "success", "dataset": ds, "message": f"Dataset aktif diubah ke '{ds['nama_file']}'."}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/dataset/template", tags=["Dataset"])
def download_dataset_template():
    if not SAMPLE_DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="Template dataset tidak ditemukan.")
    return FileResponse(
        path=str(SAMPLE_DATASET_PATH),
        filename="template_dataset_las_smaw.csv",
        media_type="text/csv",
    )


@app.get("/api/predictions/export/csv", tags=["Prediksi"])
def export_csv():
    rows = get_prediction_history(limit=1000)
    data = export_history_csv(rows)
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="riwayat_prediksi_las_svm.csv"'},
    )


@app.get("/api/predictions/export/pdf", tags=["Prediksi"])
def export_pdf():
    rows = get_prediction_history(limit=1000)
    data = export_history_pdf(rows)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="riwayat_prediksi_las_svm.pdf"'},
    )


def _scan_dir(directory: Path, max_depth: int = 4, depth: int = 0) -> List[Dict[str, Any]]:
    if depth > max_depth or not directory.exists():
        return []
    entries: List[Dict[str, Any]] = []
    items = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    for item in items:
        if item.name in EXPLORER_IGNORE_NAMES:
            continue
        rel_path = item.relative_to(BASE_DIR).as_posix()
        stat = item.stat()
        mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
        if item.is_dir():
            entries.append(
                {
                    "name": item.name,
                    "path": rel_path,
                    "type": "dir",
                    "size_bytes": None,
                    "modified_at": mtime,
                    "children": _scan_dir(item, max_depth=max_depth, depth=depth + 1),
                }
            )
        else:
            entries.append(
                {
                    "name": item.name,
                    "path": rel_path,
                    "type": "file",
                    "size_bytes": int(stat.st_size),
                    "modified_at": mtime,
                }
            )
    return entries


@app.get("/api/explorer", tags=["File Explorer"])
def project_file_explorer():
    """Menampilkan struktur folder & file proyek secara read-only (aman dari path traversal)."""
    return {
        "root_name": BASE_DIR.name,
        "root_path": str(BASE_DIR),
        "tree": _scan_dir(BASE_DIR),
    }


@app.get("/api/explorer/file", tags=["File Explorer"])
def preview_project_file(path: str = Query(..., description="Relative path di dalam folder proyek")):
    """Pratinjau isi file teks proyek secara read-only."""
    target = (BASE_DIR / path).resolve()
    try:
        target.relative_to(BASE_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Akses di luar direktori proyek tidak diizinkan.")

    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File tidak ditemukan.")
    if any(part in EXPLORER_IGNORE_NAMES for part in target.parts):
        raise HTTPException(status_code=403, detail="File tidak dapat dipratinjau.")

    allowed_text_ext = {".py", ".js", ".css", ".html", ".md", ".txt", ".csv", ".json", ".bat"}
    if target.suffix.lower() not in allowed_text_ext:
        return {
            "path": path,
            "name": target.name,
            "size_bytes": target.stat().st_size,
            "previewable": False,
            "content": "File biner (tidak dapat dipratinjau sebagai teks).",
        }

    content = target.read_text(encoding="utf-8", errors="replace")
    truncated = len(content) > 15000
    return {
        "path": path,
        "name": target.name,
        "size_bytes": target.stat().st_size,
        "previewable": True,
        "truncated": truncated,
        "content": content[:15000],
    }


# ---------------------------------------------------------------------------
# Serve Frontend SPA (HTML/CSS/JS)
# ---------------------------------------------------------------------------
if (FRONTEND_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
if (FRONTEND_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")


@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
