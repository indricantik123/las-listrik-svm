"""Pengujian otomatis REST API & pipeline ML untuk WeldSVM."""
import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_frontend(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    home = client.get("/")
    assert home.status_code == 200
    assert "WeldSVM" in home.text


def test_dataset_summary_and_template(client):
    r = client.get("/api/dataset/summary")
    assert r.status_code == 200
    data = r.json()
    assert data["total_rows"] >= 15
    assert "descriptive_stats" in data
    assert "correlation" in data
    assert len(data["correlation"]["labels"]) >= 3

    tpl = client.get("/api/dataset/template")
    assert tpl.status_code == 200
    assert "arus_listrik" in tpl.text


def test_upload_invalid_file_rejected(client):
    r = client.post(
        "/api/dataset/upload",
        files={"file": ("catatan.txt", io.BytesIO(b"hello world"), "text/plain")},
    )
    assert r.status_code == 400


def test_train_and_evaluation(client):
    r = client.post(
        "/api/model/train",
        json={
            "split_ratio": 0.8,
            "use_optimization": True,
            "optimization_method": "randomized_search",
            "cv_folds": 3,
            "scaler_type": "standard",
        },
    )
    assert r.status_code == 200
    ev = r.json()["evaluation"]
    assert ev["has_model"] is True
    assert ev["svm_default"] is not None
    assert ev["svm_optimized"] is not None
    assert 0.0 <= ev["svm_optimized"]["accuracy"] <= 1.0

    r_eval = client.get("/api/model/evaluation")
    assert r_eval.status_code == 200
    assert r_eval.json()["active_model"]["id"] == ev["active_model"]["id"]


def test_feature_importance(client):
    r = client.get("/api/analysis/feature-importance?refresh=true")
    assert r.status_code == 200
    data = r.json()
    assert len(data["features"]) >= 4
    assert len(data["beeswarm"]) > 0


def test_predict_history_and_export(client):
    payload = {
        "parameters": {
            "arus_listrik": 118,
            "tegangan": 25.5,
            "kecepatan_pengelasan": 2.8,
            "jenis_elektroda": "E7018",
            "ketebalan_plat": 6.0,
            "sudut_pengelasan": 75,
        }
    }
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 200
    pred = r.json()
    assert pred["predicted_class"] in {"Rendah", "Sedang", "Tinggi"}
    assert 0.0 <= pred["confidence_score"] <= 1.0
    assert pred["heat_input_kj_mm"] is not None

    hist = client.get("/api/predictions/history")
    assert hist.status_code == 200
    assert hist.json()["total"] >= 1

    csv_resp = client.get("/api/predictions/export/csv")
    assert csv_resp.status_code == 200
    assert "Kelas Prediksi" in csv_resp.content.decode("utf-8-sig")

    pdf_resp = client.get("/api/predictions/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF")


def test_explorer_and_path_traversal_blocked(client):
    r = client.get("/api/explorer")
    assert r.status_code == 200
    data = r.json()
    assert data["root_name"] == "las-listrik-svm"
    assert len(data["tree"]) > 0

    readme = client.get("/api/explorer/file?path=README.md")
    assert readme.status_code == 200
    assert "WeldSVM" in readme.json()["content"]

    blocked = client.get("/api/explorer/file?path=../../Windows/System32/cmd.exe")
    assert blocked.status_code == 403
