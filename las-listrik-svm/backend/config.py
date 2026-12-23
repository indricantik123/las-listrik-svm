"""Konfigurasi path, konstanta, dan default hyperparameter proyek."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"
DB_PATH = BASE_DIR / "data" / "las_listrik.db"
SAMPLE_DATASET_PATH = DATA_DIR / "sample_las_smaw.csv"

for directory in (DATA_DIR, UPLOADS_DIR, MODELS_DIR, FRONTEND_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Label target default sesuai blueprint (0=Rendah, 1=Sedang, 2=Tinggi)
CLASS_LABEL_MAP = {
    "0": "Rendah",
    "1": "Sedang",
    "2": "Tinggi",
    0: "Rendah",
    1: "Sedang",
    2: "Tinggi",
}

EXPECTED_FEATURES = [
    "arus_listrik",
    "tegangan",
    "kecepatan_pengelasan",
    "jenis_elektroda",
    "ketebalan_plat",
    "sudut_pengelasan",
]

DEFAULT_TARGET_COL = "tingkat_kekuatan"

FEATURE_META = {
    "arus_listrik": {
        "label": "Arus Listrik",
        "unit": "A",
        "type": "number",
        "min": 30,
        "max": 350,
        "step": 1,
        "default": 115,
    },
    "tegangan": {
        "label": "Tegangan",
        "unit": "V",
        "type": "number",
        "min": 10,
        "max": 60,
        "step": 0.5,
        "default": 24,
    },
    "kecepatan_pengelasan": {
        "label": "Kecepatan Pengelasan",
        "unit": "mm/s",
        "type": "number",
        "min": 0.5,
        "max": 20,
        "step": 0.1,
        "default": 3.2,
    },
    "jenis_elektroda": {
        "label": "Jenis Elektroda",
        "unit": "",
        "type": "category",
        "options": ["E6013", "E7016", "E7018"],
        "default": "E7018",
    },
    "ketebalan_plat": {
        "label": "Ketebalan Plat",
        "unit": "mm",
        "type": "number",
        "min": 1,
        "max": 50,
        "step": 0.5,
        "default": 6.0,
    },
    "sudut_pengelasan": {
        "label": "Sudut Pengelasan",
        "unit": "°",
        "type": "number",
        "min": 15,
        "max": 90,
        "step": 1,
        "default": 75,
    },
}

# Ruang pencarian hyperparameter default SVM
DEFAULT_PARAM_GRID = {
    "classifier__estimator__kernel": ["linear", "rbf", "poly"],
    "classifier__estimator__C": [0.1, 1.0, 10.0, 100.0],
    "classifier__estimator__gamma": ["scale", "auto", 0.01, 0.1],
}

ALLOWED_UPLOAD_EXTENSIONS = {".csv", ".xlsx", ".xls"}

# Folder/file yang diizinkan tampil di File Explorer proyek (read-only)
EXPLORER_IGNORE_NAMES = {
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".git",
    "node_modules",
}
