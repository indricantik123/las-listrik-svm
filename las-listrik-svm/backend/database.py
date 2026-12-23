"""Koneksi dan skema database SQLite sesuai blueprint."""
import sqlite3
from contextlib import contextmanager
from typing import Iterator

from backend.config import DB_PATH


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session() -> Iterator[sqlite3.Connection]:
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Membuat 3 tabel utama sesuai blueprint: datasets, model_evaluations, prediction_logs."""
    with db_session() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nama_file VARCHAR(255) NOT NULL,
                jumlah_baris INTEGER NOT NULL,
                tanggal_upload DATETIME NOT NULL,
                file_path TEXT NOT NULL,
                kolom_fitur_json TEXT NOT NULL,
                kolom_target VARCHAR(100) NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS model_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                tipe_model VARCHAR(30) NOT NULL CHECK (tipe_model IN ('SVM_Default', 'SVM_Optimized')),
                kernel VARCHAR(30) NOT NULL,
                param_c REAL NOT NULL,
                param_gamma VARCHAR(30) NOT NULL,
                accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                f1_score REAL NOT NULL,
                confusion_matrix_json TEXT NOT NULL,
                created_at DATETIME NOT NULL,
                model_path TEXT,
                cv_score REAL,
                split_ratio VARCHAR(20),
                cv_folds INTEGER,
                optimization_method VARCHAR(40),
                scaler_type VARCHAR(30),
                class_labels_json TEXT,
                feature_names_json TEXT,
                training_log_json TEXT,
                is_active INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER NOT NULL,
                input_parameters_json TEXT NOT NULL,
                predicted_class VARCHAR(60) NOT NULL,
                confidence_score REAL NOT NULL,
                created_at DATETIME NOT NULL,
                probabilities_json TEXT,
                rekomendasi TEXT,
                FOREIGN KEY (model_id) REFERENCES model_evaluations(id) ON DELETE CASCADE
            );
            """
        )
