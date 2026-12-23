"""Skema validasi Pydantic untuk request dan response REST API."""
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class TrainRequest(BaseModel):
    dataset_id: Optional[int] = Field(
        default=None, description="ID dataset. Jika kosong, memakai dataset aktif."
    )
    split_ratio: float = Field(
        default=0.8,
        ge=0.5,
        le=0.9,
        description="Proporsi data latih (contoh 0.8 untuk 80:20).",
    )
    use_optimization: bool = Field(
        default=True,
        description="Aktifkan optimasi parameter otomatis (GridSearchCV / RandomizedSearchCV).",
    )
    optimization_method: Literal["grid_search", "randomized_search"] = Field(
        default="grid_search"
    )
    cv_folds: int = Field(default=5, ge=2, le=10)
    scaler_type: Literal["standard", "minmax"] = Field(default="standard")
    random_state: int = Field(default=42, ge=0)


class PredictRequest(BaseModel):
    parameters: Dict[str, Any] = Field(
        ...,
        description="Dictionary variabel input pengelasan (arus_listrik, tegangan, dll.).",
    )


class PredictionResponse(BaseModel):
    prediction_id: int
    model_id: int
    model_type: str
    predicted_class: str
    confidence_score: float
    probabilities: Dict[str, float]
    rekomendasi: str
    input_parameters: Dict[str, Any]
    heat_input_kj_mm: Optional[float] = None
    created_at: str


class DatasetActivateResponse(BaseModel):
    id: int
    nama_file: str
    jumlah_baris: int
    message: str


class ExplorerEntry(BaseModel):
    name: str
    path: str
    type: Literal["file", "dir"]
    size_bytes: Optional[int] = None
    modified_at: Optional[str] = None
    children: Optional[List["ExplorerEntry"]] = None
