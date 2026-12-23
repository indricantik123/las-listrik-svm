/**
 * REST API Client wrapper untuk berkomunikasi dengan backend FastAPI.
 */
async function request(url, options = {}) {
  const res = await fetch(url, options);
  const contentType = res.headers.get("content-type") || "";
  if (!res.ok) {
    let message = `HTTP ${res.status}`;
    if (contentType.includes("application/json")) {
      const err = await res.json().catch(() => ({}));
      message = err.detail || err.message || message;
    } else {
      message = (await res.text().catch(() => "")) || message;
    }
    throw new Error(message);
  }
  if (contentType.includes("application/json")) {
    return res.json();
  }
  return res;
}

export const api = {
  getOverview: () => request("/api/dashboard/overview"),
  getDatasets: () => request("/api/datasets"),
  getDatasetSummary: (datasetId = null, previewRows = 50) => {
    const params = new URLSearchParams({ preview_rows: String(previewRows) });
    if (datasetId) params.set("dataset_id", String(datasetId));
    return request(`/api/dataset/summary?${params.toString()}`);
  },
  uploadDataset: (file, targetColumn = "") => {
    const fd = new FormData();
    fd.append("file", file);
    if (targetColumn) fd.append("target_column", targetColumn);
    return request("/api/dataset/upload", { method: "POST", body: fd });
  },
  activateDataset: (datasetId) =>
    request(`/api/dataset/activate/${datasetId}`, { method: "POST" }),
  trainModel: (payload) =>
    request("/api/model/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getModelEvaluation: () => request("/api/model/evaluation"),
  getFeatureImportance: (refresh = false) =>
    request(`/api/analysis/feature-importance?refresh=${refresh ? "true" : "false"}`),
  predict: (parameters) =>
    request("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ parameters }),
    }),
  getHistory: ({ search = "", predictedClass = "", limit = 200 } = {}) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (search) params.set("search", search);
    if (predictedClass) params.set("predicted_class", predictedClass);
    return request(`/api/predictions/history?${params.toString()}`);
  },
  getExplorerTree: () => request("/api/explorer"),
  getExplorerFile: (path) =>
    request(`/api/explorer/file?path=${encodeURIComponent(path)}`),
};
