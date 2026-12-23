import { api } from "../api.js";
import { bindTooltips, renderConfusionMatrix, renderGroupedBarComparison } from "../charts.js";

function esc(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function pct(v) {
  return v !== null && v !== undefined ? `${(v * 100).toFixed(2)}%` : "-";
}

function deltaBadge(delta) {
  if (delta === null || delta === undefined) return "-";
  const d = delta * 100;
  const cls = d > 0 ? "badge-success" : d < 0 ? "badge-danger" : "badge-neutral";
  return `<span class="badge ${cls}">${d > 0 ? "+" : ""}${d.toFixed(2)}%</span>`;
}

export async function renderTrainingPage(container, ctx) {
  const [dsResp, evalData] = await Promise.all([
    api.getDatasets(),
    api.getModelEvaluation(),
  ]);
  const datasets = dsResp.datasets || [];
  const defModel = evalData.svm_default;
  const optModel = evalData.svm_optimized;
  const imp = evalData.improvement;

  ctx.setModelStatus(evalData.active_model);

  const dsOptions = datasets
    .map((d) => `<option value="${d.id}" ${d.is_active ? "selected" : ""}>${esc(d.nama_file)} (${d.jumlah_baris} baris)</option>`)
    .join("");

  const comparisonTable = defModel
    ? `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Metrik / Konfigurasi</th>
              <th>SVM Default</th>
              <th>SVM Teroptimasi</th>
              <th>Selisih (Δ)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><strong>Kernel</strong></td><td><code>${esc(defModel.kernel)}</code></td><td><code>${optModel ? esc(optModel.kernel) : "-"}</code></td><td>-</td></tr>
            <tr><td><strong>Parameter C</strong></td><td>${defModel.param_c}</td><td>${optModel ? optModel.param_c : "-"}</td><td>-</td></tr>
            <tr><td><strong>Parameter Gamma (γ)</strong></td><td><code>${esc(defModel.param_gamma)}</code></td><td><code>${optModel ? esc(optModel.param_gamma) : "-"}</code></td><td>-</td></tr>
            <tr><td><strong>Accuracy</strong></td><td>${pct(defModel.accuracy)}</td><td><strong>${optModel ? pct(optModel.accuracy) : "-"}</strong></td><td>${imp ? deltaBadge(imp.accuracy_delta) : "-"}</td></tr>
            <tr><td><strong>Precision (weighted)</strong></td><td>${pct(defModel.precision_score)}</td><td><strong>${optModel ? pct(optModel.precision_score) : "-"}</strong></td><td>${imp ? deltaBadge(imp.precision_delta) : "-"}</td></tr>
            <tr><td><strong>Recall (weighted)</strong></td><td>${pct(defModel.recall_score)}</td><td><strong>${optModel ? pct(optModel.recall_score) : "-"}</strong></td><td>${imp ? deltaBadge(imp.recall_delta) : "-"}</td></tr>
            <tr><td><strong>F1-Score (weighted)</strong></td><td>${pct(defModel.f1_score)}</td><td><strong>${optModel ? pct(optModel.f1_score) : "-"}</strong></td><td>${imp ? deltaBadge(imp.f1_delta) : "-"}</td></tr>
            <tr><td><strong>Skor K-Fold CV</strong></td><td>${pct(defModel.cv_score)}</td><td>${optModel ? pct(optModel.cv_score) : "-"}</td><td>-</td></tr>
          </tbody>
        </table>
      </div>
    `
    : `<div class="empty-box">Belum ada hasil evaluasi. Klik <strong>Jalankan Pelatihan & Optimasi</strong> untuk memulai.</div>`;

  const logsText = evalData.training_log && evalData.training_log.length
    ? evalData.training_log.join("\n")
    : "Belum ada log pelatihan.";

  container.innerHTML = `
    <div class="grid grid-sidebar-layout">
      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Konfigurasi Pelatihan SVM</h2>
            <p class="card-sub">Preprocessing otomatis (imputasi, One-Hot, scaling)</p>
          </div>
        </div>
        <form id="trainForm">
          <div class="form-group mb-12">
            <label for="trainDataset">Dataset</label>
            <select id="trainDataset">${dsOptions}</select>
          </div>

          <div class="form-grid mb-12">
            <div class="form-group">
              <label for="splitRatio">Rasio Split Data</label>
              <select id="splitRatio">
                <option value="0.8" selected>80 : 20 (Default)</option>
                <option value="0.75">75 : 25</option>
                <option value="0.7">70 : 30</option>
                <option value="0.85">85 : 15</option>
              </select>
            </div>
            <div class="form-group">
              <label for="cvFolds">K-Fold CV (k)</label>
              <select id="cvFolds">
                <option value="3">k = 3</option>
                <option value="5" selected>k = 5 (Disarankan)</option>
                <option value="10">k = 10</option>
              </select>
            </div>
          </div>

          <div class="form-group mb-12">
            <label for="scalerType">Feature Scaling (Wajib untuk SVM)</label>
            <select id="scalerType">
              <option value="standard" selected>StandardScaler (Z-score)</option>
              <option value="minmax">MinMaxScaler (0–1)</option>
            </select>
          </div>

          <label class="checkbox-row mb-12">
            <input type="checkbox" id="useOptimization" checked />
            <span><strong>Aktifkan Optimasi Parameter</strong><br><span class="text-sm text-muted">Cari kernel, C, dan γ terbaik secara otomatis</span></span>
          </label>

          <div class="form-group mb-12" id="optMethodWrap">
            <label for="optMethod">Metode Optimasi</label>
            <select id="optMethod">
              <option value="grid_search" selected>GridSearchCV (Exhaustive)</option>
              <option value="randomized_search">RandomizedSearchCV (Lebih Cepat)</option>
            </select>
          </div>

          <button type="submit" class="btn btn-primary" style="width:100%;" id="trainBtn">
            ▶ Jalankan Pelatihan & Optimasi
          </button>
        </form>

        <div class="notice notice-blue mt-16">
          <div>
            <strong>Ruang Grid Default:</strong><br>
            Kernel: <code>linear, rbf, poly</code><br>
            C: <code>0.1, 1, 10, 100</code> · γ: <code>scale, auto, 0.01, 0.1</code>
          </div>
        </div>
      </section>

      <div class="grid" style="gap:16px;">
        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Log Proses Pelatihan</h2>
              <p class="card-sub">${evalData.dataset ? `Dataset terakhir: ${esc(evalData.dataset.nama_file)}` : "Riwayat eksekusi pipeline ML"}</p>
            </div>
            ${evalData.active_model ? `<span class="badge badge-success">Model Aktif: ${esc(evalData.active_model.tipe_model)}</span>` : ""}
          </div>
          <div class="log-box" id="trainLogBox">${esc(logsText)}</div>
        </section>

        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Perbandingan SVM Default vs SVM Teroptimasi</h2>
              <p class="card-sub">Evaluasi pada data uji yang terpisah (bebas data leakage)</p>
            </div>
          </div>
          ${defModel ? `<div class="chart-box mb-12">${renderGroupedBarComparison(defModel, optModel)}</div>` : ""}
          ${comparisonTable}
        </section>
      </div>
    </div>

    ${defModel ? `
      <div class="grid grid-2">
        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Confusion Matrix — SVM Default</h2>
              <p class="card-sub">kernel=${esc(defModel.kernel)}, C=${defModel.param_c}, γ=${esc(defModel.param_gamma)}</p>
            </div>
          </div>
          ${renderConfusionMatrix(defModel.confusion_matrix, "SVM Default")}
        </section>

        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Confusion Matrix — SVM Teroptimasi</h2>
              <p class="card-sub">${optModel ? `kernel=${esc(optModel.kernel)}, C=${optModel.param_c}, γ=${esc(optModel.param_gamma)}` : "Optimasi belum dijalankan"}</p>
            </div>
          </div>
          ${optModel ? renderConfusionMatrix(optModel.confusion_matrix, "SVM Teroptimasi") : `<div class="empty-box">Aktifkan optimasi parameter untuk melihat perbandingan confusion matrix.</div>`}
        </section>
      </div>
    ` : ""}
  `;

  const optCheck = container.querySelector("#useOptimization");
  const optWrap = container.querySelector("#optMethodWrap");
  optCheck.addEventListener("change", () => {
    optWrap.style.display = optCheck.checked ? "flex" : "none";
  });

  const form = container.querySelector("#trainForm");
  const trainBtn = container.querySelector("#trainBtn");
  const logBox = container.querySelector("#trainLogBox");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    trainBtn.disabled = true;
    trainBtn.innerHTML = `<span class="spinner"></span> Sedang melatih model SVM...`;
    logBox.textContent = "Menjalankan preprocessing, split data, dan cross-validation SVM...\nHarap tunggu beberapa detik.";
    try {
      const payload = {
        dataset_id: Number(container.querySelector("#trainDataset").value),
        split_ratio: Number(container.querySelector("#splitRatio").value),
        cv_folds: Number(container.querySelector("#cvFolds").value),
        scaler_type: container.querySelector("#scalerType").value,
        use_optimization: optCheck.checked,
        optimization_method: container.querySelector("#optMethod").value,
      };
      const resp = await api.trainModel(payload);
      ctx.toast("Pelatihan & optimasi SVM selesai. Model .joblib disimpan.", "success");
      ctx.setModelStatus(resp.evaluation.active_model);
      await ctx.reloadCurrentPage();
    } catch (err) {
      ctx.toast(err.message, "error");
      logBox.textContent = `ERROR: ${err.message}`;
      trainBtn.disabled = false;
      trainBtn.textContent = "▶ Jalankan Pelatihan & Optimasi";
    }
  });

  bindTooltips(container);
}
