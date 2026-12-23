import { api } from "../api.js";
import { bindTooltips, renderGroupedBarComparison, renderHorizontalBarChart } from "../charts.js";

function esc(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

export async function renderDashboard(container, ctx) {
  const data = await api.getOverview();
  const ds = data.active_dataset;
  const evalData = data.evaluation || {};
  const active = evalData.active_model;
  const defModel = evalData.svm_default;
  const optModel = evalData.svm_optimized;
  const deltaAcc = evalData.improvement ? evalData.improvement.accuracy_delta * 100 : null;
  const fi = data.feature_importance_summary;

  if (ds) ctx.setActiveDatasetLabel(`${ds.nama_file} (${ds.jumlah_baris} baris)`);
  ctx.setModelStatus(active);

  const isSimulated = ds && ds.nama_file.toLowerCase().includes("sample_las_smaw.csv");

  const fiBars = fi && fi.features
    ? renderHorizontalBarChart(
        fi.features.map((f, i) => ({
          label: f.label,
          value: f.importance_pct,
          color: i === 0 ? "#f59e0b" : "#0284c7",
          tip: `<b>${f.label}</b><br>Kontribusi relatif: <b>${f.importance_pct.toFixed(1)}%</b><br>Arah: <b>${f.direction}</b>`,
        })),
        { suffix: "%" }
      )
    : `<div class="empty-box">Latih model terlebih dahulu untuk melihat grafik pengaruh variabel.</div>`;

  const predDistEntries = Object.entries(data.prediction_breakdown || {});
  const predBreakdownHtml = predDistEntries.length
    ? predDistEntries
        .map(([k, v]) => {
          const cls = k.toLowerCase().includes("tinggi") || k.toLowerCase() === "layak"
            ? "badge-success"
            : k.toLowerCase().includes("sedang") || k.toLowerCase().includes("perlu")
              ? "badge-warning"
              : "badge-danger";
          return `<span class="badge ${cls}">${esc(k)}: ${v}</span>`;
        })
        .join(" ")
    : `<span class="text-muted text-sm">Belum ada riwayat prediksi.</span>`;

  container.innerHTML = `
    ${isSimulated ? `
      <div class="notice notice-amber">
        <div>
          <strong>Info Data Awal:</strong> Aplikasi saat ini memuat <code>sample_las_smaw.csv</code> (240 baris data <strong>simulasi</strong> untuk demo & pengujian sistem).
          Unggah dataset hasil pengujian SMAW riil Anda melalui menu <strong>Manajemen Dataset</strong> sebelum pengambilan data akhir laporan TA.
        </div>
        <button class="btn btn-secondary btn-sm" data-go="dataset">Kelola Dataset</button>
      </div>
    ` : ""}

    <div class="grid grid-4">
      <div class="kpi-card">
        <div class="kpi-label">Dataset Aktif</div>
        <div class="kpi-value">${ds ? ds.jumlah_baris : 0} <span class="text-sm text-muted" style="font-weight:500;">baris</span></div>
        <div class="kpi-meta">${ds ? esc(ds.nama_file) : "Belum ada dataset"}</div>
      </div>

      <div class="kpi-card">
        <div class="kpi-label">Akurasi Model Terbaik</div>
        <div class="kpi-value">${active ? `${(active.accuracy * 100).toFixed(1)}%` : "-"}</div>
        <div class="kpi-meta">
          ${active ? `<span class="badge badge-info">${esc(active.tipe_model)}</span>` : ""}
          ${deltaAcc !== null ? `<span class="badge ${deltaAcc >= 0 ? "badge-success" : "badge-warning"}">${deltaAcc >= 0 ? "+" : ""}${deltaAcc.toFixed(1)}% vs default</span>` : ""}
        </div>
      </div>

      <div class="kpi-card">
        <div class="kpi-label">F1-Score (Weighted)</div>
        <div class="kpi-value">${active ? `${(active.f1_score * 100).toFixed(1)}%` : "-"}</div>
        <div class="kpi-meta">
          ${active ? `Kernel: <strong>${esc(active.kernel)}</strong> · C=${active.param_c} · γ=${esc(active.param_gamma)}` : "Belum dilatih"}
        </div>
      </div>

      <div class="kpi-card">
        <div class="kpi-label">Total Riwayat Prediksi</div>
        <div class="kpi-value">${data.total_predictions}</div>
        <div class="kpi-meta">${predBreakdownHtml}</div>
      </div>
    </div>

    <div class="grid grid-2">
      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Perbandingan Performa SVM</h2>
            <p class="card-sub">SVM Default vs SVM Teroptimasi (metrik evaluasi data uji)</p>
          </div>
          <button class="btn btn-secondary btn-sm" data-go="training">Detail Training →</button>
        </div>
        <div class="chart-box">
          ${defModel ? renderGroupedBarComparison(defModel, optModel) : `<div class="empty-box">Model belum dilatih.</div>`}
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Pengaruh Variabel Pengelasan</h2>
            <p class="card-sub">${fi ? esc(fi.method) : "Analisis kontribusi fitur"}</p>
          </div>
          <button class="btn btn-secondary btn-sm" data-go="analysis">Analisis Lengkap →</button>
        </div>
        <div class="chart-box">${fiBars}</div>
        ${fi ? `<p class="text-sm text-muted mt-12" style="margin-bottom:0;">${esc(fi.insight_summary)}</p>` : ""}
      </section>
    </div>

    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Alur Kerja Sistem (Sesuai Blueprint TA)</h2>
          <p class="card-sub">Akses cepat ke seluruh modul aplikasi dan struktur file proyek</p>
        </div>
      </div>
      <div class="grid grid-3">
        <button class="btn btn-secondary" style="justify-content:flex-start;padding:14px;" data-go="dataset">
          <span>1. Upload & Audit Dataset (.csv/.xlsx)</span>
        </button>
        <button class="btn btn-secondary" style="justify-content:flex-start;padding:14px;" data-go="training">
          <span>2. Pelatihan & GridSearchCV SVM</span>
        </button>
        <button class="btn btn-primary" style="justify-content:flex-start;padding:14px;" data-go="predict">
          <span>3. Simulasi Prediksi Baru</span>
        </button>
        <button class="btn btn-secondary" style="justify-content:flex-start;padding:14px;" data-go="analysis">
          <span>4. Interpretabilitas (XAI / Beeswarm)</span>
        </button>
        <button class="btn btn-secondary" style="justify-content:flex-start;padding:14px;" data-go="history">
          <span>5. Riwayat & Ekspor CSV/PDF</span>
        </button>
        <button class="btn btn-secondary" style="justify-content:flex-start;padding:14px;" data-go="explorer">
          <span>6. File Explorer Proyek</span>
        </button>
      </div>
    </section>
  `;

  container.querySelectorAll("[data-go]").forEach((btn) => {
    btn.addEventListener("click", () => ctx.navigate(btn.getAttribute("data-go")));
  });
  bindTooltips(container);
}
