import { api } from "../api.js";
import { bindTooltips, renderClassDistributionChart, renderCorrelationHeatmap } from "../charts.js";

function esc(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

export async function renderDatasetPage(container, ctx) {
  const [listResp, summary] = await Promise.all([
    api.getDatasets(),
    api.getDatasetSummary(null, 50),
  ]);
  const datasets = listResp.datasets || [];
  const ds = summary.dataset;
  ctx.setActiveDatasetLabel(`${ds.nama_file} (${ds.jumlah_baris} baris)`);

  const statsRows = summary.descriptive_stats
    .map(
      (s) => `
      <tr>
        <td><strong>${esc(s.label)}</strong><div class="text-sm text-muted font-mono">${esc(s.column)}</div></td>
        <td>${esc(s.unit || "-")}</td>
        <td class="num-col">${s.count}</td>
        <td class="num-col">${s.missing > 0 ? `<span class="badge badge-warning">${s.missing}</span>` : "0"}</td>
        <td class="num-col">${s.mean ?? "-"}</td>
        <td class="num-col">${s.std ?? "-"}</td>
        <td class="num-col">${s.min ?? "-"}</td>
        <td class="num-col">${s.median ?? "-"}</td>
        <td class="num-col">${s.max ?? "-"}</td>
      </tr>`
    )
    .join("");

  const catSummary = summary.categorical_stats
    .map((c) => {
      const chips = Object.entries(c.counts)
        .map(([k, v]) => `<span class="badge badge-neutral">${esc(k)}: ${v}</span>`)
        .join(" ");
      return `<div class="mb-12"><strong>${esc(c.label)}</strong> <span class="text-sm text-muted">(missing: ${c.missing})</span><div class="flex flex-wrap gap-8 mt-12" style="margin-top:6px;">${chips}</div></div>`;
    })
    .join("");

  const previewHeaders = summary.columns.map((c) => `<th>${esc(c)}</th>`).join("");
  const previewBody = summary.preview
    .map(
      (row) =>
        `<tr>${summary.columns
          .map((c) => {
            const val = row[c];
            if (val === null || val === undefined) return `<td><span class="badge badge-warning">NaN</span></td>`;
            return `<td>${esc(val)}</td>`;
          })
          .join("")}</tr>`
    )
    .join("");

  const dsListRows = datasets
    .map(
      (d) => `
      <tr>
        <td><strong>${esc(d.nama_file)}</strong>${d.is_active ? ` <span class="badge badge-success">Aktif</span>` : ""}</td>
        <td class="num-col">${d.jumlah_baris}</td>
        <td><code>${esc(d.kolom_target)}</code></td>
        <td class="text-sm text-muted">${esc(d.tanggal_upload)}</td>
        <td>
          ${d.is_active ? "-" : `<button class="btn btn-secondary btn-sm" data-activate="${d.id}">Jadikan Aktif</button>`}
        </td>
      </tr>`
    )
    .join("");

  container.innerHTML = `
    <div class="grid grid-2">
      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Unggah Dataset Pengelasan</h2>
            <p class="card-sub">Format didukung: <code>.csv</code> atau <code>.xlsx</code> (minimal 15 baris)</p>
          </div>
          <a class="btn btn-secondary btn-sm" href="/api/dataset/template" download>↓ Template CSV</a>
        </div>
        <div class="dropzone" id="datasetDropzone">
          <div class="dropzone-title">Tarik & lepas file .csv / .xlsx di sini</div>
          <div class="dropzone-sub">atau klik untuk memilih file dari komputer</div>
          <input type="file" id="datasetFileInput" accept=".csv,.xlsx,.xls" hidden />
        </div>
        <div class="form-group mt-12">
          <label for="targetColInput">Nama Kolom Target (opsional)</label>
          <input type="text" id="targetColInput" placeholder="Kosongkan untuk deteksi otomatis (default: tingkat_kekuatan)" />
        </div>
        <div class="mt-12 flex flex-between">
          <span class="text-sm text-muted" id="selectedFileName">Belum ada file dipilih.</span>
          <button class="btn btn-primary" id="uploadDatasetBtn" disabled>Unggah & Validasi</button>
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Ringkasan Dataset Aktif</h2>
            <p class="card-sub">${esc(ds.nama_file)}</p>
          </div>
          ${summary.is_simulated_sample ? `<span class="badge badge-warning">Data Simulasi</span>` : `<span class="badge badge-success">Data Pengguna</span>`}
        </div>
        <div class="grid grid-3 mb-12">
          <div class="kpi-card" style="padding:12px;">
            <div class="kpi-label">Baris</div>
            <div class="kpi-value" style="font-size:22px;">${summary.total_rows}</div>
          </div>
          <div class="kpi-card" style="padding:12px;">
            <div class="kpi-label">Missing</div>
            <div class="kpi-value" style="font-size:22px;">${summary.total_missing}</div>
          </div>
          <div class="kpi-card" style="padding:12px;">
            <div class="kpi-label">Duplikat</div>
            <div class="kpi-value" style="font-size:22px;">${summary.duplicate_rows}</div>
          </div>
        </div>
        <div class="card-title" style="font-size:13.5px;margin-bottom:8px;">Distribusi Kelas Target (<code>${esc(summary.target_column)}</code>)</div>
        <div class="chart-box">${renderClassDistributionChart(summary.class_distribution)}</div>
        ${catSummary ? `<div class="mt-12">${catSummary}</div>` : ""}
      </section>
    </div>

    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Daftar Dataset Tersimpan</h2>
          <p class="card-sub">Pilih dataset aktif sebelum menjalankan pelatihan model SVM</p>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Nama File</th><th class="num-col">Jumlah Baris</th><th>Kolom Target</th><th>Tanggal Upload</th><th>Aksi</th></tr></thead>
          <tbody>${dsListRows}</tbody>
        </table>
      </div>
    </section>

    <div class="grid grid-2">
      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Heatmap Korelasi Variabel</h2>
            <p class="card-sub">Korelasi Pearson antar variabel numerik & kelas target</p>
          </div>
        </div>
        <div class="chart-box">
          ${renderCorrelationHeatmap(summary.correlation.labels, summary.correlation.matrix)}
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Statistik Deskriptif</h2>
            <p class="card-sub">Ringkasan mean, standar deviasi, min, median, dan max</p>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Variabel</th><th>Satuan</th><th class="num-col">Count</th><th class="num-col">Missing</th>
                <th class="num-col">Mean</th><th class="num-col">Std</th><th class="num-col">Min</th><th class="num-col">Median</th><th class="num-col">Max</th>
              </tr>
            </thead>
            <tbody>${statsRows || `<tr><td colspan="9" class="text-muted">Tidak ada kolom numerik.</td></tr>`}</tbody>
          </table>
        </div>
      </section>
    </div>

    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Pratinjau Data (50 Baris Pertama)</h2>
          <p class="card-sub">Total kolom: ${summary.columns.length}</p>
        </div>
      </div>
      <div class="table-wrap" style="max-height:380px;overflow-y:auto;">
        <table>
          <thead><tr>${previewHeaders}</tr></thead>
          <tbody>${previewBody}</tbody>
        </table>
      </div>
    </section>
  `;

  // Event handler drag & drop + upload
  const dropzone = container.querySelector("#datasetDropzone");
  const fileInput = container.querySelector("#datasetFileInput");
  const uploadBtn = container.querySelector("#uploadDatasetBtn");
  const fileLabel = container.querySelector("#selectedFileName");
  const targetInput = container.querySelector("#targetColInput");
  let selectedFile = null;

  const pickFile = (file) => {
    selectedFile = file;
    fileLabel.textContent = file ? `Dipilih: ${file.name} (${(file.size / 1024).toFixed(1)} KB)` : "Belum ada file dipilih.";
    uploadBtn.disabled = !file;
  };

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => pickFile(fileInput.files[0] || null));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) pickFile(e.dataTransfer.files[0]);
  });

  uploadBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    uploadBtn.disabled = true;
    uploadBtn.innerHTML = `<span class="spinner"></span> Mengunggah...`;
    try {
      const resp = await api.uploadDataset(selectedFile, targetInput.value.trim());
      ctx.toast(resp.message, "success");
      await ctx.reloadCurrentPage();
    } catch (err) {
      ctx.toast(err.message, "error");
      uploadBtn.disabled = false;
      uploadBtn.textContent = "Unggah & Validasi";
    }
  });

  container.querySelectorAll("[data-activate]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const resp = await api.activateDataset(btn.getAttribute("data-activate"));
        ctx.toast(resp.message, "success");
        await ctx.reloadCurrentPage();
      } catch (err) {
        ctx.toast(err.message, "error");
      }
    });
  });

  bindTooltips(container);
}
