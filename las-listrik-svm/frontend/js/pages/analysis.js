import { api } from "../api.js";
import { bindTooltips, renderBeeswarmPlot, renderHorizontalBarChart } from "../charts.js";

function esc(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

export async function renderAnalysisPage(container, ctx) {
  const data = await api.getFeatureImportance(false);

  const barItems = data.features.map((f, i) => ({
    label: f.label,
    value: f.importance_pct,
    color: i === 0 ? "#f59e0b" : i === 1 ? "#0284c7" : "#64748b",
    tip: `<b>${f.label}</b><br>Kontribusi relatif: <b>${f.importance_pct.toFixed(2)}%</b><br>Skor Permutation: <b>${f.importance_mean.toFixed(4)} ± ${f.importance_std.toFixed(4)}</b>`,
  }));

  const tableRows = data.features
    .map((f, idx) => {
      const dirBadge = f.direction === "Positif"
        ? "badge-success"
        : f.direction === "Negatif"
          ? "badge-danger"
          : "badge-warning";
      return `
        <tr>
          <td><strong>#${idx + 1}</strong></td>
          <td><strong>${esc(f.label)}</strong><div class="text-sm text-muted font-mono">${esc(f.feature)}</div></td>
          <td class="num-col">${f.importance_mean.toFixed(4)} <span class="text-sm text-muted">±${f.importance_std.toFixed(3)}</span></td>
          <td class="num-col"><strong>${f.importance_pct.toFixed(1)}%</strong></td>
          <td class="num-col">${f.mean_abs_impact.toFixed(4)}</td>
          <td><span class="badge ${dirBadge}">${esc(f.direction)}</span></td>
          <td class="text-sm text-muted">${esc(f.direction_note)}</td>
        </tr>
      `;
    })
    .join("");

  container.innerHTML = `
    <div class="notice notice-green">
      <div>
        <strong>Temuan Utama:</strong> ${esc(data.insight_summary)}
        <div class="text-sm" style="margin-top:4px;opacity:0.9;">Metode aktif: <strong>${esc(data.method)}</strong> · Model: <code>${esc(data.model_type)}</code> (kernel=${esc(data.kernel)})</div>
      </div>
      <button class="btn btn-secondary btn-sm" id="recomputeXaiBtn">↻ Hitung Ulang</button>
    </div>

    <div class="grid grid-2">
      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Peringkat Pengaruh Variabel (Bar Chart)</h2>
            <p class="card-sub">Kontribusi relatif tiap parameter pengelasan berdasarkan F1-Score</p>
          </div>
        </div>
        <div class="chart-box">
          ${renderHorizontalBarChart(barItems, { suffix: "%" })}
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Sebaran Dampak Variabel (Beeswarm Plot)</h2>
            <p class="card-sub">Setiap titik menunjukkan satu spesimen uji (kiri: menurunkan, kanan: menaikkan skor)</p>
          </div>
        </div>
        <div class="chart-box">
          ${renderBeeswarmPlot(data.features, data.beeswarm)}
        </div>
      </section>
    </div>

    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Tabel Interpretasi Pengaruh Variabel</h2>
          <p class="card-sub">Membuka sifat <em>black-box</em> model SVM agar mudah dianalisis oleh teknisi & penguji TA</p>
        </div>
        ${!data.shap_available ? `<span class="badge badge-info">Mode Ringan (Tanpa paket C++ SHAP)</span>` : `<span class="badge badge-success">SHAP Aktif</span>`}
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Rank</th>
              <th>Variabel Pengelasan</th>
              <th class="num-col">Permutation Score</th>
              <th class="num-col">Bobot (%)</th>
              <th class="num-col">Mean |Impact|</th>
              <th>Arah Pengaruh</th>
              <th>Interpretasi</th>
            </tr>
          </thead>
          <tbody>${tableRows}</tbody>
        </table>
      </div>
    </section>
  `;

  container.querySelector("#recomputeXaiBtn")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = "Menghitung...";
    try {
      await api.getFeatureImportance(true);
      ctx.toast("Analisis pengaruh variabel diperbarui.", "success");
      await ctx.reloadCurrentPage();
    } catch (err) {
      ctx.toast(err.message, "error");
      btn.disabled = false;
      btn.textContent = "↻ Hitung Ulang";
    }
  });

  bindTooltips(container);
}
