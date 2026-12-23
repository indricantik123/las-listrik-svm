import { api } from "../api.js";

function esc(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function classBadge(cls) {
  const c = String(cls || "").toLowerCase();
  if (c.includes("tinggi") || (c.includes("layak") && !c.includes("tidak"))) return "badge-success";
  if (c.includes("sedang") || c.includes("perlu")) return "badge-warning";
  return "badge-danger";
}

export async function renderHistoryPage(container) {
  let currentSearch = "";
  let currentClass = "Semua";

  container.innerHTML = `
    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Riwayat Prediksi Kekuatan Sambungan</h2>
          <p class="card-sub">Catatan lengkap seluruh klasifikasi yang telah dilakukan beserta opsi ekspor</p>
        </div>
        <div class="flex gap-8 flex-wrap">
          <a class="btn btn-secondary btn-sm" href="/api/predictions/export/csv" download>↓ Ekspor CSV</a>
          <a class="btn btn-primary btn-sm" href="/api/predictions/export/pdf" download>↓ Ekspor PDF</a>
        </div>
      </div>

      <div class="flex gap-12 flex-wrap mb-12">
        <input type="search" id="historySearch" placeholder="Cari parameter, kelas, atau rekomendasi..." style="max-width:340px;" />
        <select id="historyClassFilter" style="max-width:190px;">
          <option value="Semua">Semua Kelas</option>
          <option value="Tinggi">Tinggi</option>
          <option value="Sedang">Sedang</option>
          <option value="Rendah">Rendah</option>
        </select>
        <span class="text-sm text-muted" style="align-self:center;" id="historyCount">-</span>
      </div>

      <div id="historyTableWrap">
        <div class="loading-box">Memuat riwayat prediksi...</div>
      </div>
    </section>
  `;

  const wrap = container.querySelector("#historyTableWrap");
  const countEl = container.querySelector("#historyCount");
  const searchEl = container.querySelector("#historySearch");
  const filterEl = container.querySelector("#historyClassFilter");

  async function loadRows() {
    const resp = await api.getHistory({
      search: currentSearch,
      predictedClass: currentClass,
      limit: 200,
    });
    countEl.textContent = `Menampilkan ${resp.total} catatan`;
    if (!resp.items.length) {
      wrap.innerHTML = `<div class="empty-box">Belum ada riwayat prediksi yang sesuai filter.</div>`;
      return;
    }
    const rows = resp.items
      .map((r) => {
        const paramChips = Object.entries(r.input_parameters || {})
          .map(([k, v]) => `<span class="badge badge-neutral">${esc(k.replace(/_/g, " "))}: <strong>${esc(v)}</strong></span>`)
          .join(" ");
        return `
          <tr>
            <td class="num-col">#${r.id}</td>
            <td class="text-sm" style="white-space:nowrap;">${esc(r.created_at)}</td>
            <td><span class="badge badge-info">${esc(r.model_type)}</span><div class="text-sm text-muted">${esc(r.kernel)}</div></td>
            <td><div class="flex flex-wrap gap-8">${paramChips}</div></td>
            <td><span class="badge ${classBadge(r.predicted_class)}">${esc(r.predicted_class)}</span></td>
            <td class="num-col"><strong>${(r.confidence_score * 100).toFixed(1)}%</strong></td>
            <td class="text-sm text-muted" style="min-width:220px;">${esc(r.rekomendasi)}</td>
          </tr>
        `;
      })
      .join("");
    wrap.innerHTML = `
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="num-col">ID</th>
              <th>Waktu</th>
              <th>Model</th>
              <th>Parameter Pengelasan</th>
              <th>Kelas</th>
              <th class="num-col">Keyakinan</th>
              <th>Rekomendasi</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    `;
  }

  let debounceTimer = null;
  searchEl.addEventListener("input", () => {
    currentSearch = searchEl.value.trim();
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(loadRows, 220);
  });
  filterEl.addEventListener("change", () => {
    currentClass = filterEl.value;
    loadRows();
  });

  await loadRows();
}
