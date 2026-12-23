import { api } from "../api.js";

function esc(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function classTone(cls) {
  const c = String(cls || "").toLowerCase();
  if (c.includes("tinggi") || (c.includes("layak") && !c.includes("tidak"))) return "tinggi";
  if (c.includes("sedang") || c.includes("perlu")) return "sedang";
  return "rendah";
}

function probColor(cls) {
  const tone = classTone(cls);
  if (tone === "tinggi") return "#10b981";
  if (tone === "sedang") return "#f59e0b";
  return "#ef4444";
}

export async function renderPredictPage(container, ctx) {
  const [summary, evalData] = await Promise.all([
    api.getDatasetSummary(null, 5),
    api.getModelEvaluation(),
  ]);
  const schema = summary.feature_schema || [];
  const activeModel = evalData.active_model;
  ctx.setModelStatus(activeModel);

  const fieldsHtml = schema
    .map((f) => {
      if (f.type === "category") {
        const opts = (f.options || [])
          .map((o) => `<option value="${esc(o)}" ${o === f.default ? "selected" : ""}>${esc(o)}</option>`)
          .join("");
        return `
          <div class="form-group">
            <label for="inp_${esc(f.name)}">${esc(f.label)}</label>
            <select id="inp_${esc(f.name)}" name="${esc(f.name)}" required>${opts}</select>
            <span class="form-hint">Variabel kategorikal</span>
          </div>
        `;
      }
      return `
        <div class="form-group">
          <label for="inp_${esc(f.name)}">${esc(f.label)} ${f.unit ? `(${esc(f.unit)})` : ""}</label>
          <input
            type="number"
            id="inp_${esc(f.name)}"
            name="${esc(f.name)}"
            value="${f.default ?? 0}"
            step="${f.step ?? 0.1}"
            required
          />
          <span class="form-hint">Rentang data latih: ${f.min ?? "-"} – ${f.max ?? "-"} ${esc(f.unit || "")}</span>
        </div>
      `;
    })
    .join("");

  const hasStandardPreset = schema.some((f) => f.name === "arus_listrik") && schema.some((f) => f.name === "tegangan");

  container.innerHTML = `
    ${!activeModel ? `
      <div class="notice notice-amber">
        <div><strong>Perhatian:</strong> Belum ada model SVM terlatih. Jalankan pelatihan terlebih dahulu agar prediksi dapat dilakukan.</div>
        <button class="btn btn-primary btn-sm" data-go="training">Ke Pelatihan Model</button>
      </div>
    ` : ""}

    <div class="grid grid-2">
      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Input Parameter Pengelasan</h2>
            <p class="card-sub">
              ${activeModel ? `Model aktif: <strong>${esc(activeModel.tipe_model)}</strong> (kernel=${esc(activeModel.kernel)}, akurasi=${(activeModel.accuracy * 100).toFixed(1)}%)` : "Form mengikuti fitur dataset aktif"}
            </p>
          </div>
          <span class="badge badge-info" id="heatInputBadge">Heat Input: -</span>
        </div>

        ${hasStandardPreset ? `
          <div class="flex flex-wrap gap-8 mb-12">
            <span class="text-sm text-muted" style="align-self:center;">Skenario cepat:</span>
            <button type="button" class="btn btn-secondary btn-sm" data-preset="optimal">Optimal (E7018)</button>
            <button type="button" class="btn btn-secondary btn-sm" data-preset="low">Arus Rendah</button>
            <button type="button" class="btn btn-secondary btn-sm" data-preset="overheat">Overheating</button>
          </div>
        ` : ""}

        <form id="predictForm">
          <div class="form-grid">${fieldsHtml}</div>
          <div class="mt-16 flex gap-12">
            <button type="submit" class="btn btn-primary" style="flex:1;" id="predictBtn" ${!activeModel ? "disabled" : ""}>
              ⚡ Klasifikasikan Kekuatan Sambungan
            </button>
            <button type="reset" class="btn btn-secondary">Reset</button>
          </div>
        </form>
      </section>

      <section class="card" id="resultCard">
        <div class="card-header">
          <div>
            <h2 class="card-title">Hasil Klasifikasi & Rekomendasi</h2>
            <p class="card-sub">Setiap prediksi otomatis tersimpan ke tabel <code>prediction_logs</code></p>
          </div>
        </div>
        <div id="predictResultBody">
          <div class="empty-box">
            Masukkan parameter pengelasan di sebelah kiri lalu tekan <strong>Klasifikasikan Kekuatan Sambungan</strong> untuk melihat kelas prediksi, probabilitas, dan rekomendasi teknis.
          </div>
        </div>
      </section>
    </div>
  `;

  container.querySelectorAll("[data-go]").forEach((b) => {
    b.addEventListener("click", () => ctx.navigate(b.getAttribute("data-go")));
  });

  const form = container.querySelector("#predictForm");
  const heatBadge = container.querySelector("#heatInputBadge");
  const updateHeatInput = () => {
    const i = parseFloat(form.elements["arus_listrik"]?.value);
    const v = parseFloat(form.elements["tegangan"]?.value);
    const s = parseFloat(form.elements["kecepatan_pengelasan"]?.value);
    if (!Number.isNaN(i) && !Number.isNaN(v) && !Number.isNaN(s) && s > 0) {
      const q = (0.8 * v * i) / (s * 1000.0);
      heatBadge.textContent = `Heat Input: ${q.toFixed(2)} kJ/mm`;
    } else {
      heatBadge.textContent = "Heat Input: -";
    }
  };
  form.addEventListener("input", updateHeatInput);
  updateHeatInput();

  const presets = {
    optimal: { arus_listrik: 118, tegangan: 25.5, kecepatan_pengelasan: 2.8, jenis_elektroda: "E7018", ketebalan_plat: 6.0, sudut_pengelasan: 75 },
    low: { arus_listrik: 72, tegangan: 19.0, kecepatan_pengelasan: 5.5, jenis_elektroda: "E6013", ketebalan_plat: 8.5, sudut_pengelasan: 48 },
    overheat: { arus_listrik: 175, tegangan: 30.5, kecepatan_pengelasan: 1.9, jenis_elektroda: "E6013", ketebalan_plat: 4.0, sudut_pengelasan: 52 },
  };
  container.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.getAttribute("data-preset")];
      Object.entries(p).forEach(([k, val]) => {
        if (form.elements[k]) form.elements[k].value = val;
      });
      updateHeatInput();
    });
  });

  const btn = container.querySelector("#predictBtn");
  const resultBody = container.querySelector("#predictResultBody");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const params = {};
    schema.forEach((f) => {
      const el = form.elements[f.name];
      if (el) params[f.name] = f.type === "number" ? Number(el.value) : el.value;
    });

    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> Memprediksi...`;
    try {
      const res = await api.predict(params);
      const tone = classTone(res.predicted_class);
      const probRows = Object.entries(res.probabilities || {})
        .sort((a, b) => b[1] - a[1])
        .map(
          ([cls, p]) => `
          <div class="prob-bar-row">
            <div class="prob-bar-head"><span>${esc(cls)}</span><span>${(p * 100).toFixed(1)}%</span></div>
            <div class="prob-track"><div class="prob-fill" style="width:${(p * 100).toFixed(1)}%;background:${probColor(cls)};"></div></div>
          </div>`
        )
        .join("");

      resultBody.innerHTML = `
        <div class="result-hero ${tone}">
          <div class="text-sm text-muted" style="font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Estimasi Tingkat Kekuatan</div>
          <div class="result-class">${esc(res.predicted_class)}</div>
          <div class="result-conf">Tingkat Keyakinan (Confidence): ${(res.confidence_score * 100).toFixed(1)}%</div>
          ${res.heat_input_kj_mm !== null ? `<div class="mt-12"><span class="badge badge-info">Heat Input: ${res.heat_input_kj_mm.toFixed(2)} kJ/mm</span></div>` : ""}
        </div>

        <div class="mt-16">
          <div class="card-title mb-12" style="font-size:13.5px;">Distribusi Probabilitas Kelas</div>
          ${probRows}
        </div>

        <div class="notice notice-blue mt-16">
          <div>
            <strong>Rekomendasi Teknis:</strong><br>${esc(res.rekomendasi)}
          </div>
        </div>

        <div class="flex flex-between mt-12 text-sm text-muted">
          <span>Tersimpan sebagai log #${res.prediction_id} · ${esc(res.created_at)}</span>
          <button class="btn btn-secondary btn-sm" id="gotoHistoryBtn">Lihat Riwayat →</button>
        </div>
      `;
      resultBody.querySelector("#gotoHistoryBtn")?.addEventListener("click", () => ctx.navigate("history"));
      ctx.toast(`Prediksi berhasil: ${res.predicted_class} (${(res.confidence_score * 100).toFixed(1)}%)`, "success");
    } catch (err) {
      ctx.toast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "⚡ Klasifikasikan Kekuatan Sambungan";
    }
  });
}
