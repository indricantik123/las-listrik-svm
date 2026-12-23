/**
 * Komponen visualisasi SVG interaktif (100% lokal / offline tanpa ketergantungan CDN).
 */

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function bindTooltips(container) {
  const tooltip = document.getElementById("chartTooltip");
  if (!tooltip || !container) return;
  container.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("mousemove", (e) => {
      tooltip.innerHTML = el.getAttribute("data-tip");
      tooltip.hidden = false;
      const offsetX = 14;
      const offsetY = 14;
      const maxX = window.innerWidth - tooltip.offsetWidth - 12;
      const maxY = window.innerHeight - tooltip.offsetHeight - 12;
      tooltip.style.left = `${Math.min(e.clientX + offsetX, maxX)}px`;
      tooltip.style.top = `${Math.min(e.clientY + offsetY, maxY)}px`;
    });
    el.addEventListener("mouseleave", () => {
      tooltip.hidden = true;
    });
  });
}

function divergingColor(val) {
  // -1 (merah) -> 0 (putih/slate muda) -> +1 (biru baja)
  const clamped = Math.max(-1, Math.min(1, val));
  if (clamped >= 0) {
    const r = Math.round(241 - (241 - 2) * clamped);
    const g = Math.round(245 - (245 - 132) * clamped);
    const b = Math.round(249 - (249 - 199) * clamped);
    return `rgb(${r},${g},${b})`;
  }
  const t = Math.abs(clamped);
  const r = Math.round(241 - (241 - 220) * t);
  const g = Math.round(245 - (245 - 38) * t);
  const b = Math.round(249 - (249 - 38) * t);
  return `rgb(${r},${g},${b})`;
}

function valueHeatColor(norm) {
  // 0 (biru rendah) -> 0.5 (ungu) -> 1 (merah/oranye tinggi)
  const t = Math.max(0, Math.min(1, norm));
  const r = Math.round(37 + (239 - 37) * t);
  const g = Math.round(99 - 31 * t);
  const b = Math.round(235 - (235 - 68) * t);
  return `rgb(${r},${g},${b})`;
}

export function renderHorizontalBarChart(items, { valueKey = "value", labelKey = "label", color = "#0284c7", suffix = "%", maxVal = null } = {}) {
  if (!items || !items.length) {
    return `<div class="empty-box">Belum ada data untuk grafik.</div>`;
  }
  const max = maxVal ?? Math.max(...items.map((d) => Number(d[valueKey]) || 0), 1);
  const rowH = 38;
  const labelW = 165;
  const chartW = 360;
  const valW = 72;
  const width = labelW + chartW + valW;
  const height = items.length * rowH + 14;

  const bars = items
    .map((d, i) => {
      const val = Number(d[valueKey]) || 0;
      const w = Math.max(2, (Math.max(val, 0) / max) * chartW);
      const y = i * rowH + 8;
      const tip = escapeHtml(d.tip || `${d[labelKey]}: ${val.toFixed(2)}${suffix}`);
      const fill = d.color || color;
      return `
        <g data-tip="${tip}" style="cursor:pointer;">
          <text x="${labelW - 10}" y="${y + 17}" text-anchor="end" font-size="12.5" fill="#334155" font-weight="600">${escapeHtml(d[labelKey])}</text>
          <rect x="${labelW}" y="${y + 2}" width="${chartW}" height="22" rx="6" fill="#e2e8f0" opacity="0.6"/>
          <rect x="${labelW}" y="${y + 2}" width="${w.toFixed(1)}" height="22" rx="6" fill="${fill}"/>
          <text x="${labelW + chartW + 8}" y="${y + 17}" font-size="12.5" fill="#0f172a" font-weight="700">${val.toFixed(1)}${escapeHtml(suffix)}</text>
        </g>
      `;
    })
    .join("");

  return `<svg viewBox="0 0 ${width} ${height}" style="width:100%;max-width:${width}px;height:auto;display:block;">${bars}</svg>`;
}

export function renderGroupedBarComparison(metricsDef, metricsOpt) {
  const groups = [
    { label: "Accuracy", def: metricsDef.accuracy * 100, opt: metricsOpt ? metricsOpt.accuracy * 100 : null },
    { label: "Precision", def: metricsDef.precision_score * 100, opt: metricsOpt ? metricsOpt.precision_score * 100 : null },
    { label: "Recall", def: metricsDef.recall_score * 100, opt: metricsOpt ? metricsOpt.recall_score * 100 : null },
    { label: "F1-Score", def: metricsDef.f1_score * 100, opt: metricsOpt ? metricsOpt.f1_score * 100 : null },
  ];

  const width = 560;
  const height = 240;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 38;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;
  const groupW = innerW / groups.length;

  const grid = [0, 25, 50, 75, 100]
    .map((tick) => {
      const y = padT + innerH - (tick / 100) * innerH;
      return `
        <line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="${tick === 0 ? "" : "3,3"}"/>
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${tick}%</text>
      `;
    })
    .join("");

  const bars = groups
    .map((g, idx) => {
      const cx = padL + idx * groupW + groupW / 2;
      const bw = metricsOpt ? 30 : 40;
      const hDef = (g.def / 100) * innerH;
      const xDef = metricsOpt ? cx - bw - 3 : cx - bw / 2;
      const yDef = padT + innerH - hDef;
      let svg = `
        <g data-tip="${escapeHtml(`${g.label} — SVM Default: ${g.def.toFixed(2)}%`)}" style="cursor:pointer;">
          <rect x="${xDef}" y="${yDef}" width="${bw}" height="${hDef}" rx="5" fill="#94a3b8"/>
          <text x="${xDef + bw / 2}" y="${yDef - 5}" text-anchor="middle" font-size="10.5" fill="#475569" font-weight="700">${g.def.toFixed(1)}</text>
        </g>
      `;
      if (metricsOpt && g.opt !== null) {
        const hOpt = (g.opt / 100) * innerH;
        const xOpt = cx + 3;
        const yOpt = padT + innerH - hOpt;
        svg += `
          <g data-tip="${escapeHtml(`${g.label} — SVM Teroptimasi: ${g.opt.toFixed(2)}%`)}" style="cursor:pointer;">
            <rect x="${xOpt}" y="${yOpt}" width="${bw}" height="${hOpt}" rx="5" fill="#0284c7"/>
            <text x="${xOpt + bw / 2}" y="${yOpt - 5}" text-anchor="middle" font-size="10.5" fill="#0369a1" font-weight="700">${g.opt.toFixed(1)}</text>
          </g>
        `;
      }
      svg += `<text x="${cx}" y="${height - 14}" text-anchor="middle" font-size="12" fill="#334155" font-weight="600">${g.label}</text>`;
      return svg;
    })
    .join("");

  return `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;max-width:${width}px;height:auto;display:block;">
      ${grid}
      ${bars}
    </svg>
    <div class="legend-row">
      <span class="legend-swatch"><span class="swatch" style="background:#94a3b8"></span>SVM Default</span>
      ${metricsOpt ? `<span class="legend-swatch"><span class="swatch" style="background:#0284c7"></span>SVM Teroptimasi</span>` : ""}
    </div>
  `;
}

export function renderCorrelationHeatmap(labels, matrix) {
  if (!labels || !labels.length) {
    return `<div class="empty-box">Tidak ada fitur numerik untuk heatmap korelasi.</div>`;
  }
  const n = labels.length;
  const cell = Math.max(46, Math.min(68, Math.floor(420 / n)));
  const labelW = 135;
  const padT = 82;
  const width = labelW + n * cell + 16;
  const height = padT + n * cell + 12;

  let content = "";
  for (let i = 0; i < n; i++) {
    const shortLabel = labels[i].replace(/_/g, " ");
    content += `<text x="${labelW - 8}" y="${padT + i * cell + cell / 2 + 4}" text-anchor="end" font-size="11.5" fill="#334155" font-weight="600">${escapeHtml(shortLabel)}</text>`;
    content += `<text x="${labelW + i * cell + cell / 2}" y="${padT - 8}" text-anchor="start" font-size="11" fill="#334155" font-weight="600" transform="rotate(-35 ${labelW + i * cell + cell / 2} ${padT - 8})">${escapeHtml(shortLabel)}</text>`;

    for (let j = 0; j < n; j++) {
      const val = Number(matrix[i][j] ?? 0);
      const bg = divergingColor(val);
      const txtColor = Math.abs(val) > 0.52 ? "#ffffff" : "#0f172a";
      const tip = escapeHtml(`<b>${labels[i]}</b> × <b>${labels[j]}</b><br>Korelasi Pearson: <b>${val.toFixed(3)}</b>`);
      content += `
        <g data-tip="${tip}" style="cursor:pointer;">
          <rect x="${labelW + j * cell}" y="${padT + i * cell}" width="${cell - 2}" height="${cell - 2}" rx="5" fill="${bg}"/>
          <text x="${labelW + j * cell + (cell - 2) / 2}" y="${padT + i * cell + (cell - 2) / 2 + 4}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${txtColor}">${val.toFixed(2)}</text>
        </g>
      `;
    }
  }

  return `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;max-width:${width}px;height:auto;display:block;">${content}</svg>
    <div class="legend-row">
      <span class="legend-swatch"><span class="swatch" style="background:${divergingColor(-1)}"></span>-1.0 (Negatif kuat)</span>
      <span class="legend-swatch"><span class="swatch" style="background:${divergingColor(0)}"></span>0.0 (Tidak berkorelasi)</span>
      <span class="legend-swatch"><span class="swatch" style="background:${divergingColor(1)}"></span>+1.0 (Positif kuat)</span>
    </div>
  `;
}

export function renderConfusionMatrix(cm, title = "Confusion Matrix") {
  if (!cm || !cm.labels || !cm.matrix) {
    return `<div class="empty-box">Confusion matrix belum tersedia.</div>`;
  }
  const labels = cm.labels;
  const mat = cm.matrix;
  const n = labels.length;
  const maxVal = Math.max(...mat.flat(), 1);
  const cell = 64;
  const labelW = 92;
  const padT = 46;
  const width = labelW + n * cell + 20;
  const height = padT + n * cell + 26;

  let body = `<text x="${labelW + (n * cell) / 2}" y="14" text-anchor="middle" font-size="12" fill="#475569" font-weight="700">Prediksi Model</text>`;
  body += `<text x="14" y="${padT + (n * cell) / 2}" text-anchor="middle" font-size="12" fill="#475569" font-weight="700" transform="rotate(-90 14 ${padT + (n * cell) / 2})">Aktual</text>`;

  for (let j = 0; j < n; j++) {
    body += `<text x="${labelW + j * cell + cell / 2}" y="${padT - 8}" text-anchor="middle" font-size="11.5" fill="#0f172a" font-weight="600">${escapeHtml(labels[j])}</text>`;
  }

  for (let i = 0; i < n; i++) {
    body += `<text x="${labelW - 8}" y="${padT + i * cell + cell / 2 + 4}" text-anchor="end" font-size="11.5" fill="#0f172a" font-weight="600">${escapeHtml(labels[i])}</text>`;
    for (let j = 0; j < n; j++) {
      const val = mat[i][j];
      const ratio = val / maxVal;
      const isDiag = i === j;
      const bg = isDiag
        ? `rgba(2, 132, 199, ${0.18 + ratio * 0.77})`
        : val > 0
          ? `rgba(245, 158, 11, ${0.18 + ratio * 0.65})`
          : "#f1f5f9";
      const txt = isDiag && ratio > 0.45 ? "#ffffff" : "#0f172a";
      const tip = escapeHtml(`<b>${title}</b><br>Aktual: <b>${labels[i]}</b><br>Prediksi: <b>${labels[j]}</b><br>Jumlah sampel: <b>${val}</b>`);
      body += `
        <g data-tip="${tip}" style="cursor:pointer;">
          <rect x="${labelW + j * cell}" y="${padT + i * cell}" width="${cell - 4}" height="${cell - 4}" rx="8" fill="${bg}"/>
          <text x="${labelW + j * cell + (cell - 4) / 2}" y="${padT + i * cell + (cell - 4) / 2 + 6}" text-anchor="middle" font-size="17" font-weight="800" fill="${txt}">${val}</text>
        </g>
      `;
    }
  }
  return `<svg viewBox="0 0 ${width} ${height}" style="width:100%;max-width:${width}px;height:auto;display:block;margin:0 auto;">${body}</svg>`;
}

export function renderBeeswarmPlot(features, points) {
  if (!features || !features.length || !points || !points.length) {
    return `<div class="empty-box">Data distribusi pengaruh variabel belum tersedia.</div>`;
  }
  const order = features.map((f) => f.feature);
  const labelMap = Object.fromEntries(features.map((f) => [f.feature, f.label]));
  const maxAbs = Math.max(...points.map((p) => Math.abs(p.impact)), 0.05);
  const bound = Math.ceil(maxAbs * 100) / 100;

  const rowH = 44;
  const labelW = 165;
  const plotW = 420;
  const padR = 24;
  const padT = 18;
  const padB = 34;
  const width = labelW + plotW + padR;
  const height = padT + order.length * rowH + padB;
  const zeroX = labelW + plotW / 2;

  const xScale = (val) => labelW + ((val + bound) / (2 * bound)) * plotW;

  let svg = `
    <line x1="${zeroX}" y1="${padT - 6}" x2="${zeroX}" y2="${height - padB}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,3"/>
    <text x="${xScale(-bound)}" y="${height - 10}" font-size="11" fill="#64748b" text-anchor="start">-${bound.toFixed(2)} (Menurunkan)</text>
    <text x="${zeroX}" y="${height - 10}" font-size="11" fill="#334155" text-anchor="middle" font-weight="600">0</text>
    <text x="${xScale(bound)}" y="${height - 10}" font-size="11" fill="#64748b" text-anchor="end">+${bound.toFixed(2)} (Menaikkan)</text>
  `;

  order.forEach((feat, rowIdx) => {
    const cyBase = padT + rowIdx * rowH + rowH / 2;
    svg += `<line x1="${labelW}" y1="${cyBase}" x2="${labelW + plotW}" y2="${cyBase}" stroke="#f1f5f9" stroke-width="1"/>`;
    svg += `<text x="${labelW - 10}" y="${cyBase + 4}" text-anchor="end" font-size="12.5" fill="#334155" font-weight="600">${escapeHtml(labelMap[feat] || feat)}</text>`;

    const pts = points.filter((p) => p.feature === feat);
    pts.forEach((p, idx) => {
      // Jitter vertikal deterministik agar titik tersebar rapi menyerupai beeswarm
      const jitter = (Math.sin(idx * 12.9898 + rowIdx * 78.233) * 0.5) * 20;
      const cx = xScale(p.impact);
      const cy = cyBase + jitter;
      const col = valueHeatColor(p.feature_value_norm);
      const tip = escapeHtml(
        `<b>${labelMap[feat] || feat}</b><br>Nilai fitur: <b>${p.feature_value_raw}</b><br>Dampak pada skor kekuatan: <b>${p.impact >= 0 ? "+" : ""}${p.impact.toFixed(3)}</b>`
      );
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.6" fill="${col}" fill-opacity="0.82" stroke="#fff" stroke-width="0.7" data-tip="${tip}" style="cursor:pointer;"/>`;
    });
  });

  return `
    <svg viewBox="0 0 ${width} ${height}" style="width:100%;max-width:${width}px;height:auto;display:block;">${svg}</svg>
    <div class="legend-row">
      <span class="legend-swatch"><span class="swatch" style="background:${valueHeatColor(0)}"></span>Nilai fitur rendah</span>
      <span class="legend-swatch"><span class="swatch" style="background:${valueHeatColor(0.5)}"></span>Nilai fitur sedang</span>
      <span class="legend-swatch"><span class="swatch" style="background:${valueHeatColor(1)}"></span>Nilai fitur tinggi</span>
    </div>
  `;
}

export function renderClassDistributionChart(dist) {
  const entries = Object.entries(dist || {});
  if (!entries.length) {
    return `<div class="empty-box">Distribusi kelas belum tersedia.</div>`;
  }
  const colorMap = {
    Rendah: "#ef4444",
    Sedang: "#f59e0b",
    Tinggi: "#10b981",
    "Tidak Layak": "#ef4444",
    "Perlu Perbaikan": "#f59e0b",
    Layak: "#10b981",
  };
  const total = entries.reduce((acc, [, v]) => acc + Number(v), 0) || 1;
  const items = entries.map(([k, v]) => ({
    label: k,
    value: (Number(v) / total) * 100,
    color: colorMap[k] || "#0284c7",
    tip: `${k}: <b>${v}</b> sampel (${((Number(v) / total) * 100).toFixed(1)}%)`,
  }));
  return renderHorizontalBarChart(items, { valueKey: "value", labelKey: "label", suffix: "%", maxVal: 100 });
}
