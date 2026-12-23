import { api } from "./api.js";
import { renderDashboard } from "./pages/dashboard.js";
import { renderDatasetPage } from "./pages/dataset.js";
import { renderTrainingPage } from "./pages/training.js";
import { renderPredictPage } from "./pages/predict.js";
import { renderAnalysisPage } from "./pages/analysis.js";
import { renderHistoryPage } from "./pages/history.js";
import { renderExplorerPage } from "./pages/explorer.js";

const PAGES = {
  dashboard: {
    title: "Dashboard",
    subtitle: "Ringkasan statistik dataset, performa model SVM, dan analisis pengaruh variabel",
    render: renderDashboard,
  },
  dataset: {
    title: "Manajemen Dataset",
    subtitle: "Unggah dataset .csv/.xlsx, audit statistik deskriptif, dan heatmap korelasi",
    render: renderDatasetPage,
  },
  training: {
    title: "Pelatihan & Optimasi Model",
    subtitle: "Konfigurasi split data, K-Fold CV, GridSearchCV, dan perbandingan SVM",
    render: renderTrainingPage,
  },
  predict: {
    title: "Klasifikasi / Prediksi Baru",
    subtitle: "Prediksi tingkat kekuatan sambungan berdasarkan variabel proses pengelasan",
    render: renderPredictPage,
  },
  analysis: {
    title: "Analisis Pengaruh Variabel (XAI)",
    subtitle: "Interpretabilitas model SVM untuk melihat variabel paling dominan & arah pengaruhnya",
    render: renderAnalysisPage,
  },
  history: {
    title: "Riwayat Prediksi",
    subtitle: "Log seluruh prediksi beserta fitur pencarian, filter kelas, dan ekspor CSV/PDF",
    render: renderHistoryPage,
  },
  explorer: {
    title: "File Explorer Proyek",
    subtitle: "Struktur direktori dan pratinjau file aplikasi las-listrik-svm",
    render: renderExplorerPage,
  },
};

let currentPage = "dashboard";

const container = document.getElementById("pageContainer");
const pageTitle = document.getElementById("pageTitle");
const pageSubtitle = document.getElementById("pageSubtitle");
const activeDatasetChip = document.getElementById("activeDatasetChip");
const sidebarModelStatus = document.getElementById("sidebarModelStatus");
const toastContainer = document.getElementById("toastContainer");
const sidebar = document.getElementById("sidebar");

function toast(message, type = "info") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  toastContainer.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

function setActiveDatasetLabel(label) {
  activeDatasetChip.textContent = `Dataset: ${label}`;
}

function setModelStatus(model) {
  if (model) {
    sidebarModelStatus.classList.add("ready");
    sidebarModelStatus.innerHTML = `<span class="dot"></span><span>${model.tipe_model} (${(model.accuracy * 100).toFixed(1)}%)</span>`;
  } else {
    sidebarModelStatus.classList.remove("ready");
    sidebarModelStatus.innerHTML = `<span class="dot"></span><span>Model belum dilatih</span>`;
  }
}

const ctx = {
  navigate,
  reloadCurrentPage: () => navigate(currentPage),
  toast,
  setActiveDatasetLabel,
  setModelStatus,
};

async function navigate(pageKey) {
  const def = PAGES[pageKey] || PAGES.dashboard;
  currentPage = PAGES[pageKey] ? pageKey : "dashboard";

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-page") === currentPage);
  });
  sidebar.classList.remove("open");

  pageTitle.textContent = def.title;
  pageSubtitle.textContent = def.subtitle;
  container.innerHTML = `<div class="loading-box">Memuat ${def.title}...</div>`;

  try {
    await def.render(container, ctx);
  } catch (err) {
    container.innerHTML = `
      <div class="notice notice-amber">
        <div><strong>Gagal memuat halaman:</strong> ${err.message}</div>
        <button class="btn btn-secondary btn-sm" id="retryBtn">Coba Lagi</button>
      </div>
    `;
    container.querySelector("#retryBtn")?.addEventListener("click", () => navigate(currentPage));
    toast(err.message, "error");
  }
}

document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => navigate(btn.getAttribute("data-page")));
});

document.getElementById("refreshPageBtn").addEventListener("click", () => navigate(currentPage));
document.getElementById("mobileMenuBtn").addEventListener("click", () => {
  sidebar.classList.toggle("open");
});

// Sinkronisasi awal badge sidebar + buka halaman dashboard
api.getOverview()
  .then((o) => {
    if (o.active_dataset) {
      setActiveDatasetLabel(`${o.active_dataset.nama_file} (${o.active_dataset.jumlah_baris} baris)`);
    }
    setModelStatus(o.evaluation?.active_model || null);
  })
  .catch(() => {});

navigate("dashboard");
