import { api } from "../api.js";

function esc(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function fmtSize(bytes) {
  if (bytes === null || bytes === undefined) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function renderTree(nodes, depth = 0, expandedSet, activePath) {
  return nodes
    .map((node) => {
      const padLeft = 8 + depth * 16;
      if (node.type === "dir") {
        const isOpen = expandedSet.has(node.path);
        return `
          <div>
            <div class="tree-node" data-dir="${esc(node.path)}" style="padding-left:${padLeft}px;">
              <span class="tree-label"><span>${isOpen ? "📂" : "📁"}</span><strong>${esc(node.name)}</strong></span>
              <span class="tree-size">${(node.children || []).length} item</span>
            </div>
            ${isOpen && node.children ? renderTree(node.children, depth + 1, expandedSet, activePath) : ""}
          </div>
        `;
      }
      const ext = node.name.split(".").pop().toLowerCase();
      const icon = ext === "py" ? "🐍" : ext === "js" ? "📜" : ext === "css" ? "🎨" : ext === "html" ? "🌐" : ext === "csv" ? "📊" : ext === "md" ? "📘" : "📄";
      return `
        <div class="tree-node ${activePath === node.path ? "active" : ""}" data-file="${esc(node.path)}" style="padding-left:${padLeft}px;">
          <span class="tree-label"><span>${icon}</span><span>${esc(node.name)}</span></span>
          <span class="tree-size">${fmtSize(node.size_bytes)}</span>
        </div>
      `;
    })
    .join("");
}

export async function renderExplorerPage(container, ctx) {
  const data = await api.getExplorerTree();
  const expanded = new Set(["backend", "backend/services", "frontend", "frontend/js", "frontend/js/pages", "data", "models", "notebooks", "tests"]);
  let activePath = "README.md";

  container.innerHTML = `
    <div class="notice notice-blue">
      <div>
        <strong>Struktur Proyek (Read-Only):</strong> Lokasi disk <code>${esc(data.root_path)}</code>.
        Klik folder untuk membuka/menutup, atau klik file teks untuk melihat isinya langsung.
      </div>
    </div>

    <div class="grid grid-explorer">
      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">📁 ${esc(data.root_name)}</h2>
            <p class="card-sub">Pohon direktori proyek</p>
          </div>
        </div>
        <div class="tree-panel" id="explorerTree"></div>
      </section>

      <section class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title" id="previewFileTitle">Pratinjau File</h2>
            <p class="card-sub font-mono" id="previewFilePath">-</p>
          </div>
          <span class="badge badge-neutral" id="previewFileSize">-</span>
        </div>
        <div id="previewFileBody">
          <div class="empty-box">Pilih file di sebelah kiri untuk melihat pratinjau isi.</div>
        </div>
      </section>
    </div>
  `;

  const treeEl = container.querySelector("#explorerTree");
  const titleEl = container.querySelector("#previewFileTitle");
  const pathEl = container.querySelector("#previewFilePath");
  const sizeEl = container.querySelector("#previewFileSize");
  const bodyEl = container.querySelector("#previewFileBody");

  async function loadPreview(relPath) {
    activePath = relPath;
    drawTree();
    bodyEl.innerHTML = `<div class="loading-box">Membaca file...</div>`;
    try {
      const f = await api.getExplorerFile(relPath);
      titleEl.textContent = f.name;
      pathEl.textContent = f.path;
      sizeEl.textContent = fmtSize(f.size_bytes);
      bodyEl.innerHTML = `
        ${f.truncated ? `<div class="notice notice-amber mb-12"><div>File dipotong pada 15.000 karakter pertama untuk performa pratinjau.</div></div>` : ""}
        <pre class="code-preview">${esc(f.content)}</pre>
      `;
    } catch (err) {
      ctx.toast(err.message, "error");
      bodyEl.innerHTML = `<div class="empty-box">${esc(err.message)}</div>`;
    }
  }

  function drawTree() {
    treeEl.innerHTML = renderTree(data.tree, 0, expanded, activePath);
    treeEl.querySelectorAll("[data-dir]").forEach((el) => {
      el.addEventListener("click", () => {
        const p = el.getAttribute("data-dir");
        if (expanded.has(p)) expanded.delete(p);
        else expanded.add(p);
        drawTree();
      });
    });
    treeEl.querySelectorAll("[data-file]").forEach((el) => {
      el.addEventListener("click", () => loadPreview(el.getAttribute("data-file")));
    });
  }

  drawTree();
  // Pratinjau README.md sebagai tampilan awal jika ada
  const hasReadme = (data.tree || []).some((n) => n.name === "README.md");
  if (hasReadme) loadPreview("README.md");
}
