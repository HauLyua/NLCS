/**
 * DL-RootAnatomy Frontend
 */
document.addEventListener('DOMContentLoaded', () => {
  const $ = (id) => document.getElementById(id);

  const fileInput = $('fileInput');
  const uploadPrompt = $('uploadPrompt');
  const btnChoose = $('btnChoose');
  const btnChangeFile = $('btnChangeFile');
  const previewWrapper = $('previewWrapper');
  const previewImage = $('previewImage');
  const fileName = $('fileName');
  const fileSize = $('fileSize');
  const validationError = $('validationError');
  const sampleSection = $('sampleSection');
  const sampleChips = $('sampleChips');
  const btnSubmit = $('btnSubmit');
  const btnReset = $('btnReset');
  const statusProcessing = $('statusProcessing');
  const statusError = $('statusError');
  const systemError = $('systemError');
  const resultsEmpty = $('resultsEmpty');
  const resultsContent = $('resultsContent');
  const resultImageMeta = $('resultImageMeta');
  const detectionSummary = $('detectionSummary');
  const detectionsCountMeta = $('detectionsCountMeta');
  const outputAnnotatedImg = $('outputAnnotatedImg');
  const btnDownloadImage = $('btnDownloadImage');
  const tbody = $('detectionsTableBody');

  const VALID_EXTENSIONS = ['jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff'];
  const MAX_SIZE = 32 * 1024 * 1024;
  const MAX_SAMPLES = 4;
  const LABELS = {
    root: 'Rễ (Root)',
    stele: 'Trung trụ (Stele)',
    lm: 'Mạch gỗ muộn (LM)',
  };

  let currentFile = null;
  let latestResult = null;
  let modelReady = true;

  const show = (el, on, display = 'block') => {
    if (el) el.style.display = on ? display : 'none';
  };

  function showError(el, msg) {
    if (!el) return;
    el.textContent = msg;
    show(el, true);
  }

  function clearActiveSamples() {
    sampleChips.querySelectorAll('.sample-item.active').forEach((btn) => {
      btn.classList.remove('active');
    });
  }

  // ---------- Kiểm tra hệ thống ----------
  async function checkSystem() {
    try {
      const res = await fetch('/api/health');
      const data = await res.json();
      if (!data.model_loaded) {
        modelReady = false;
        showError(
          systemError,
          'Chưa nạp được mô hình học sâu. Vui lòng kiểm tra các tệp trọng số trong thư mục model.'
        );
      }
    } catch (_) {
      modelReady = false;
      showError(
        systemError,
        'Không thể kết nối đến máy chủ backend. Hãy khởi chạy server.py (cổng 5000).'
      );
    }
    updateSubmit();
  }

  // ---------- Ảnh mẫu ----------
  async function loadSamples() {
    try {
      const res = await fetch('/api/samples', { cache: 'no-store' });
      const data = await res.json();
      const samples = (data.samples || []).slice(0, MAX_SAMPLES);
      if (!samples.length) return;

      samples.forEach((s) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'sample-item';

        const cleanTitle = s.title
          ? s.title.replace(/\s*\(.*?\)\s*/g, '').trim()
          : `Mẫu ${s.id || s.filename}`;

        const subText = s.subtitle || s.filename;

        btn.innerHTML = `
          <img class="sample-thumb" src="${s.url}" alt="${s.filename}" loading="lazy" />
          <span class="sample-text">
            <span class="sample-name">${cleanTitle}</span>
            <span class="sample-sub">${subText}</span>
          </span>
        `;

        btn.addEventListener('click', async () => {
          try {
            const resp = await fetch(s.url);
            if (!resp.ok) throw new Error('Load error');
            const blob = await resp.blob();
            clearActiveSamples();
            btn.classList.add('active');
            handleFile(new File([blob], s.filename, { type: blob.type || 'image/jpeg' }), true);
          } catch (_) {
            showError(validationError, 'Không thể tải tệp ảnh mẫu từ máy chủ.');
          }
        });

        sampleChips.appendChild(btn);
      });

      show(sampleSection, true);
    } catch (_) {
      /* Ảnh mẫu là tùy chọn */
    }
  }

  // ---------- Chọn ảnh & kéo thả ----------
  btnChoose.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  if (btnChangeFile) {
    btnChangeFile.addEventListener('click', () => fileInput.click());
  }

  if (uploadPrompt) {
    uploadPrompt.addEventListener('click', () => fileInput.click());

    uploadPrompt.addEventListener('dragover', (e) => {
      e.preventDefault();
      uploadPrompt.classList.add('drag-over');
    });

    uploadPrompt.addEventListener('dragleave', () => {
      uploadPrompt.classList.remove('drag-over');
    });

    uploadPrompt.addEventListener('drop', (e) => {
      e.preventDefault();
      uploadPrompt.classList.remove('drag-over');
      if (e.dataTransfer && e.dataTransfer.files.length) {
        clearActiveSamples();
        handleFile(e.dataTransfer.files[0]);
      }
    });
  }

  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
      clearActiveSamples();
      handleFile(e.target.files[0]);
    }
  });

  function validate(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    if (!VALID_EXTENSIONS.includes(ext) || (file.type && !file.type.startsWith('image/'))) {
      return `Tệp "${file.name}" không đúng định dạng ảnh được hỗ trợ (.jpg, .png, .bmp, .tif).`;
    }
    if (file.size > MAX_SIZE) {
      return 'Dung lượng tệp vượt quá giới hạn 32 MB.';
    }
    return null;
  }

  function handleFile(file, keepSampleHighlight = false) {
    if (!keepSampleHighlight) clearActiveSamples();
    const err = validate(file);
    show(statusError, false);

    if (err) {
      showError(validationError, err);
      clearSelection(false);
      return;
    }

    show(validationError, false);
    currentFile = file;
    latestResult = null;
    show(resultsContent, false);
    show(btnDownloadImage, false);
    show(resultsEmpty, true, 'block');
    fileName.textContent = file.name;
    fileSize.textContent = formatBytes(file.size);

    const reader = new FileReader();
    reader.onload = (e) => {
      previewImage.src = e.target.result;
      show(uploadPrompt, false);
      show(previewWrapper, true, 'block');
      show(btnReset, true, 'inline-flex');
      updateSubmit();
    };
    reader.readAsDataURL(file);
  }

  function clearSelection(clearError = true) {
    currentFile = null;
    fileInput.value = '';
    previewImage.src = '';
    clearActiveSamples();
    show(previewWrapper, false);
    show(uploadPrompt, true, 'block');
    if (clearError) show(validationError, false);
    updateSubmit();
  }

  function updateSubmit() {
    btnSubmit.disabled = !currentFile || !modelReady;
  }

  // ---------- Phân tích ----------
  btnSubmit.addEventListener('click', async () => {
    if (!currentFile) return;
    btnSubmit.disabled = true;
    show(statusError, false);
    show(statusProcessing, true, 'flex');

    const formData = new FormData();
    formData.append('file', currentFile);

    try {
      const response = await fetch('/api/predict', { method: 'POST', body: formData });
      let result;
      try {
        result = await response.json();
      } catch (_) {
        result = {};
      }
      if (!response.ok || !result.success) {
        throw new Error(result.error || `Máy chủ trả về mã lỗi HTTP ${response.status}.`);
      }
      latestResult = result;
      displayResults(result);
    } catch (err) {
      const msg = /Failed to fetch|NetworkError/.test(err.message)
        ? 'Không thể kết nối đến máy chủ backend. Hãy chạy server.py (cổng 5000).'
        : err.message;
      showError(statusError, msg);
    } finally {
      show(statusProcessing, false);
      updateSubmit();
    }
  });

  btnReset.addEventListener('click', () => {
    clearSelection(true);
    latestResult = null;
    show(statusError, false);
    show(resultsEmpty, true, 'block');
    show(resultsContent, false);
    show(btnDownloadImage, false);
    show(btnReset, false);
  });

  // ---------- Hiển thị kết quả ----------
  function displayResults(data) {
    show(resultsEmpty, false);
    show(resultsContent, true, 'flex');
    show(btnDownloadImage, true, 'inline-flex');
    outputAnnotatedImg.src = data.annotated_image;

    const m = data.measurements || {};
    const dets = data.detections || [];

    if (resultImageMeta) {
      const parts = [];
      if (data.filename) parts.push(`Tệp: ${data.filename}`);
      if (m.image_width && m.image_height) {
        parts.push(`Kích thước gốc: ${m.image_width} \u00D7 ${m.image_height} px`);
      }
      resultImageMeta.textContent = parts.join(' \u00B7 ');
    }

    const counts = { root: 0, stele: 0, lm: 0 };
    dets.forEach((d) => {
      if (counts[d.class] !== undefined) counts[d.class] += 1;
    });

    if (detectionSummary) {
      detectionSummary.textContent =
        `Phát hiện: ${counts.root} rễ, ${counts.stele} trung trụ, ${counts.lm} mạch gỗ muộn`;
    }

    if (detectionsCountMeta) {
      detectionsCountMeta.textContent = `Tổng cộng ${dets.length} vùng nhận diện`;
    }

    const px = (v) => (v > 0 ? `${Number(v).toLocaleString('vi-VN')} px` : 'Không phát hiện');
    const px2 = (v) => (v > 0 ? `${Math.round(Number(v)).toLocaleString('vi-VN')} px\u00B2` : 'Không phát hiện');

    const bestAreaOf = (cls) => {
      const list = dets.filter((d) => d.class === cls).sort((a, b) => b.score - a.score);
      if (!list.length) return 0;
      const b = list[0].bbox;
      return Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
    };

    const rootArea = m.root_area_px2 !== undefined ? m.root_area_px2 : bestAreaOf('root');
    const steleArea = m.stele_area_px2 !== undefined ? m.stele_area_px2 : bestAreaOf('stele');
    const areaRatio =
      m.stele_root_area_ratio_pct !== undefined
        ? m.stele_root_area_ratio_pct
        : rootArea > 0
          ? (steleArea / rootArea) * 100
          : 0;

    $('valRootArea').textContent = px2(rootArea);
    $('valSteleArea').textContent = px2(steleArea);
    $('valAreaRatio').textContent =
      areaRatio > 0 ? `${Number(areaRatio.toFixed(2)).toLocaleString('vi-VN')}%` : '--';
    $('valLMXCount').textContent = m.lm_count !== undefined ? String(m.lm_count) : '0';
    $('valLMXD').textContent = px(m.lm_avg_diameter_px);

    tbody.innerHTML = '';
    if (!dets.length) {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td colspan="6" style="text-align:center;color:var(--muted);padding:20px;">Không phát hiện cấu trúc nào vượt ngưỡng tin cậy.</td>`;
      tbody.appendChild(tr);
      return;
    }

    const order = { root: 1, stele: 2, lm: 3 };
    const sorted = [...dets].sort((a, b) => {
      const oa = order[a.class] || 99;
      const ob = order[b.class] || 99;
      if (oa !== ob) return oa - ob;
      return b.score - a.score;
    });

    sorted.forEach((det, i) => {
      const b = det.bbox.map((v) => Math.round(v));
      const w = Math.max(0, b[2] - b[0]);
      const h = Math.max(0, b[3] - b[1]);
      const area = det.area_px2 !== undefined ? Math.round(det.area_px2) : w * h;
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="col-idx">${i + 1}</td>
        <td><span class="swatch swatch-${det.class}"></span>${LABELS[det.class] || det.class}</td>
        <td class="num cell-coords">(${b[0]}, ${b[1]}) &ndash; (${b[2]}, ${b[3]})</td>
        <td class="num">${w} &times; ${h} px</td>
        <td class="num">${area.toLocaleString('vi-VN')} px&sup2;</td>
        <td class="num"><strong>${(det.score * 100).toFixed(1)}%</strong></td>
      `;
      tbody.appendChild(tr);
    });
  }

  btnDownloadImage.addEventListener('click', () => {
    if (!latestResult || !latestResult.annotated_image) return;
    const baseName = (latestResult.filename || 'result').replace(/\.[^.]+$/, '');
    const a = document.createElement('a');
    a.href = latestResult.annotated_image;
    a.download = `DL-RootAnatomy_${baseName}_annotated.jpg`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  });

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  checkSystem();
  loadSamples();
});
