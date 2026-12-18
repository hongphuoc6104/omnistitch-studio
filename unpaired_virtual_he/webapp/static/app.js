(function () {
  "use strict";

  const sampleSelect = document.getElementById("sampleSelect");
  const btnRunSample = document.getElementById("btnRunSample");
  const fileInput = document.getElementById("fileInput");
  const fileNameLabel = document.getElementById("fileNameLabel");
  const magSelect = document.getElementById("magSelect");
  const btnUploadStain = document.getElementById("btnUploadStain");
  const statusBar = document.getElementById("statusBar");
  const healthBadge = document.getElementById("healthBadge");
  const downloadLink = document.getElementById("downloadLink");
  const btnDownloadJson = document.getElementById("btnDownloadJson");

  const curtainInImg = document.getElementById("curtainInImg");
  const curtainHeImg = document.getElementById("curtainHeImg");
  const curtainClip = document.getElementById("curtainClip");
  const curtainDivider = document.getElementById("curtainDivider");
  const curtainRange = document.getElementById("curtainRange");
  const sideInImg = document.getElementById("sideInImg");
  const sideHeImg = document.getElementById("sideHeImg");

  const zoomX = document.getElementById("zoomX");
  const zoomY = document.getElementById("zoomY");
  const zoomCoordLabel = document.getElementById("zoomCoordLabel");
  const canvasIn1to1 = document.getElementById("canvasIn1to1");
  const canvasHe1to1 = document.getElementById("canvasHe1to1");

  let samplesCatalog = [];
  let loadedInImage = null;
  let loadedHeImage = null;
  let lastResult = null;
  let lastSourceType = null;

  function showError(msg) {
    if (!msg) {
      statusBar.textContent = "";
      statusBar.classList.remove("visible");
      return;
    }
    statusBar.textContent = msg;
    statusBar.classList.add("visible");
  }

  function getBlendModeLabel(mag) {
    return String(mag || "").toUpperCase() === "4X"
      ? "Trộn tầng cuối 4×"
      : "Trộn toàn mạng 10×";
  }

  function buildOpticalReportPayload(res) {
    return {
      schema_version: "1.0",
      service: "CTU_Virtual_HE_Unpaired_2026",
      scope: "single_frame_brightfield_4x_10x",
      generated_at_iso: new Date().toISOString(),
      source_type: lastSourceType || "sample",
      sample_id: res.sample_id || null,
      uploaded_filename: res.filename || null,
      magnification: res.mag,
      blend_mode: res.blend_mode || getBlendModeLabel(res.mag),
      execution_mode: res.execution_mode,
      elapsed_sec: res.elapsed_sec,
      native_sensor_metrics_1to1: res.metrics,
    };
  }

  btnDownloadJson.addEventListener("click", function () {
    if (!lastResult) return;
    const payload = buildOpticalReportPayload(lastResult);
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "thong_so_he_ctu_" + String(lastResult.mag || "10x").toLowerCase() + ".json";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  });

  function updateCurtain(pct) {
    const p = Math.max(0, Math.min(100, Number(pct)));
    curtainClip.style.clipPath = "inset(0 " + (100 - p) + "% 0 0)";
    curtainDivider.style.left = p + "%";
  }

  curtainRange.addEventListener("input", function () { updateCurtain(curtainRange.value); });

  document.querySelectorAll(".tab-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      document.querySelectorAll(".tab-btn").forEach(function (b) { b.classList.remove("active"); });
      document.querySelectorAll(".view-pane").forEach(function (p) { p.classList.remove("active"); });
      btn.classList.add("active");
      const view = btn.getAttribute("data-view");
      if (view === "curtain") document.getElementById("viewCurtain").classList.add("active");
      if (view === "side") document.getElementById("viewSide").classList.add("active");
      if (view === "zoom1to1") {
        document.getElementById("viewZoom").classList.add("active");
        drawNative1to1Crop();
      }
    });
  });

  function loadImageObj(url) {
    return new Promise(function (resolve, reject) {
      const im = new Image();
      im.onload = function () { resolve(im); };
      im.onerror = function () { reject(new Error("Không tải được ảnh: " + url)); };
      im.src = url;
    });
  }

  function drawNative1to1Crop() {
    if (!loadedInImage || !loadedHeImage) return;
    const fx = Number(zoomX.value) / 100.0;
    const fy = Number(zoomY.value) / 100.0;
    const w = loadedInImage.naturalWidth;
    const h = loadedInImage.naturalHeight;
    const cropW = Math.min(420, w);
    const cropH = Math.min(420, h);
    const sx = Math.max(0, Math.min(w - cropW, Math.round(fx * w - cropW / 2)));
    const sy = Math.max(0, Math.min(h - cropH, Math.round(fy * h - cropH / 2)));
    zoomCoordLabel.textContent = "(" + sx + ", " + sy + ") px · " + cropW + "×" + cropH + " px";

    canvasIn1to1.width = cropW;
    canvasIn1to1.height = cropH;
    canvasHe1to1.width = cropW;
    canvasHe1to1.height = cropH;
    const ctxIn = canvasIn1to1.getContext("2d");
    const ctxHe = canvasHe1to1.getContext("2d");
    ctxIn.imageSmoothingEnabled = false;
    ctxHe.imageSmoothingEnabled = false;
    ctxIn.drawImage(loadedInImage, sx, sy, cropW, cropH, 0, 0, cropW, cropH);
    ctxHe.drawImage(loadedHeImage, sx, sy, cropW, cropH, 0, 0, cropW, cropH);
  }

  zoomX.addEventListener("input", drawNative1to1Crop);
  zoomY.addEventListener("input", drawNative1to1Crop);

  async function renderResult(res, sourceType) {
    lastResult = res;
    if (sourceType) lastSourceType = sourceType;
    curtainInImg.src = res.input_url;
    curtainHeImg.src = res.he_url;
    sideInImg.src = res.input_url;
    sideHeImg.src = res.he_url;
    downloadLink.href = res.he_url;
    downloadLink.classList.remove("disabled");
    btnDownloadJson.disabled = false;

    const m = res.metrics;
    document.getElementById("mSize").textContent = m.width_px + " × " + m.height_px + " px";
    document.getElementById("mMag").textContent = String(res.mag || "").replace(/X$/i, "×");
    document.getElementById("mTissue").textContent = (m.tissue_fraction * 100).toFixed(1) + "%";
    document.getElementById("mBlendMode").textContent = res.blend_mode || getBlendModeLabel(res.mag);
    document.getElementById("mLap").textContent =
      m.native_tissue_lapvar_in.toFixed(1) + " → " + m.native_tissue_lapvar_he.toFixed(1);

    const sixthLabel = document.getElementById("mSixthLabel");
    const sixthVal = document.getElementById("mSixthVal");
    if (res.elapsed_sec > 0) {
      sixthLabel.textContent = "Thời gian chạy";
      sixthVal.textContent = res.elapsed_sec.toFixed(2) + " giây";
    } else {
      sixthLabel.textContent = "Sai lệch nền kính";
      sixthVal.textContent = m.glass_chroma_err.toFixed(4);
    }

    const pair = await Promise.all([loadImageObj(res.input_url), loadImageObj(res.he_url)]);
    loadedInImage = pair[0];
    loadedHeImage = pair[1];
    drawNative1to1Crop();
    updateCurtain(curtainRange.value);
  }

  async function runSelectedSample() {
    const sampleId = sampleSelect.value;
    if (!sampleId) return;
    btnRunSample.disabled = true;
    showError("");
    try {
      const resp = await fetch("/api/stain_sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: sampleId }),
      });
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || "Lỗi xử lý mẫu.");
      await renderResult(data, "sample");
    } catch (err) {
      showError("Lỗi: " + err.message);
    } finally {
      btnRunSample.disabled = false;
    }
  }

  btnRunSample.addEventListener("click", runSelectedSample);
  sampleSelect.addEventListener("change", function () {
    const item = samplesCatalog.find(function (s) { return s.id === sampleSelect.value; });
    if (item) magSelect.value = item.mag;
  });
  fileInput.addEventListener("change", function () {
    const f = fileInput.files && fileInput.files[0];
    if (fileNameLabel) fileNameLabel.textContent = f ? f.name : "Chưa chọn tệp";
  });

  btnUploadStain.addEventListener("click", function () {
    const file = fileInput.files && fileInput.files[0];
    if (!file) { showError("Chưa chọn tệp ảnh từ máy."); return; }
    const reader = new FileReader();
    btnUploadStain.disabled = true;
    showError("");
    reader.onload = async function () {
      try {
        const resp = await fetch("/api/upload_stain", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: file.name, mag: magSelect.value, image_base64: reader.result }),
        });
        const data = await resp.json();
        if (!data.ok) throw new Error(data.error || "Lỗi xử lý ảnh tải lên.");
        await renderResult(data, "upload");
      } catch (err) {
        showError("Lỗi: " + err.message);
      } finally {
        btnUploadStain.disabled = false;
      }
    };
    reader.readAsDataURL(file);
  });

  async function init() {
    try {
      const hData = await (await fetch("/api/health")).json();
      healthBadge.textContent = (hData.ok && hData.weights_ready["10X"] && hData.weights_ready["4X"])
        ? "Mô hình 10× & 4×" : "Thiếu trọng số";
      const sData = await (await fetch("/api/samples")).json();
      samplesCatalog = sData.samples || [];
      sampleSelect.innerHTML = "";
      samplesCatalog.forEach(function (s) {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = s.title;
        sampleSelect.appendChild(opt);
      });
      if (samplesCatalog.length > 0) await runSelectedSample();
    } catch (err) {
      showError("Không kết nối được máy chủ: " + err.message);
    }
  }
  init();
})();
