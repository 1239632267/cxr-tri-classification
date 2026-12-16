/* CXR triage demo page. No external dependencies. */
const $ = (id) => document.getElementById(id);

const state = {
  info: null,
  file: null,
  objectUrl: null,
  busy: false,
};

const DECISION = {
  negative: { label: "阴性提示", note: "保形集合为单元素 Normal；仍需医生复核" },
  positive: { label: "阳性提示", note: "保形集合为单元素异常类；建议医生复核" },
  uncertain: { label: "不确定", note: "集合非单元素或为空；需人工复核" },
};

const CLASS_ZH = {
  Normal: "正常",
  Lung_Opacity: "肺实变/渗出",
  Viral_Pneumonia: "病毒性肺炎",
};

function showError(box, message) {
  box.textContent = message;
  box.hidden = false;
}
function clearError(box) {
  box.hidden = true;
  box.textContent = "";
}
function pct(x) {
  return (Number(x) * 100).toFixed(1) + "%";
}

async function loadInfo() {
  try {
    const resp = await fetch("/info");
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    state.info = await resp.json();
    const m = state.info;
    $("modelBadge").textContent = "ONNX · " + (m.image_size || 160) + "px";
    $("modelLine").textContent = (m.model || "") + " · α=" + m.alpha + " · τ=" + Number(m.tau).toFixed(4);
    $("alphaVal").textContent = Number(m.alpha).toFixed(2);
    $("footerMeta").textContent = "model " + (m.onnx_sha256 || "").slice(0, 12) + " · 启动自检 "
      + (m.startup_selfcheck && m.startup_selfcheck.ok ? "通过" : "未通过");
    renderSamples(m.samples || []);
  } catch (err) {
    $("modelBadge").textContent = "信息加载失败";
    showError($("errorBox"), "无法连接服务：请确认服务仍在运行。");
  }
}

function renderSamples(samples) {
  const list = $("sampleList");
  list.innerHTML = "";
  samples.forEach((s) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-btn";
    btn.textContent = s.label_name + " 样例";
    btn.addEventListener("click", async () => {
      clearError($("errorBox"));
      try {
        const resp = await fetch(s.url);
        if (!resp.ok) throw new Error("样例读取失败");
        const blob = await resp.blob();
        const file = new File([blob], s.file.split("/").pop(), { type: blob.type || "image/jpeg" });
        selectFile(file);
        analyze();
      } catch (err) {
        showError($("errorBox"), err.message || "样例加载失败");
      }
    });
    list.appendChild(btn);
  });
}

function selectFile(file) {
  if (!file) return;
  const maxBytes = (state.info && state.info.max_upload_bytes) || 10 * 1024 * 1024;
  if (!file.type.startsWith("image/")) {
    showError($("errorBox"), "请选择图像文件（JPEG / PNG）。");
    return;
  }
  if (file.size > maxBytes) {
    showError($("errorBox"), "图像超过大小上限（10 MB）。");
    return;
  }
  clearError($("errorBox"));
  clearError($("resultError"));
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.file = file;
  state.objectUrl = URL.createObjectURL(file);
  $("previewImg").src = state.objectUrl;
  $("previewWrap").hidden = false;
  $("fileName").textContent = file.name + " · " + (file.size / 1024).toFixed(0) + " KB";
  $("analyzeBtn").disabled = state.busy;
  $("emptyState").hidden = false;
  $("result").hidden = true;
  $("latencyHint").textContent = "";
}

function clearFile() {
  if (state.objectUrl) {
    URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = null;
  }
  state.file = null;
  $("fileInput").value = "";
  $("previewWrap").hidden = true;
  $("previewImg").removeAttribute("src");
  $("analyzeBtn").disabled = true;
  $("result").hidden = true;
  $("emptyState").hidden = false;
  clearError($("errorBox"));
  clearError($("resultError"));
}

function setBusy(busy) {
  state.busy = busy;
  $("analyzeBtn").disabled = busy || !state.file;
  $("analyzeBtn").textContent = busy ? "分析中…" : "开始分析";
}

async function analyze() {
  if (!state.file || state.busy) return;
  setBusy(true);
  clearError($("errorBox"));
  clearError($("resultError"));
  const t0 = performance.now();
  try {
    const fd = new FormData();
    fd.append("file", state.file, state.file.name);
    const resp = await fetch("/predict", { method: "POST", body: fd });
    let data = null;
    try {
      data = await resp.json();
    } catch (_) {
      data = null;
    }
    if (!resp.ok) {
      const detail = data && data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : "HTTP " + resp.status;
      throw new Error(detail);
    }
    renderResult(data);
    const rtt = performance.now() - t0;
    $("latencyHint").textContent = "往返 " + rtt.toFixed(0) + " ms";
  } catch (err) {
    $("emptyState").hidden = false;
    $("result").hidden = true;
    showError($("resultError"), "分析失败：" + (err.message || err));
  } finally {
    setBusy(false);
  }
}

function renderResult(data) {
  $("emptyState").hidden = true;
  $("result").hidden = false;
  $("predictionName").textContent = data.prediction;

  const dec = DECISION[data.decision] || DECISION.uncertain;
  const pill = $("decisionPill");
  pill.className = "decision-pill " + (data.decision || "uncertain");
  pill.textContent = dec.label;
  $("decisionNote").textContent = dec.note;
  $("resultHero").style.borderColor = data.decision === "positive" ? "#f4c6c0"
    : data.decision === "uncertain" ? "#f0dcae" : "#cfe8da";

  const list = $("probList");
  list.innerHTML = "";
  const labels = Object.keys(data.probabilities);
  labels.forEach((label, idx) => {
    const p = Number(data.probabilities[label]);
    const row = document.createElement("div");
    row.className = "prob-row";
    const name = document.createElement("div");
    name.className = "prob-name";
    name.textContent = label;
    const small = document.createElement("small");
    small.textContent = CLASS_ZH[label] || "";
    name.appendChild(small);
    const track = document.createElement("div");
    track.className = "prob-track";
    const fill = document.createElement("div");
    fill.className = "prob-fill c" + idx;
    fill.style.width = Math.max(0, Math.min(100, p * 100)) + "%";
    track.appendChild(fill);
    const val = document.createElement("div");
    val.className = "prob-val";
    val.textContent = pct(p);
    row.append(name, track, val);
    list.appendChild(row);
  });

  const chips = $("setChips");
  chips.innerHTML = "";
  (data.prediction_set || []).forEach((name) => {
    const c = document.createElement("span");
    c.className = "chip" + (data.decision === "uncertain" ? " chip-uncertain" : "");
    c.textContent = name;
    chips.appendChild(c);
  });
  let setNote = "集合大小：" + (data.prediction_set || []).length;
  if (data.empty_set_fallback) setNote += " · 原集合为空，已回退到最大概率类";
  if (data.tau_conflict) setNote += " · τ 快速判定与集合结论不一致，建议复核";
  $("setNote").textContent = setNote;

  $("tauDecision").textContent = data.tau_decision === "positive" ? "异常概率 ≥ τ（阳性）" : "异常概率 < τ（阴性）";
  $("tauNote").textContent = "异常概率 " + pct(data.abnormal_probability) + " · τ = " + Number(data.tau).toFixed(4);

  $("camClass").textContent = "预测类：" + data.cam_class;
  const cam = $("camImg");
  if (data.cam_base64) {
    cam.src = data.cam_base64;
    cam.hidden = false;
  } else {
    cam.removeAttribute("src");
    cam.hidden = true;
  }
  $("metaLine").textContent = "模型：" + (data.model && data.model.name || "")
    + " · ONNX " + (data.model && data.model.onnx_sha256 || "").slice(0, 12)
    + " · 推理 " + data.inference_ms + " ms · CAM " + data.cam_ms + " ms";
  $("alphaVal").textContent = Number(data.alpha).toFixed(2);
}

function init() {
  const dz = $("dropzone");
  const input = $("fileInput");
  dz.addEventListener("click", () => input.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });
  input.addEventListener("change", () => {
    if (input.files && input.files[0]) selectFile(input.files[0]);
  });
  ["dragenter", "dragover"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("drag");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("drag");
    });
  });
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) selectFile(f);
  });
  $("analyzeBtn").addEventListener("click", analyze);
  $("clearBtn").addEventListener("click", clearFile);
  loadInfo();
}

document.addEventListener("DOMContentLoaded", init);
