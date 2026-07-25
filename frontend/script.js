/* ══════════════════════════════════════════════════════════
   ResumeAI — script.js
   Vanilla JS · No frameworks · Real API integration
   ══════════════════════════════════════════════════════════ */

"use strict";

/* ── Configuration ──────────────────────────────────────── */
const API_BASE = "http://localhost:8000";
const RECOMMEND_TOP_N = 10;

/* ── PDF.js worker setup ─────────────────────────────────── */
if (typeof pdfjsLib !== "undefined") {
  pdfjsLib.GlobalWorkerOptions.workerSrc =
    "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
}

/* ── DOM references ─────────────────────────────────────── */
const $ = (id) => document.getElementById(id);

const dom = {
  dropzone:       $("dropzone"),
  fileInput:      $("fileInput"),
  fileLoaded:     $("fileLoaded"),
  fileName:       $("fileName"),
  clearFile:      $("clearFile"),
  resumeText:     $("resumeText"),
  charCount:      $("charCount"),
  clearText:      $("clearText"),
  analyzeBtn:     $("analyzeBtn"),
  errorBanner:    $("errorBanner"),
  loadingScreen:  $("loadingScreen"),
  loadingStep:    $("loadingStep"),
  uploadSection:  $("uploadSection"),
  resultsSection: $("resultsSection"),
  analyzeAgainBtn:$("analyzeAgainBtn"),
  analysisTime:   $("analysisTime"),
  apiStatus:      $("apiStatus"),
  // prediction
  categoryPill:   $("categoryPill"),
  gaugeCircle:    $("gaugeCircle"),
  gaugePct:       $("gaugePct"),
  top3List:       $("top3List"),
  // skills
  skillBadge:     $("skillBadge"),
  skillsCloud:    $("skillsCloud"),
  cosineFill:     $("cosineFill"),
  cosineNum:      $("cosineNum"),
  // metrics
  metricsRow:     $("metricsRow"),
  // recs
  recsBadge:      $("recsBadge"),
  recBody:        $("recBody"),
};

/* ── State ───────────────────────────────────────────────── */
let analysisStart = 0;

/* ════════════════════════════════════════════════════════════
   SECTION 1 — API Health Check
   ════════════════════════════════════════════════════════════ */
async function checkAPIStatus() {
  try {
    const res = await fetch(`${API_BASE}/health`, { method: "GET" });
    if (res.ok) {
      dom.apiStatus.textContent = "⬤ API Online";
      dom.apiStatus.classList.add("online");
      dom.apiStatus.classList.remove("offline");
    } else {
      setOffline();
    }
  } catch {
    setOffline();
  }
}

function setOffline() {
  dom.apiStatus.textContent = "⬤ API Offline";
  dom.apiStatus.classList.add("offline");
  dom.apiStatus.classList.remove("online");
}

/* ════════════════════════════════════════════════════════════
   SECTION 2 — Hero counter animation
   ════════════════════════════════════════════════════════════ */
function animateCounters() {
  document.querySelectorAll(".hstat-n[data-target]").forEach((el) => {
    const target = parseInt(el.dataset.target, 10);
    const duration = 1400;
    const start = performance.now();
    const update = (now) => {
      const t = Math.min((now - start) / duration, 1);
      // ease out cubic
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = Math.round(eased * target).toLocaleString();
      if (t < 1) requestAnimationFrame(update);
    };
    requestAnimationFrame(update);
  });
}

/* ════════════════════════════════════════════════════════════
   SECTION 3 — File Handling (Drag & Drop + Browse)
   ════════════════════════════════════════════════════════════ */
function setupFileHandling() {
  // Drag events on the dropzone
  dom.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dom.dropzone.classList.add("drag-over");
  });
  dom.dropzone.addEventListener("dragleave", () => {
    dom.dropzone.classList.remove("drag-over");
  });
  dom.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dom.dropzone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  // Click on the dropzone area (not the label/button itself)
  dom.dropzone.addEventListener("click", (e) => {
    if (e.target.tagName === "LABEL" || e.target.tagName === "INPUT") return;
    dom.fileInput.click();
  });

  // File input change
  dom.fileInput.addEventListener("change", () => {
    const file = dom.fileInput.files[0];
    if (file) handleFile(file);
  });

  // Clear file button
  dom.clearFile.addEventListener("click", () => {
    dom.fileInput.value = "";
    dom.fileLoaded.classList.add("hidden");
    dom.resumeText.value = "";
    updateCharCount();
  });
}

async function handleFile(file) {
  const ext = file.name.split(".").pop().toLowerCase();
  if (!["pdf", "txt"].includes(ext)) {
    showError("Only PDF and TXT files are supported.");
    return;
  }

  dom.fileName.textContent = file.name;
  dom.fileLoaded.classList.remove("hidden");
  dom.resumeText.value = "";
  updateCharCount();

  try {
    let text = "";
    if (ext === "pdf") {
      text = await extractPDFText(file);
    } else {
      text = await readTextFile(file);
    }

    if (!text.trim()) {
      showError("Could not extract text from this file. Try pasting the text manually.");
      return;
    }

    dom.resumeText.value = text.trim();
    updateCharCount();
    dom.resumeText.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    console.error("File read error:", err);
    showError("Failed to read the file. Please try again or paste the text manually.");
  }
}

/* PDF text extraction via PDF.js */
async function extractPDFText(file) {
  if (typeof pdfjsLib === "undefined") {
    throw new Error("PDF.js not loaded");
  }
  const arrayBuffer = await file.arrayBuffer();
  const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
  let fullText = "";

  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const pageText = content.items.map((item) => item.str).join(" ");
    fullText += pageText + "\n";
  }
  return fullText;
}

/* Plain text file reader */
function readTextFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (e) => resolve(e.target.result);
    reader.onerror = reject;
    reader.readAsText(file);
  });
}

/* ════════════════════════════════════════════════════════════
   SECTION 4 — Textarea Character Counter
   ════════════════════════════════════════════════════════════ */
function updateCharCount() {
  const len = dom.resumeText.value.length;
  dom.charCount.textContent = len.toLocaleString() + " chars";
}

function setupTextarea() {
  dom.resumeText.addEventListener("input", updateCharCount);
  dom.clearText.addEventListener("click", () => {
    dom.resumeText.value = "";
    updateCharCount();
  });
}

/* ════════════════════════════════════════════════════════════
   SECTION 5 — API Calls
   ════════════════════════════════════════════════════════════ */
async function callPredict(resumeText) {
  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resume_text: resumeText }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Predict API error: ${res.status}`);
  }
  return res.json();
}

async function callRecommend(resumeText) {
  const res = await fetch(`${API_BASE}/recommend`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resume_text: resumeText, top_n: RECOMMEND_TOP_N }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Recommend API error: ${res.status}`);
  }
  return res.json();
}

/* ════════════════════════════════════════════════════════════
   SECTION 6 — Main Analyze Flow
   ════════════════════════════════════════════════════════════ */
async function analyzeResume() {
  const text = dom.resumeText.value.trim();
  if (!text) {
    showError("Please paste your resume text or upload a file before analyzing.");
    return;
  }
  if (text.length < 50) {
    showError("Resume text is too short. Please provide a full resume for accurate analysis.");
    return;
  }

  clearError();
  showLoading("Cleaning and vectorizing resume text…");
  analysisStart = performance.now();

  try {
    // Step 1 — Predict
    setLoadingStep("Running NLP classification pipeline…");
    const predictData = await callPredict(text);

    // Step 2 — Recommend
    setLoadingStep("Scoring job recommendations…");
    const recommendData = await callRecommend(text);

    const elapsed = Math.round(performance.now() - analysisStart);
    dom.analysisTime.textContent = `${elapsed}ms`;

    hideLoading();
    renderResults(predictData, recommendData);
    showResults();

  } catch (err) {
    console.error("Analysis error:", err);
    hideLoading();
    showError("Analysis failed: " + err.message + ". Make sure the backend is running at " + API_BASE);
  }
}

/* ════════════════════════════════════════════════════════════
   SECTION 7 — Render Functions
   ════════════════════════════════════════════════════════════ */
function renderResults(predictData, recommendData) {
  renderPrediction(predictData);
  renderSkills(predictData.extracted_skills || [], predictData.skill_count || 0);
  renderCosine(predictData.cosine_similarity || 0);
  renderMetrics(predictData, recommendData.recommendations || []);
  renderRecommendations(recommendData.recommendations || []);
}

/* ── 7a. Prediction ring + top3 bars ─────────────────────── */
function renderPrediction(data) {
  // Category pill
  dom.categoryPill.textContent = data.predicted_category || "Unknown";

  // Confidence gauge (circumference = 2π × 56 ≈ 351.86)
  const CIRC = 351.86;
  const conf = Math.min(Math.max(data.confidence || 0, 0), 1);
  const offset = CIRC - conf * CIRC;

  // Inject SVG gradient (needed for gauge stroke)
  injectSVGGradient();

  // Animate the ring
  requestAnimationFrame(() => {
    dom.gaugeCircle.style.strokeDashoffset = offset;
    dom.gaugeCircle.setAttribute("stroke", "url(#gaugeGrad)");
  });

  // Animate counter
  animateNumber(dom.gaugePct, 0, Math.round(conf * 100), 900, "%");

  // Top 3 predictions
  const top3 = data.top3_predictions || [];
  dom.top3List.innerHTML = "";
  top3.forEach((item, idx) => {
    const pct = Math.round((item.confidence || 0) * 100);
    const div = document.createElement("div");
    div.className = "top3-item";
    div.innerHTML = `
      <div class="top3-row">
        <span class="top3-cat">${item.category || "—"}</span>
        <span class="top3-val">${pct}%</span>
      </div>
      <div class="top3-bar-track">
        <div class="top3-bar-fill" data-width="${pct}"></div>
      </div>
    `;
    dom.top3List.appendChild(div);

    // Animate bar with slight delay
    setTimeout(() => {
      const bar = div.querySelector(".top3-bar-fill");
      if (bar) bar.style.width = pct + "%";
    }, 100 + idx * 80);
  });
}

function injectSVGGradient() {
  // Add gradient def into the gauge SVG so the stroke can reference it
  const svg = dom.gaugeCircle.closest("svg");
  if (svg && !svg.querySelector("#gaugeGrad")) {
    const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
    defs.innerHTML = `
      <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%"   stop-color="#f59e0b"/>
        <stop offset="100%" stop-color="#f97316"/>
      </linearGradient>`;
    svg.prepend(defs);
  }
}

/* ── 7b. Skills cloud ────────────────────────────────────── */
function renderSkills(skills, count) {
  dom.skillBadge.textContent = `${count} found`;
  dom.skillsCloud.innerHTML = "";

  if (!skills.length) {
    dom.skillsCloud.innerHTML = `<span style="color:var(--t3);font-size:.8rem;">No skills matched in this resume.</span>`;
    return;
  }

  skills.forEach((skill, i) => {
    const chip = document.createElement("span");
    chip.className = "skill-chip";
    chip.textContent = skill;
    chip.style.animationDelay = `${i * 30}ms`;
    dom.skillsCloud.appendChild(chip);
  });
}

/* ── 7c. Cosine bar ──────────────────────────────────────── */
function renderCosine(value) {
  const pct = Math.min(Math.max(value, 0), 1) * 100;
  dom.cosineNum.textContent = value.toFixed(3);
  setTimeout(() => {
    dom.cosineFill.style.width = pct + "%";
  }, 200);
}

/* ── 7d. ATS Metric cards ────────────────────────────────── */
function renderMetrics(predictData, recommendations) {
  const topJob = recommendations[0] || {};

  const metrics = [
    {
      icon: "📊",
      val:  pct(predictData.cosine_similarity || 0),
      label: "Cosine Similarity",
      cls:  "mc-cyan",
    },
    {
      icon: "🔍",
      val:  String(predictData.skill_count || 0),
      label: "Skills Detected",
      cls:  "mc-blue",
    },
    {
      icon: "🎯",
      val:  pct(topJob.ats_score || 0),
      label: "Best ATS Score",
      cls:  "mc-green",
    },
    {
      icon: "🏆",
      val:  pct(topJob.hybrid_score || 0),
      label: "Best Hybrid Score",
      cls:  "mc-amber",
    },
  ];

  dom.metricsRow.innerHTML = "";
  metrics.forEach((m, i) => {
    const card = document.createElement("div");
    card.className = `metric-card ${m.cls}`;
    card.style.animationDelay = `${i * 60}ms`;
    card.innerHTML = `
      <div class="metric-icon">${m.icon}</div>
      <div class="metric-val">${m.val}</div>
      <div class="metric-label">${m.label}</div>
    `;
    dom.metricsRow.appendChild(card);
  });
}

/* ── 7e. Recommendations table ───────────────────────────── */
function renderRecommendations(recs) {
  dom.recsBadge.textContent = `${recs.length} matches`;
  dom.recBody.innerHTML = "";

  if (!recs.length) {
    dom.recBody.innerHTML = `
      <tr><td colspan="6" style="text-align:center;color:var(--t3);padding:32px;">
        No job recommendations found. Try providing a longer, more detailed resume.
      </td></tr>`;
    return;
  }

  recs.forEach((job, idx) => {
    const rank      = idx + 1;
    const isTop     = rank === 1;
    const matched   = (job.matched_skills || []).length;
    const missing   = (job.missing_skills || []).length;
    const total     = matched + missing;
    const hybridPct = Math.round((job.hybrid_score || 0) * 100);

    const tr = document.createElement("tr");
    if (isTop) tr.classList.add("rank-top");
    tr.style.animationDelay = `${idx * 40}ms`;

    tr.innerHTML = `
      <td style="text-align:center;">
        <div class="rank-badge ${rank <= 3 ? `rank-${rank}` : ""}">
          ${rank === 1 ? "🥇" : rank === 2 ? "🥈" : rank === 3 ? "🥉" : rank}
        </div>
      </td>
      <td class="td-title">${escHtml(job.job_title || "—")}</td>
      <td class="td-num">${((job.cosine_similarity || 0) * 100).toFixed(1)}%</td>
      <td class="td-num">${((job.ats_score || 0) * 100).toFixed(1)}%</td>
      <td class="hybrid-cell">
        <div class="hybrid-bar-wrap">
          <div class="hybrid-bar-track">
            <div class="hybrid-bar-fill" style="width:0%" data-w="${hybridPct}"></div>
          </div>
          <span class="hybrid-val">${hybridPct}%</span>
        </div>
      </td>
      <td>
        <div class="skills-match">
          <span class="match-count" title="Matched skills">✓ ${matched}</span>
          ${missing > 0 ? `<span class="miss-count" title="Missing skills">✗ ${missing}</span>` : ""}
          <span style="font-family:var(--mono);font-size:.7rem;color:var(--t3);">/ ${total}</span>
        </div>
      </td>
    `;

    dom.recBody.appendChild(tr);

    // Animate hybrid bar after insertion
    setTimeout(() => {
      const bar = tr.querySelector(".hybrid-bar-fill");
      if (bar) bar.style.width = bar.dataset.w + "%";
    }, 100 + idx * 50);
  });
}

/* ════════════════════════════════════════════════════════════
   SECTION 8 — UI State Helpers
   ════════════════════════════════════════════════════════════ */
function showLoading(step) {
  dom.loadingStep.textContent = step;
  dom.loadingScreen.classList.remove("hidden");
  dom.analyzeBtn.disabled = true;
}

function setLoadingStep(step) {
  dom.loadingStep.textContent = step;
}

function hideLoading() {
  dom.loadingScreen.classList.add("hidden");
  dom.analyzeBtn.disabled = false;
}

function showResults() {
  dom.uploadSection.classList.add("hidden");
  dom.resultsSection.classList.remove("hidden");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function showError(msg) {
  dom.errorBanner.textContent = msg;
  dom.errorBanner.classList.remove("hidden");
}

function clearError() {
  dom.errorBanner.textContent = "";
  dom.errorBanner.classList.add("hidden");
}

/* ════════════════════════════════════════════════════════════
   SECTION 9 — Utility Functions
   ════════════════════════════════════════════════════════════ */
/* Format 0-1 float as "XX.X%" */
function pct(val) {
  return (Math.min(Math.max(val, 0), 1) * 100).toFixed(1) + "%";
}

/* Escape HTML to prevent XSS from API response data */
function escHtml(str) {
  const d = document.createElement("div");
  d.textContent = str;
  return d.innerHTML;
}

/* Animate a number from start → end over duration ms, with optional suffix */
function animateNumber(el, from, to, duration, suffix = "") {
  const start = performance.now();
  const update = (now) => {
    const t = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = Math.round(from + eased * (to - from)) + suffix;
    if (t < 1) requestAnimationFrame(update);
  };
  requestAnimationFrame(update);
}

/* ════════════════════════════════════════════════════════════
   SECTION 10 — Event Listeners Setup
   ════════════════════════════════════════════════════════════ */
function setupEventListeners() {
  // Analyze button
  dom.analyzeBtn.addEventListener("click", analyzeResume);

  // Analyze again — go back to upload view
  dom.analyzeAgainBtn.addEventListener("click", () => {
    dom.resultsSection.classList.add("hidden");
    dom.uploadSection.classList.remove("hidden");
    dom.resumeText.value = "";
    dom.fileInput.value = "";
    dom.fileLoaded.classList.add("hidden");
    updateCharCount();
    clearError();
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  // Allow Enter key in textarea to not submit (keep natural behavior)
  // But Ctrl+Enter or Cmd+Enter triggers analyze
  dom.resumeText.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      analyzeResume();
    }
  });
}

/* ════════════════════════════════════════════════════════════
   SECTION 11 — Initialization
   ════════════════════════════════════════════════════════════ */
document.addEventListener("DOMContentLoaded", () => {
  setupFileHandling();
  setupTextarea();
  setupEventListeners();
  animateCounters();
  checkAPIStatus();

  // Re-check API status periodically
  setInterval(checkAPIStatus, 30_000);
});