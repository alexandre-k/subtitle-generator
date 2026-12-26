(function () {
  "use strict";

  const WELCOMED_KEY = "submaker_welcomed_v1";
  const SETTINGS_KEY = "submaker_settings_v1";

  const SPOKEN_LANGS = [
    ["auto", "Auto-detect"],
    ["en", "English"],
    ["ja", "Japanese"],
    ["fr", "French"],
    ["es", "Spanish"],
    ["de", "German"],
    ["zh", "Chinese"],
    ["yue", "Cantonese"],
    ["ko", "Korean"],
    ["pt", "Portuguese"],
    ["it", "Italian"],
    ["ru", "Russian"],
    ["ar", "Arabic"],
    ["hi", "Hindi"],
    ["th", "Thai"],
    ["vi", "Vietnamese"],
    ["km", "Khmer"],
    ["id", "Indonesian"],
    ["nl", "Dutch"],
    ["pl", "Polish"],
    ["tr", "Turkish"],
    ["uk", "Ukrainian"],
    ["sv", "Swedish"],
    ["da", "Danish"],
    ["no", "Norwegian"],
    ["fi", "Finnish"],
    ["cs", "Czech"],
    ["el", "Greek"],
    ["he", "Hebrew"],
    ["fa", "Persian"],
    ["ro", "Romanian"],
    ["hu", "Hungarian"],
    ["tl", "Tagalog"],
    ["ms", "Malay"],
    ["bn", "Bengali"],
    ["ta", "Tamil"],
    ["ur", "Urdu"],
  ];

  const TARGET_LANGS = [
    ["ja", "Japanese"],
    ["en", "English"],
    ["zh", "Simplified Chinese"],
    ["zh-TW", "Traditional Chinese"],
    ["ko", "Korean"],
    ["fr", "French"],
    ["es", "Spanish"],
    ["de", "German"],
    ["pt", "Portuguese"],
    ["it", "Italian"],
    ["ru", "Russian"],
    ["th", "Thai"],
    ["vi", "Vietnamese"],
    ["km", "Khmer"],
    ["hi", "Hindi"],
    ["ar", "Arabic"],
    ["id", "Indonesian"],
    ["nl", "Dutch"],
    ["pl", "Polish"],
    ["tr", "Turkish"],
    ["uk", "Ukrainian"],
    ["none", "No translation (original only)"],
  ];

  const CJK_CODES = new Set(["ja", "zh", "zh-tw", "ko"]);

  const SPEED_PRESETS = {
    comfortable: { cps: 6.0, maxChars: 18, noShorten: false },
    standard: { cps: 8.0, maxChars: 24, noShorten: false },
    latin: { cps: 15.0, maxChars: 36, noShorten: false },
    full: { cps: null, maxChars: null, noShorten: true },
  };

  const DEFAULT_SETTINGS = {
    dark: false,
    sourceLang: "auto",
    targetLang: "ja",
    detectSpeakers: true,
    whisperModel: "ggml-large-v3-turbo-q5_0.bin",
    llmModel: "auto",
    speedPreset: "standard",
    hfToken: "",
    speakerStyle: "dashes",
  };

  const state = {
    view: "home",
    settings: { ...DEFAULT_SETTINGS },
    defaultLlmUrl: "http://127.0.0.1:9931/v1",
    homeDir: "",
    workspaceDir: "",
    fsCurrent: "",
    fsParent: null,
    media: null,
    cues: [],
    outputSrtPath: null,
    sourceSrtPath: null,
    subView: "both",
    uploading: false,
    pipelineRunning: false,
    pipelineStartedAt: 0,
    lastProgressPct: 0,
    lastTranslateEnabled: true,
    lastTargetLang: "ja",
  };

  const $ = (id) => document.getElementById(id);

  function toast(msg, kind = "") {
    const box = $("toast-container");
    if (!box) return;
    const el = document.createElement("div");
    el.className = "toast" + (kind ? " " + kind : "");
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => el.remove(), 4000);
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function langLabel(code) {
    const found = TARGET_LANGS.find(([c]) => c === code);
    return found ? found[1] : code;
  }

  function currentSpeedConfig() {
    const preset = SPEED_PRESETS[state.settings.speedPreset] || SPEED_PRESETS.standard;
    return preset;
  }

  function effectiveCps() {
    const cfg = currentSpeedConfig();
    if (cfg.cps != null) return cfg.cps;
    return CJK_CODES.has(state.settings.targetLang.toLowerCase()) ? 6.0 : 15.0;
  }

  function fmtShortTimestamp(secs) {
    const total = Math.max(0, Math.floor(secs || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) {
      return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
    }
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  function fmtEta(pct, elapsedSecs) {
    if (pct >= 99) return "Almost done…";
    if (pct < 8 || elapsedSecs < 4) return "Getting started…";
    const remaining = (elapsedSecs * (100 - pct)) / pct;
    if (!Number.isFinite(remaining) || remaining <= 0) return "Working on it…";
    if (remaining < 15) return "Just a few seconds left";
    if (remaining < 55) return "Less than a minute left";
    const mins = Math.round(remaining / 60);
    if (mins <= 1) return "About 1 minute left";
    return `About ${mins} minutes left`;
  }

  async function apiJson(url, opts = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { error: text };
    }
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  function loadSettings() {
    try {
      const raw = localStorage.getItem(SETTINGS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        state.settings = { ...DEFAULT_SETTINGS, ...parsed };
      }
    } catch {
      state.settings = { ...DEFAULT_SETTINGS };
    }
  }

  function saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
    } catch {
      // ignore storage errors
    }
  }

  function applyDarkMode(isDark) {
    state.settings.dark = Boolean(isDark);
    document.documentElement.classList.toggle("dark", state.settings.dark);
    const toggle = $("dark-mode-toggle");
    if (toggle) toggle.setAttribute("aria-checked", state.settings.dark ? "true" : "false");
    const moon = $("dark-mode-icon-moon");
    const sun = $("dark-mode-icon-sun");
    if (moon) moon.hidden = state.settings.dark;
    if (sun) sun.hidden = !state.settings.dark;
  }

  function applySpeakerStyle(style) {
    state.settings.speakerStyle = style === "labels" ? "labels" : "dashes";
    document.querySelectorAll("[data-speaker-style]").forEach((btn) => {
      const active = btn.getAttribute("data-speaker-style") === state.settings.speakerStyle;
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  function syncControlsFromSettings() {
    $("video-lang").value = state.settings.sourceLang;
    $("target-lang").value = state.settings.targetLang;
    $("detect-speakers").checked = Boolean(state.settings.detectSpeakers);
    $("dlg-reading-speed").value = state.settings.speedPreset;
    $("dlg-hf-token").value = state.settings.hfToken || "";
    applyDarkMode(state.settings.dark);
    applySpeakerStyle(state.settings.speakerStyle);
    ensureSelectOption($("dlg-whisper-model"), state.settings.whisperModel);
    $("dlg-whisper-model").value = state.settings.whisperModel;
    ensureSelectOption($("dlg-llm-model"), state.settings.llmModel);
    $("dlg-llm-model").value = state.settings.llmModel;
  }

  function ensureSelectOption(sel, value) {
    if (!sel || !value) return;
    const exists = Array.from(sel.options).some((o) => o.value === value);
    if (!exists) {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = value;
      sel.appendChild(opt);
    }
  }

  function populateLanguageSelects() {
    const srcSel = $("video-lang");
    srcSel.innerHTML = SPOKEN_LANGS.map(
      ([code, name]) => `<option value="${escapeHtml(code)}">${escapeHtml(name)}</option>`
    ).join("");

    const tgtSel = $("target-lang");
    tgtSel.innerHTML = TARGET_LANGS.map(
      ([code, name]) => `<option value="${escapeHtml(code)}">${escapeHtml(name)}</option>`
    ).join("");
  }

  function showView(name) {
    state.view = name;
    $("view-home").hidden = name !== "home";
    $("view-processing").hidden = name !== "processing";
    $("view-review").hidden = name !== "review";
    $("load-another-btn").hidden = name !== "review";
  }

  function updateCreateButton() {
    const btn = $("create-subtitles-btn");
    const ready = Boolean(state.media) && !state.uploading;
    btn.disabled = !ready;
    if (state.media && state.media.is_srt && state.settings.targetLang === "none") {
      btn.querySelector("span").textContent = "Review Subtitles";
    } else {
      btn.querySelector("span").textContent = "Create Subtitles";
    }
  }

  function renderSelectedFile() {
    const pill = $("selected-file-pill");
    const emptyCopy = $("dropzone-empty-copy");
    if (state.media) {
      pill.hidden = false;
      emptyCopy.hidden = true;
      $("selected-file-name").textContent = state.media.filename;
    } else {
      pill.hidden = true;
      emptyCopy.hidden = false;
      $("selected-file-name").textContent = "";
    }
    updateCreateButton();
  }

  function clearSelectedFile() {
    state.media = null;
    state.outputSrtPath = null;
    state.sourceSrtPath = null;
    $("upload-status").hidden = true;
    $("upload-status").textContent = "";
    renderSelectedFile();
  }

  function fmtBytes(bytes) {
    if (!bytes) return "";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  async function probePath(path) {
    state.uploading = true;
    const status = $("upload-status");
    status.hidden = false;
    status.textContent = `Loading ${path.split(/[\\/]/).pop()}…`;
    updateCreateButton();
    try {
      const data = await apiJson("/api/media/probe", {
        method: "POST",
        body: JSON.stringify({ path, cps: effectiveCps() }),
      });
      state.media = data;
      if (data.is_srt && Array.isArray(data.initial_cues)) {
        state.cues = data.initial_cues;
      }
      status.hidden = true;
      status.textContent = "";
      renderSelectedFile();
    } catch (e) {
      status.hidden = true;
      status.textContent = "";
      toast(`Could not load file: ${e.message}`, "error");
    } finally {
      state.uploading = false;
      updateCreateButton();
    }
  }

  async function browseFs(path) {
    try {
      const res = await apiJson(
        `/api/fs/list?path=${encodeURIComponent(path || "")}&filter=media`
      );
      state.fsCurrent = res.current;
      state.fsParent = res.parent;
      $("fs-current-path").textContent = res.current;
      $("fs-up-btn").disabled = !res.parent;

      const list = $("fs-list");
      if (!res.entries || res.entries.length === 0) {
        list.innerHTML = '<div class="fs-empty">No video, audio, or subtitle files in this folder.</div>';
        return;
      }
      list.innerHTML = res.entries
        .map((e) => {
          const kindLabel = e.is_dir ? "DIR" : e.kind.toUpperCase().slice(0, 3);
          const kindCls = e.is_dir ? "is-dir" : e.kind === "srt" ? "is-srt" : "";
          const size = e.is_dir ? "" : fmtBytes(e.size);
          return `
            <button type="button" class="fs-item" data-fs-path="${escapeHtml(e.path)}" data-fs-dir="${e.is_dir}">
              <span class="fs-item-left">
                <span class="fs-item-kind ${kindCls}">${kindLabel}</span>
                <span class="fs-item-name">${escapeHtml(e.name)}</span>
              </span>
              <span class="fs-item-size">${size}</span>
            </button>
          `;
        })
        .join("");

      list.querySelectorAll(".fs-item").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const p = btn.getAttribute("data-fs-path");
          const isDir = btn.getAttribute("data-fs-dir") === "true";
          if (isDir) {
            await browseFs(p);
          } else {
            closeFsDialog();
            await probePath(p);
          }
        });
      });
    } catch (e) {
      toast(`Could not open folder: ${e.message}`, "error");
    }
  }

  async function openFsDialog() {
    $("fs-dialog").hidden = false;
    await browseFs(state.fsCurrent || state.homeDir || state.workspaceDir || "~");
  }

  function closeFsDialog() {
    $("fs-dialog").hidden = true;
  }

  async function uploadFile(file) {
    if (!file) return;
    state.uploading = true;
    const status = $("upload-status");
    status.hidden = false;
    status.textContent = `Loading ${file.name}…`;
    updateCreateButton();

    try {
      const cps = effectiveCps();
      const resp = await fetch(
        `/api/media/upload?filename=${encodeURIComponent(file.name)}&cps=${encodeURIComponent(cps)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: file,
        }
      );
      const text = await resp.text();
      let data = {};
      try {
        data = text ? JSON.parse(text) : {};
      } catch {
        data = { error: text };
      }
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      state.media = data;
      if (data.is_srt && Array.isArray(data.initial_cues)) {
        state.cues = data.initial_cues;
      }
      status.hidden = true;
      status.textContent = "";
      renderSelectedFile();
    } catch (e) {
      status.hidden = true;
      status.textContent = "";
      toast(`Could not load file: ${e.message}`, "error");
    } finally {
      state.uploading = false;
      updateCreateButton();
    }
  }

  function setMilestoneState(id, mode) {
    const el = $(id);
    if (!el) return;
    el.classList.remove("is-active", "is-done", "is-error");
    const icon = el.querySelector("svg");
    if (mode === "done") {
      el.classList.add("is-done");
      if (icon) icon.hidden = false;
    } else if (mode === "active") {
      el.classList.add("is-active");
      if (icon) icon.hidden = true;
    } else if (mode === "error") {
      el.classList.add("is-error");
      if (icon) icon.hidden = true;
    } else {
      if (icon) icon.hidden = true;
    }
  }

  function stepStatus(ps, id) {
    if (!ps || !Array.isArray(ps.steps)) return "pending";
    const found = ps.steps.find((s) => s.id === id);
    return found ? found.status : "pending";
  }

  function applyPipelineState(ps) {
    if (!ps) return;
    const pct = Math.max(0, Math.min(100, ps.progress_pct || 0));
    state.lastProgressPct = pct;

    $("proc-bar-fill").style.width = `${pct.toFixed(1)}%`;
    $("proc-progressbar").setAttribute("aria-valuenow", String(Math.round(pct)));

    if (Array.isArray(ps.logs) && ps.logs.length > 0) {
      const pre = $("tech-log-pre");
      pre.textContent = ps.logs.join("\n");
      pre.scrollTop = pre.scrollHeight;
    }

    const listenSteps = [
      stepStatus(ps, "audio_decode"),
      stepStatus(ps, "diarize"),
      stepStatus(ps, "whisper_pass1"),
      stepStatus(ps, "gap_rescue"),
    ];
    const transStatus = stepStatus(ps, "translate");
    const shortenStatus = stepStatus(ps, "shorten");

    const translateOn = state.lastTranslateEnabled || transStatus === "active" || transStatus === "done";
    const langName = langLabel(state.lastTargetLang);
    $("ms-translate-label").textContent = `Translating into ${langName}`;
    $("ms-translate").hidden = !translateOn;
    $("ms-polish").hidden = !translateOn || currentSpeedConfig().noShorten;

    const listenDone = listenSteps.every((s) => s === "done" || s === "skipped");
    const listenSkipped = listenSteps.every((s) => s === "skipped");
    const listenActive = listenSteps.some((s) => s === "active");

    $("ms-listen").hidden = listenSkipped;

    if (listenDone && !listenSkipped) setMilestoneState("ms-listen", "done");
    else if (listenActive || (!listenDone && !listenSkipped)) setMilestoneState("ms-listen", "active");
    else setMilestoneState("ms-listen", "pending");

    if (transStatus === "done") setMilestoneState("ms-translate", "done");
    else if (transStatus === "active") setMilestoneState("ms-translate", "active");
    else if (transStatus === "error") setMilestoneState("ms-translate", "error");
    else setMilestoneState("ms-translate", "pending");

    if (shortenStatus === "done") setMilestoneState("ms-polish", "done");
    else if (shortenStatus === "active") setMilestoneState("ms-polish", "active");
    else if (shortenStatus === "error") setMilestoneState("ms-polish", "error");
    else setMilestoneState("ms-polish", "pending");

    const errBanner = $("proc-error-banner");
    const cancelBtn = $("cancel-pipeline-btn");

    if (ps.status === "running") {
      state.pipelineRunning = true;
      errBanner.hidden = true;
      errBanner.textContent = "";
      cancelBtn.textContent = "Cancel";

      if (shortenStatus === "active") {
        $("proc-title").textContent = "Making subtitles easy to read…";
      } else if (transStatus === "active") {
        $("proc-title").textContent = `Translating into ${langName}…`;
      } else if (stepStatus(ps, "diarize") === "active") {
        $("proc-title").textContent = "Identifying different speakers…";
      } else {
        $("proc-title").textContent = "Listening to your video…";
      }
      const elapsed = ps.elapsed_secs || (Date.now() - state.pipelineStartedAt) / 1000;
      $("proc-eta").textContent = fmtEta(pct, elapsed);
    } else if (ps.status === "error") {
      state.pipelineRunning = false;
      $("proc-title").textContent = "Something went wrong";
      $("proc-eta").textContent = "Open technical details below for more information.";
      errBanner.hidden = false;
      errBanner.textContent = ps.error || "The subtitle job did not finish.";
      cancelBtn.textContent = "Back to start";
      $("tech-details-panel").hidden = false;
      $("tech-toggle-btn").setAttribute("aria-expanded", "true");
      $("tech-toggle-label").textContent = "Hide technical details";
    } else if (ps.status === "cancelled") {
      state.pipelineRunning = false;
      errBanner.hidden = true;
      showView("home");
    } else if (ps.status === "done") {
      state.pipelineRunning = false;
      errBanner.hidden = true;
      cancelBtn.textContent = "Back to start";
    }
  }

  function hasAnyTranslation() {
    return state.cues.some((c) => c.translated_text && c.translated_text.trim().length > 0);
  }

  function applySubViewTabState() {
    document.querySelectorAll("[data-sub-view]").forEach((tab) => {
      const active = tab.getAttribute("data-sub-view") === state.subView;
      tab.setAttribute("aria-selected", String(active));
    });
  }

  function renderSubtitleList() {
    const list = $("subtitle-list");
    const query = ($("sub-search").value || "").trim().toLowerCase();
    const anyTrans = hasAnyTranslation();

    if (!anyTrans && state.subView === "both") {
      state.subView = "original";
      applySubViewTabState();
    } else if (!anyTrans && state.subView === "translated") {
      state.subView = "original";
      applySubViewTabState();
    }

    const filtered = state.cues.filter((c) => {
      if (!query) return true;
      const src = (c.source_text || "").toLowerCase();
      const tgt = (c.translated_text || "").toLowerCase();
      return src.includes(query) || tgt.includes(query);
    });

    if (filtered.length === 0) {
      list.innerHTML = `<div class="empty-state">${
        state.cues.length === 0
          ? "No subtitle lines were generated yet."
          : "No lines match your search."
      }</div>`;
      return;
    }

    const showOriginal = state.subView !== "translated";
    const showTranslated = state.subView !== "original";
    const singleCol = !(showOriginal && showTranslated);

    list.innerHTML = filtered
      .map((cue) => {
        const origText = cue.source_text || "";
        const transText = cue.translated_text || "";
        const colsClass = singleCol ? "cue-cols single-col" : "cue-cols";

        const origHtml = showOriginal
          ? `<p class="cue-original" ${
              anyTrans ? "" : `contenteditable="true" data-field="source_text" data-index="${cue.index}"`
            }>${escapeHtml(origText)}</p>`
          : "";

        const transHtml = showTranslated
          ? `<p class="cue-translated" contenteditable="true" data-field="translated_text" data-index="${cue.index}">${escapeHtml(transText)}</p>`
          : "";

        const speedDot = cue.over_budget
          ? `<span class="speed-dot" role="img" aria-label="A bit fast to read" title="A bit fast to read"></span>`
          : "";

        return `
          <article class="cue-card" data-cue-index="${cue.index}">
            <span class="cue-time">${fmtShortTimestamp(cue.start)}</span>
            <div class="${colsClass}">
              ${origHtml}
              ${transHtml}
            </div>
            <div class="cue-speed-cell">${speedDot}</div>
          </article>
        `;
      })
      .join("");

    list.querySelectorAll('[contenteditable="true"]').forEach((el) => {
      el.addEventListener("blur", async () => {
        const index = parseInt(el.getAttribute("data-index"), 10);
        const field = el.getAttribute("data-field");
        const val = el.innerText.replace(/\r\n/g, "\n").trim();
        const cue = state.cues.find((c) => c.index === index);
        if (!cue) return;
        if ((cue[field] || "") === val) return;

        try {
          const updated = await apiJson("/api/subtitles/update", {
            method: "POST",
            body: JSON.stringify({
              index,
              [field]: val,
              cps: effectiveCps(),
            }),
          });
          const pos = state.cues.findIndex((c) => c.index === index);
          if (pos !== -1) state.cues[pos] = updated;
          const card = list.querySelector(`[data-cue-index="${index}"]`);
          const speedCell = card ? card.querySelector(".cue-speed-cell") : null;
          if (speedCell) {
            speedCell.innerHTML = updated.over_budget
              ? `<span class="speed-dot" role="img" aria-label="A bit fast to read" title="A bit fast to read"></span>`
              : "";
          }
        } catch (e) {
          toast(`Could not save edit: ${e.message}`, "error");
        }
      });
    });
  }

  function openReview(filename, savedPath) {
    if (filename) {
      $("review-filename").textContent = filename;
    } else if (state.media) {
      $("review-filename").textContent = state.media.filename;
    }
    const pathToShow = savedPath || state.outputSrtPath || state.sourceSrtPath;
    const savedEl = $("review-saved-path");
    if (savedEl) {
      if (pathToShow) {
        savedEl.textContent = `Saved to ${pathToShow}`;
        savedEl.hidden = false;
      } else {
        savedEl.textContent = "";
        savedEl.hidden = true;
      }
    }
    state.subView = hasAnyTranslation() ? "both" : "original";
    applySubViewTabState();
    $("sub-search").value = "";
    renderSubtitleList();
    showView("review");
  }

  async function startPipeline() {
    if (!state.media) {
      toast("Choose a video, audio, or subtitle file first.");
      return;
    }

    const translateEnabled = state.settings.targetLang !== "none";
    if (state.media.is_srt && !translateEnabled && state.cues.length > 0) {
      openReview(state.media.filename);
      return;
    }

    const speedCfg = currentSpeedConfig();
    state.lastTranslateEnabled = translateEnabled;
    state.lastTargetLang = translateEnabled ? state.settings.targetLang : "ja";
    state.pipelineStartedAt = Date.now();

    const payload = {
      media_path: state.media.path,
      lang: state.settings.sourceLang || "auto",
      whisper_model: state.settings.whisperModel || "ggml-large-v3-turbo-q5_0.bin",
      diarize_enabled: Boolean(state.settings.detectSpeakers),
      speaker_style: state.settings.speakerStyle || "dashes",
      hf_token: state.settings.hfToken ? state.settings.hfToken.trim() : null,
      translate_enabled: translateEnabled,
      target_lang: translateEnabled ? state.settings.targetLang : "ja",
      llm_url: state.defaultLlmUrl,
      llm_model: state.settings.llmModel || "auto",
      cps: speedCfg.cps,
      max_chars: speedCfg.maxChars,
      no_shorten: Boolean(speedCfg.noShorten),
    };

    $("proc-filename").textContent = state.media.filename;
    $("tech-log-pre").textContent = "Starting…";
    $("proc-error-banner").hidden = true;
    showView("processing");

    try {
      const st = await apiJson("/api/pipeline/start", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      applyPipelineState(st);
    } catch (e) {
      showView("home");
      toast(`Could not start: ${e.message}`, "error");
    }
  }

  async function cancelOrBack() {
    if (state.pipelineRunning) {
      try {
        await apiJson("/api/pipeline/cancel", { method: "POST", body: "{}" });
      } catch (e) {
        toast(`Could not cancel: ${e.message}`, "error");
      }
    } else {
      showView("home");
    }
  }

  async function downloadSrt() {
    if (state.cues.length === 0) {
      toast("No subtitles available to download yet.");
      return;
    }
    const anyTrans = hasAnyTranslation();
    const track = state.subView === "original" || !anyTrans ? "source" : "translated";
    try {
      const resp = await fetch("/api/export/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          format: "srt",
          track,
          encoding: "utf8",
          line_ending: "lf",
          include_speaker_dashes: true,
          include_cps_comments: false,
        }),
      });
      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(errText || `HTTP ${resp.status}`);
      }
      const disp = resp.headers.get("Content-Disposition") || "";
      const match = /filename="([^"]+)"/.exec(disp);
      const filename = match ? match[1] : "subtitles.srt";
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (e) {
      toast(`Download failed: ${e.message}`, "error");
    }
  }

  async function refreshModelsAndHardware() {
    try {
      const [modelsRes, telRes] = await Promise.all([
        apiJson("/api/models"),
        apiJson("/api/telemetry"),
      ]);

      const whisperSel = $("dlg-whisper-model");
      const llmSel = $("dlg-llm-model");
      const items = Array.isArray(modelsRes.models) ? modelsRes.models : [];

      const whisperItems = items.filter((m) => m.engine === "whisper");
      if (whisperItems.length > 0) {
        const prev = state.settings.whisperModel;
        whisperSel.innerHTML = whisperItems
          .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.id)}</option>`)
          .join("");
        ensureSelectOption(whisperSel, prev);
        whisperSel.value = prev;
      }

      const llmItems = items.filter((m) => m.engine !== "whisper");
      const prevLlm = state.settings.llmModel;
      llmSel.innerHTML =
        `<option value="auto">Auto (recommended)</option>` +
        llmItems
          .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.id)}</option>`)
          .join("");
      ensureSelectOption(llmSel, prevLlm);
      llmSel.value = prevLlm;

      const dot = $("hw-status-dot");
      const label = $("hw-status-label");
      const spec = $("hw-spec-text");
      const gpu = telRes.gpu || {};
      if (gpu.available) {
        dot.className = "status-dot ready";
        label.textContent = "Local Engine Ready";
        const shortName = String(gpu.name || "GPU")
          .replace("NVIDIA GeForce ", "")
          .replace(" Laptop GPU", "");
        const freeGb = ((gpu.free_mib || 0) / 1024).toFixed(1);
        spec.textContent = `CUDA · ${shortName} · ${freeGb} GB Free`;
      } else {
        dot.className = "status-dot warn";
        label.textContent = "CPU Mode";
        spec.textContent = "No CUDA GPU detected";
      }
    } catch {
      $("hw-status-dot").className = "status-dot";
      $("hw-status-label").textContent = "Status unavailable";
      $("hw-spec-text").textContent = "—";
    }
  }

  function openSettings() {
    syncControlsFromSettings();
    $("settings-dialog").hidden = false;
    refreshModelsAndHardware();
  }

  function closeSettings() {
    $("settings-dialog").hidden = true;
  }

  function maybeShowWelcome() {
    try {
      if (!localStorage.getItem(WELCOMED_KEY)) {
        $("first-use-dialog").hidden = false;
      }
    } catch {
      $("first-use-dialog").hidden = false;
    }
  }

  function dismissWelcome() {
    $("first-use-dialog").hidden = true;
    try {
      localStorage.setItem(WELCOMED_KEY, "1");
    } catch {
      // ignore storage errors
    }
  }

  function connectSse() {
    const es = new EventSource("/api/pipeline/events");
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "pipeline_state") {
          applyPipelineState(msg.state);
        } else if (msg.type === "subtitles_ready") {
          state.cues = msg.cues || [];
          state.outputSrtPath = msg.output_srt_path || null;
          state.sourceSrtPath = msg.source_srt_path || null;
          openReview(null, state.outputSrtPath || state.sourceSrtPath);
        }
      } catch {
        // ignore malformed events
      }
    };
    es.onerror = () => {
      es.close();
      setTimeout(connectSse, 3000);
    };
  }

  function wireEvents() {
    // Brand / load another
    $("brand-home-btn").addEventListener("click", () => {
      if (!state.pipelineRunning) showView("home");
    });
    $("load-another-btn").addEventListener("click", () => {
      clearSelectedFile();
      showView("home");
    });

    // Welcome dialog
    $("accept-first-use-btn").addEventListener("click", dismissWelcome);
    $("close-first-use-btn").addEventListener("click", dismissWelcome);

    // Settings dialog
    $("open-settings-btn").addEventListener("click", openSettings);
    $("close-settings-btn").addEventListener("click", closeSettings);
    $("done-settings-btn").addEventListener("click", closeSettings);
    $("settings-dialog").addEventListener("click", (e) => {
      if (e.target === $("settings-dialog")) closeSettings();
    });

    $("dark-mode-toggle").addEventListener("click", () => {
      applyDarkMode(!state.settings.dark);
      saveSettings();
    });

    $("dlg-whisper-model").addEventListener("change", () => {
      state.settings.whisperModel = $("dlg-whisper-model").value;
      saveSettings();
    });
    $("dlg-llm-model").addEventListener("change", () => {
      state.settings.llmModel = $("dlg-llm-model").value;
      saveSettings();
    });
    $("dlg-reading-speed").addEventListener("change", () => {
      state.settings.speedPreset = $("dlg-reading-speed").value;
      saveSettings();
    });
    $("dlg-hf-token").addEventListener("input", () => {
      state.settings.hfToken = $("dlg-hf-token").value;
      saveSettings();
    });
    $("toggle-token-vis").addEventListener("click", () => {
      const input = $("dlg-hf-token");
      const show = input.type === "password";
      input.type = show ? "text" : "password";
      $("token-eye-open").hidden = show;
      $("token-eye-off").hidden = !show;
    });
    document.querySelectorAll("[data-speaker-style]").forEach((btn) => {
      btn.addEventListener("click", () => {
        applySpeakerStyle(btn.getAttribute("data-speaker-style"));
        saveSettings();
      });
    });
    $("reset-defaults-btn").addEventListener("click", () => {
      state.settings = { ...DEFAULT_SETTINGS };
      syncControlsFromSettings();
      saveSettings();
      toast("Settings reset to defaults");
    });

    // Dropzone & file chooser
    const dz = $("dropzone-card");
    const fi = $("file-input");
    $("choose-file-btn").addEventListener("click", openFsDialog);
    $("close-fs-btn").addEventListener("click", closeFsDialog);
    $("cancel-fs-btn").addEventListener("click", closeFsDialog);
    $("fs-dialog").addEventListener("click", (e) => {
      if (e.target === $("fs-dialog")) closeFsDialog();
    });
    $("fs-up-btn").addEventListener("click", () => {
      if (state.fsParent) browseFs(state.fsParent);
    });
    $("fs-home-btn").addEventListener("click", () => {
      browseFs(state.homeDir || "~");
    });
    $("clear-file-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      clearSelectedFile();
    });
    fi.addEventListener("change", () => {
      if (fi.files && fi.files[0]) uploadFile(fi.files[0]);
      fi.value = "";
    });
    ["dragenter", "dragover"].forEach((ev) => {
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dz.addEventListener(ev, (e) => {
        e.preventDefault();
        dz.classList.remove("drag-over");
      });
    });
    dz.addEventListener("drop", (e) => {
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) uploadFile(f);
    });

    // Home language & speaker controls
    $("video-lang").addEventListener("change", () => {
      state.settings.sourceLang = $("video-lang").value;
      saveSettings();
    });
    $("target-lang").addEventListener("change", () => {
      state.settings.targetLang = $("target-lang").value;
      saveSettings();
      updateCreateButton();
    });
    $("detect-speakers").addEventListener("change", () => {
      state.settings.detectSpeakers = $("detect-speakers").checked;
      saveSettings();
    });
    $("create-subtitles-btn").addEventListener("click", startPipeline);

    // Processing controls
    $("cancel-pipeline-btn").addEventListener("click", cancelOrBack);
    $("tech-toggle-btn").addEventListener("click", () => {
      const btn = $("tech-toggle-btn");
      const panel = $("tech-details-panel");
      const open = panel.hidden;
      panel.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      $("tech-toggle-label").textContent = open
        ? "Hide technical details"
        : "Show technical details";
    });

    // Review controls
    document.querySelectorAll("[data-sub-view]").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.subView = tab.getAttribute("data-sub-view");
        applySubViewTabState();
        renderSubtitleList();
      });
    });
    $("sub-search").addEventListener("input", renderSubtitleList);
    $("download-srt-btn").addEventListener("click", downloadSrt);

    // Escape closes dialogs
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (!$("fs-dialog").hidden) closeFsDialog();
      else if (!$("settings-dialog").hidden) closeSettings();
      else if (!$("first-use-dialog").hidden) dismissWelcome();
    });
  }

  async function init() {
    populateLanguageSelects();
    loadSettings();
    syncControlsFromSettings();
    wireEvents();
    maybeShowWelcome();
    connectSse();

    try {
      const [health, pipeStatus] = await Promise.all([
        apiJson("/api/health"),
        apiJson("/api/pipeline/status"),
      ]);
      if (health.default_llm_url) {
        state.defaultLlmUrl = health.default_llm_url;
      }
      if (health.home_dir) {
        state.homeDir = health.home_dir;
      }
      if (health.workspace_dir) {
        state.workspaceDir = health.workspace_dir;
      }
      if (pipeStatus && pipeStatus.status === "running") {
        $("proc-filename").textContent =
          (health.subtitles && health.subtitles.media_path
            ? health.subtitles.media_path.split("/").pop()
            : null) || "video";
        showView("processing");
        applyPipelineState(pipeStatus);
      } else if (
        health.subtitles &&
        Array.isArray(health.subtitles.cues) &&
        health.subtitles.cues.length > 0
      ) {
        state.cues = health.subtitles.cues;
        state.outputSrtPath = health.subtitles.output_srt_path || null;
        state.sourceSrtPath = health.subtitles.source_srt_path || null;
        const name = health.subtitles.media_path
          ? health.subtitles.media_path.split("/").pop()
          : "subtitles";
        if (health.subtitles.output_srt_path) {
          openReview(name, health.subtitles.output_srt_path);
        }
      }
    } catch {
      // backend still initializing
    }

    refreshModelsAndHardware();
  }

  init();
})();
