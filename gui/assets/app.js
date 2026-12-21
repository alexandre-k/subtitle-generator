(function () {
  "use strict";

  const SPOKEN_LANGS = [
    ["auto", "Auto-detect"],
    ["en", "English (en)"],
    ["ja", "Japanese (ja)"],
    ["fr", "French (fr)"],
    ["es", "Spanish (es)"],
    ["de", "German (de)"],
    ["zh", "Chinese (zh)"],
    ["yue", "Cantonese (yue)"],
    ["ko", "Korean (ko)"],
    ["pt", "Portuguese (pt)"],
    ["it", "Italian (it)"],
    ["ru", "Russian (ru)"],
    ["ar", "Arabic (ar)"],
    ["hi", "Hindi (hi)"],
    ["th", "Thai (th)"],
    ["vi", "Vietnamese (vi)"],
    ["km", "Khmer (km)"],
    ["id", "Indonesian (id)"],
    ["nl", "Dutch (nl)"],
    ["pl", "Polish (pl)"],
    ["tr", "Turkish (tr)"],
    ["uk", "Ukrainian (uk)"],
    ["sv", "Swedish (sv)"],
    ["da", "Danish (da)"],
    ["no", "Norwegian (no)"],
    ["fi", "Finnish (fi)"],
    ["cs", "Czech (cs)"],
    ["el", "Greek (el)"],
    ["he", "Hebrew (he)"],
    ["fa", "Persian (fa)"],
    ["ro", "Romanian (ro)"],
    ["hu", "Hungarian (hu)"],
    ["tl", "Tagalog (tl)"],
    ["ms", "Malay (ms)"],
    ["bn", "Bengali (bn)"],
    ["ta", "Tamil (ta)"],
    ["ur", "Urdu (ur)"],
  ];

  const TARGET_LANGS = [
    ["ja", "Japanese (ja)"],
    ["en", "English (en)"],
    ["zh", "Simplified Chinese (zh)"],
    ["zh-TW", "Traditional Chinese (zh-TW)"],
    ["ko", "Korean (ko)"],
    ["fr", "French (fr)"],
    ["es", "Spanish (es)"],
    ["de", "German (de)"],
    ["pt", "Portuguese (pt)"],
    ["it", "Italian (it)"],
    ["ru", "Russian (ru)"],
    ["th", "Thai (th)"],
    ["vi", "Vietnamese (vi)"],
    ["km", "Khmer (km)"],
    ["hi", "Hindi (hi)"],
    ["ar", "Arabic (ar)"],
    ["id", "Indonesian (id)"],
    ["nl", "Dutch (nl)"],
    ["pl", "Polish (pl)"],
    ["tr", "Turkish (tr)"],
    ["uk", "Ukrainian (uk)"],
  ];

  const CJK_CODES = new Set(["ja", "zh", "zh-tw", "ko"]);

  const state = {
    workspaceDir: "",
    homeDir: "",
    defaultLlmUrl: "http://127.0.0.1:9931/v1",
    media: null,
    rttmPath: null,
    rangeMode: "full",
    rangeEndMode: "duration",
    device: "gpu",
    speakerStyle: "dashes",
    cues: [],
    viewMode: "both",
    warnOnly: false,
    models: [],
    modelFilter: "all",
    exportFormat: "srt",
    exportTrack: "bilingual",
    exportEol: "lf",
    fsPurpose: "media",
    fsFilter: "media",
    fsCurrent: "",
    fsParent: null,
    pipelineRunning: false,
    pipelineStartedAt: 0,
    elapsedTimerId: null,
    telemetry: null,
    downloadProgress: {},
  };

  const $ = (id) => document.getElementById(id);

  function toast(msg, kind = "") {
    const box = $("toast-container");
    const el = document.createElement("div");
    el.className = "toast" + (kind ? " " + kind : "");
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  function fmtBytes(bytes) {
    if (bytes == null || isNaN(bytes)) return "—";
    if (bytes >= 1e9) return (bytes / 1e9).toFixed(2) + " GB";
    if (bytes >= 1e6) return (bytes / 1e6).toFixed(1) + " MB";
    if (bytes >= 1e3) return (bytes / 1e3).toFixed(1) + " KB";
    return bytes + " B";
  }

  function fmtElapsed(secs) {
    const s = Math.max(0, secs);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    return String(m).padStart(2, "0") + ":" + rem.toFixed(1).padStart(4, "0");
  }

  function parseTimeSpec(raw) {
    if (!raw) return 0;
    const s = String(raw).trim();
    if (s.includes(":")) {
      const parts = s.replace(",", ".").split(":").map(Number);
      if (parts.some(isNaN)) return 0;
      if (parts.length === 2) return parts[0] * 60 + parts[1];
      if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    }
    if (/^\d+(\.\d+)?$/.test(s)) return parseFloat(s);
    let total = 0;
    const re = /(\d+(?:\.\d+)?)\s*(h|m|s|ms)/gi;
    let m;
    while ((m = re.exec(s)) !== null) {
      const v = parseFloat(m[1]);
      const u = m[2].toLowerCase();
      if (u === "h") total += v * 3600;
      else if (u === "m") total += v * 60;
      else if (u === "s") total += v;
      else if (u === "ms") total += v / 1000;
    }
    return total;
  }

  function fmtClockShort(secs) {
    const total = Math.max(0, Math.round(secs));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function getSwitch(id) {
    const el = $(id);
    return el ? el.getAttribute("aria-checked") === "true" : false;
  }

  function setSwitch(id, val) {
    const el = $(id);
    if (el) el.setAttribute("aria-checked", val ? "true" : "false");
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

  function savePrefs() {
    try {
      localStorage.setItem(
        "subs_rs_studio_prefs",
        JSON.stringify({
          lang: $("spoken-lang").value,
          target_lang: $("target-lang").value,
          llm_url: $("llm-url").value,
          auto_unload: getSwitch("sw-auto-unload"),
          pause_llm: getSwitch("sw-pause-llm"),
          unload_after: getSwitch("sw-unload-after"),
          threads: $("whisper-threads").value,
          speaker_style: state.speakerStyle,
        })
      );
    } catch {
      // ignore quota errors
    }
  }

  function loadPrefs() {
    try {
      const raw = localStorage.getItem("subs_rs_studio_prefs");
      if (!raw) return;
      const p = JSON.parse(raw);
      if (p.lang) $("spoken-lang").value = p.lang;
      if (p.target_lang) $("target-lang").value = p.target_lang;
      if (p.llm_url) $("llm-url").value = p.llm_url;
      if (typeof p.auto_unload === "boolean") setSwitch("sw-auto-unload", p.auto_unload);
      if (typeof p.pause_llm === "boolean") setSwitch("sw-pause-llm", p.pause_llm);
      if (typeof p.unload_after === "boolean") setSwitch("sw-unload-after", p.unload_after);
      if (p.threads) {
        $("whisper-threads").value = p.threads;
        updateThreadsLabel();
      }
      if (p.speaker_style) setSpeakerStyle(p.speaker_style);
    } catch {
      // ignore invalid prefs
    }
  }

  function populateLanguageSelects() {
    const srcSel = $("spoken-lang");
    srcSel.innerHTML = SPOKEN_LANGS.map(([code, name]) => `<option value="${code}">${name}</option>`).join("");
    srcSel.value = "auto";

    const tgtSel = $("target-lang");
    tgtSel.innerHTML = TARGET_LANGS.map(([code, name]) => `<option value="${code}">${name}</option>`).join("");
    tgtSel.value = "ja";
  }

  function updateReadingSpeedLabel() {
    const cps = parseFloat($("reading-speed").value);
    const tgt = $("target-lang").value.toLowerCase();
    const override = $("target-max-chars").value.trim();
    const chars = override ? parseInt(override, 10) : CJK_CODES.has(tgt) ? 18 : 36;
    $("reading-speed-val").textContent = `${cps.toFixed(1)} cps · ${chars} chars/line`;
  }

  function updateThreadsLabel() {
    const n = parseInt($("whisper-threads").value, 10);
    const note = n <= 4 ? "cool default on GPU" : n <= 8 ? "balanced" : "high CPU load";
    $("whisper-threads-val").textContent = `${n} thread${n === 1 ? "" : "s"} (${note})`;
  }

  function setSpeakerStyle(style) {
    state.speakerStyle = style;
    document.querySelectorAll("[data-speaker-style]").forEach((btn) => {
      const active = btn.getAttribute("data-speaker-style") === style;
      btn.setAttribute("aria-pressed", String(active));
      btn.style.borderColor = active ? "var(--color-indigo-accent)" : "var(--color-border)";
      btn.style.background = active ? "var(--color-surface-elevated)" : "var(--color-surface-muted)";
      btn.style.color = active ? "var(--color-on-surface-elevated)" : "var(--color-on-surface-muted)";
    });
  }

  function updateTimeline() {
    const total = state.media && state.media.duration_secs ? state.media.duration_secs : 7200;
    const startSec = parseTimeSpec($("range-start").value);
    const limitVal = parseTimeSpec($("range-limit").value);
    const endSec = state.rangeEndMode === "end" ? limitVal : startSec + limitVal;
    const clampedStart = Math.max(0, Math.min(startSec, total));
    const clampedEnd = Math.max(clampedStart, Math.min(endSec, total));
    const leftPct = total > 0 ? (clampedStart / total) * 100 : 0;
    const widthPct = total > 0 ? ((clampedEnd - clampedStart) / total) * 100 : 10;

    const win = $("timeline-window");
    win.style.left = `${leftPct.toFixed(2)}%`;
    win.style.width = `${Math.max(1.5, widthPct).toFixed(2)}%`;
    $("timeline-active-label").textContent = `Active: ${fmtClockShort(clampedStart)} – ${fmtClockShort(clampedEnd)}`;
    $("timeline-total-label").textContent = state.media && state.media.duration_secs ? fmtClockShort(total) : "--:--:--";
  }

  function renderMediaInfo(info) {
    state.media = info;
    $("loaded-file-chip").hidden = false;
    $("loaded-file-name").textContent = info.filename;
    const sizeText = fmtBytes(info.file_size);
    const extra = info.is_srt ? "SRT input" : info.audio_tracks.length ? `${info.audio_tracks.length} audio track(s)` : "Media";
    $("loaded-file-meta").textContent = `${info.duration_display} · ${extra} · ${sizeText}`;

    const trackField = $("audio-track-field");
    const trackSel = $("audio-track");
    if (!info.is_srt && info.audio_tracks && info.audio_tracks.length > 0) {
      trackField.hidden = false;
      trackSel.innerHTML = info.audio_tracks.map((t) => `<option value="${t.index}">${t.label}</option>`).join("");
    } else {
      trackField.hidden = true;
      trackSel.innerHTML = "";
    }

    if (info.companion_rttm && !state.rttmPath) {
      state.rttmPath = info.companion_rttm;
      $("rttm-chip").hidden = false;
      $("rttm-name").textContent = info.companion_rttm.split("/").pop();
      setSwitch("sw-diarize", true);
    }

    const compBox = $("companion-box");
    const hasComp = Boolean(info.companion_srt || (info.companion_translated && info.companion_translated.length > 0));
    compBox.hidden = !hasComp;

    if (info.is_srt && info.initial_cues) {
      state.cues = info.initial_cues;
      renderCues();
      setSwitch("sw-translate", true);
    }

    updateTimeline();
  }

  async function probePath(path) {
    try {
      const cps = parseFloat($("reading-speed").value) || 6.0;
      const info = await apiJson("/api/media/probe", {
        method: "POST",
        body: JSON.stringify({ path, cps }),
      });
      renderMediaInfo(info);
      toast(`Loaded ${info.filename}`, "success");
    } catch (e) {
      toast(`Could not load media: ${e.message}`, "error");
    }
  }

  async function uploadFile(file) {
    const label = $("dropzone-label");
    const prevText = label ? label.textContent : "";
    if (label) label.textContent = `Loading ${file.name}...`;
    try {
      const cps = parseFloat($("reading-speed").value) || 6.0;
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
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      renderMediaInfo(data);
      toast(`Loaded ${data.filename}`, "success");
    } catch (e) {
      toast(`Upload failed: ${e.message}`, "error");
    } finally {
      if (label) label.textContent = prevText || "Drop video, audio, or .srt";
    }
  }

  function renderCues() {
    const tbody = $("cue-tbody");
    const empty = $("cue-empty-state");
    const query = $("cue-search").value.trim().toLowerCase();
    const targetCps = parseFloat($("reading-speed").value) || 6.0;

    let overCount = 0;
    state.cues.forEach((c) => {
      if (c.cps > targetCps + 0.05) overCount++;
    });

    const filtered = state.cues.filter((c) => {
      if (state.warnOnly && c.cps <= targetCps + 0.05) return false;
      if (!query) return true;
      const hay = `${c.index} ${c.start_tc} ${c.end_tc} ${c.source_text || ""} ${c.translated_text || ""}`.toLowerCase();
      return hay.includes(query);
    });

    if (state.cues.length === 0) {
      tbody.innerHTML = "";
      empty.hidden = false;
      $("cue-count-pill").textContent = "0 cues";
      $("cue-warn-pill").hidden = true;
      return;
    }

    empty.hidden = true;
    const firstTc = state.cues[0].start_tc.slice(0, 8);
    const lastTc = state.cues[state.cues.length - 1].end_tc.slice(0, 8);
    $("cue-count-pill").textContent = `${state.cues.length} cues · ${firstTc} – ${lastTc}`;

    const warnPill = $("cue-warn-pill");
    if (overCount > 0) {
      warnPill.hidden = false;
      $("cue-warn-text").textContent = `${overCount} cue${overCount === 1 ? "" : "s"} > ${targetCps.toFixed(1)} cps`;
    } else {
      warnPill.hidden = true;
      state.warnOnly = false;
      warnPill.setAttribute("aria-pressed", "false");
    }

    tbody.innerHTML = filtered
      .map((c) => {
        const isOver = c.cps > targetCps + 0.05;
        const speedCls = isOver ? "pill-warning" : "pill-success";
        const rowCls = c.is_dashed ? "row-highlight" : "";
        const idxCls = c.is_dashed ? "cyan" : "";
        const srcHtml = escapeHtml(c.source_text || "");
        const tgtHtml = escapeHtml(c.translated_text || "");
        const hideSrc = state.viewMode === "translated" ? "hidden" : "";
        const hideTgt = state.viewMode === "source" ? "hidden" : "";

        return `
          <tr class="${rowCls}" data-cue-index="${c.index}">
            <td class="cue-idx ${idxCls}">${c.index}</td>
            <td class="tc">${c.start_tc} --&gt; ${c.end_tc}</td>
            <td data-col="source" ${hideSrc}>
              <div class="editable-cell" contenteditable="true" data-field="source_text" data-index="${c.index}">${srcHtml}</div>
            </td>
            <td data-col="translated" ${hideTgt} style="color:var(--color-on-surface-elevated);">
              <div class="editable-cell" contenteditable="true" data-field="translated_text" data-index="${c.index}">${tgtHtml}</div>
            </td>
            <td style="text-align:right; white-space:nowrap;">
              <span class="pill pill-sm ${speedCls}">${c.cps.toFixed(1)} cps</span>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll(".editable-cell").forEach((el) => {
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
              cps: parseFloat($("reading-speed").value) || 6.0,
            }),
          });
          const pos = state.cues.findIndex((c) => c.index === index);
          if (pos !== -1) state.cues[pos] = updated;
          renderCues();
        } catch (e) {
          toast(`Update failed: ${e.message}`, "error");
        }
      });
    });
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function stepStatusIcon(status) {
    if (status === "done") {
      return '<svg class="icon icon-sm" style="color:var(--color-success);" viewBox="0 0 24 24"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>';
    }
    if (status === "active") {
      return '<svg class="icon icon-sm cyan" viewBox="0 0 24 24"><polyline points="23 4 23 10 17 10"></polyline><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path></svg>';
    }
    if (status === "error") {
      return '<svg class="icon icon-sm" style="color:var(--color-error);" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line></svg>';
    }
    return '<span style="font-size:11px; color:var(--color-outline);">·</span>';
  }

  function applyPipelineState(ps) {
    if (!ps) return;
    $("pipeline-progress-fill").style.width = `${Math.max(0, Math.min(100, ps.progress_pct || 0))}%`;
    $("vram-handoff-label").textContent = ps.vram_handoff || "VRAM Free";
    if (ps.command_preview) {
      $("cli-command-preview").textContent = ps.command_preview;
    }
    if (Array.isArray(ps.steps)) {
      ps.steps.forEach((step) => {
        const card = document.querySelector(`[data-step="${step.id}"]`);
        if (!card) return;
        card.className = "step-card " + (step.status || "pending");
        const iconEl = card.querySelector(".step-icon");
        if (iconEl) iconEl.innerHTML = stepStatusIcon(step.status);
        const detailEl = card.querySelector(".step-detail");
        if (detailEl) detailEl.textContent = step.detail || "—";
      });
    }
    if (Array.isArray(ps.logs) && ps.logs.length > 0) {
      const box = $("pipeline-log-box");
      box.textContent = ps.logs.join("\n");
      box.scrollTop = box.scrollHeight;
    }

    const running = ps.status === "running";
    state.pipelineRunning = running;
    $("btn-generate").disabled = running;
    $("btn-cancel").hidden = !running;

    if (running) {
      if (!state.elapsedTimerId) {
        state.pipelineStartedAt = Date.now() - (ps.elapsed_secs || 0) * 1000;
        state.elapsedTimerId = setInterval(() => {
          $("elapsed-timer").textContent = fmtElapsed((Date.now() - state.pipelineStartedAt) / 1000);
        }, 100);
      }
    } else {
      if (state.elapsedTimerId) {
        clearInterval(state.elapsedTimerId);
        state.elapsedTimerId = null;
      }
      $("elapsed-timer").textContent = fmtElapsed(ps.elapsed_secs || 0);
      if (ps.status === "error" && ps.error) {
        toast(`Pipeline error: ${ps.error}`, "error");
      }
    }
  }

  function buildPipelinePayload() {
    const srcMaxRaw = $("source-max-chars").value.trim();
    const tgtMaxRaw = $("target-max-chars").value.trim();
    const limitRaw = $("range-limit").value.trim();
    return {
      media_path: state.media ? state.media.path : "",
      audio_stream: $("audio-track").value !== "" ? parseInt($("audio-track").value, 10) : null,
      range_mode: state.rangeMode,
      start: $("range-start").value.trim() || null,
      range_end_mode: state.rangeEndMode,
      duration: state.rangeEndMode === "duration" ? limitRaw || null : null,
      end: state.rangeEndMode === "end" ? limitRaw || null : null,
      lang: $("spoken-lang").value,
      whisper_model: $("whisper-model").value || "ggml-large-v3-turbo-q5_0.bin",
      cpu: state.device === "cpu",
      whisper_translate: getSwitch("sw-whisper-translate"),
      normalize_audio: getSwitch("sw-normalize"),
      pass2_rescue: getSwitch("sw-rescue"),
      min_gap: parseFloat($("min-gap").value) || 8.0,
      beam_size: parseInt($("beam-size").value, 10) || 1,
      no_speech_thold: parseFloat($("no-speech-thold").value) || 0.8,
      logprob_thold: parseFloat($("logprob-thold").value) || -1.5,
      source_max_chars: srcMaxRaw ? parseInt(srcMaxRaw, 10) : null,
      max_chars: tgtMaxRaw ? parseInt(tgtMaxRaw, 10) : null,
      max_lines: parseInt($("max-lines").value, 10) || 2,
      max_secs: parseFloat($("max-secs").value) || 4.5,
      cue_gap: parseFloat($("cue-gap").value) || 0.45,
      turn_gap: parseFloat($("turn-gap").value) || 0.25,
      threads: parseInt($("whisper-threads").value, 10) || 4,
      diarize_enabled: getSwitch("sw-diarize"),
      rttm_path: state.rttmPath,
      diarize_backend: $("diarize-backend").value,
      diarize_device: $("diarize-device").value,
      min_speakers: parseInt($("min-speakers").value, 10) || null,
      max_speakers: parseInt($("max-speakers").value, 10) || null,
      speaker_style: state.speakerStyle,
      hf_token: $("hf-token").value.trim() || null,
      translate_enabled: getSwitch("sw-translate"),
      target_lang: $("target-lang").value,
      llm_url: $("llm-url").value.trim() || state.defaultLlmUrl,
      llm_key: $("llm-key").value.trim() || null,
      llm_model: $("trans-model").value || "auto",
      shorten_model: $("shorten-model").value || "auto",
      cps: parseFloat($("reading-speed").value) || null,
      no_shorten: getSwitch("sw-no-shorten"),
      no_unload_llm: !getSwitch("sw-auto-unload"),
      pause_llm: getSwitch("sw-pause-llm"),
      unload_llm_after: getSwitch("sw-unload-after"),
    };
  }

  async function startPipeline() {
    if (!state.media) {
      toast("Select a video, audio, or .srt file first.", "warning");
      return;
    }
    savePrefs();
    $("log-drawer-wrap").hidden = false;
    try {
      const st = await apiJson("/api/pipeline/start", {
        method: "POST",
        body: JSON.stringify(buildPipelinePayload()),
      });
      applyPipelineState(st);
      toast("Pipeline started", "success");
    } catch (e) {
      toast(`Failed to start: ${e.message}`, "error");
    }
  }

  async function cancelPipeline() {
    try {
      await apiJson("/api/pipeline/cancel", { method: "POST", body: "{}" });
      toast("Stopping pipeline...", "warning");
    } catch (e) {
      toast(`Cancel failed: ${e.message}`, "error");
    }
  }

  async function refreshTelemetry() {
    try {
      const llmUrl = encodeURIComponent($("llm-url").value.trim() || state.defaultLlmUrl);
      const snap = await apiJson(`/api/telemetry?llm_url=${llmUrl}`);
      state.telemetry = snap;
      const g = snap.gpu;
      const l = snap.llm;

      // Top header pills
      if (g.available) {
        const shortName = g.name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "");
        const freeGb = (g.free_mib / 1024).toFixed(1);
        const stateText = g.lock_held ? "VRAM Locked" : `${freeGb} GB Free`;
        $("gpu-pill-text").textContent = `CUDA · ${shortName} · ${stateText}`;
        $("gpu-dot").className = "status-dot " + (g.lock_held ? "warning" : "cyan");
      } else {
        $("gpu-pill-text").textContent = "CPU Only";
        $("gpu-dot").className = "status-dot";
      }

      if (l.connected) {
        $("llm-pill").className = "pill pill-success";
        $("llm-dot").className = "status-dot success";
        const active = l.running_models.length > 0 ? l.running_models[0] : "Connected";
        $("llm-pill-text").textContent = `llama-swap · ${active}`;
      } else {
        $("llm-pill").className = "pill";
        $("llm-dot").className = "status-dot error";
        $("llm-pill-text").textContent = "llama-swap · Offline";
      }

      // Models & VRAM page
      $("vram-gpu-subtitle").textContent = `Configure GPU memory handoff between Whisper and llama-swap on ${g.name}.`;
      const hostPart = l.root_url.replace(/^https?:\/\//, "");
      $("llm-host-badge").textContent = hostPart;
      $("llm-host-badge").className = "mono " + (l.connected ? "success-text" : "error-text");

      if (g.available && g.total_mib > 0) {
        const totGb = (g.total_mib / 1024).toFixed(2);
        const usedGb = (g.used_mib / 1024).toFixed(2);
        const freeGb = (g.free_mib / 1024).toFixed(2);
        $("vram-summary-pill").textContent = `${totGb} GB Total · ${usedGb} GB Used · ${freeGb} GB Free`;
        $("vram-seg-used").style.width = `${Math.min(100, (g.used_mib / g.total_mib) * 100).toFixed(1)}%`;
        $("vram-used-label").textContent = `Used · ${usedGb} GB`;
        $("vram-free-label").textContent = `Available Headroom · ${freeGb} GB`;
        $("vram-temp-label").textContent = `Temp / Util · ${g.temp_c ?? "—"}°C · ${g.util_pct ?? "—"}%`;
        $("gpu-driver-badge").textContent = `Driver ${g.driver_version}`;
      } else {
        $("vram-summary-pill").textContent = "No NVIDIA GPU detected";
        $("vram-seg-used").style.width = "0%";
        $("gpu-driver-badge").textContent = "CPU";
      }

      $("vram-active-label").textContent =
        l.running_models.length > 0 ? `Active: ${l.running_models.join(", ")}` : "Active: None (VRAM Free)";
      $("gpu-lock-status").textContent = g.lock_held ? "Locked (Job Active)" : "Free";
      $("gpu-lock-status").className = "pill pill-sm " + (g.lock_held ? "pill-warning" : "pill-success");
      $("gpu-lock-path").textContent = g.lock_path;
      $("cache-dir-pill").textContent = `${snap.whisper_cache_dir} · ${fmtBytes(snap.total_cache_bytes)}`;
    } catch {
      // ignore transient poll failures
    }
  }

  function populateModelDropdowns() {
    const prevW = $("whisper-model").value;
    const prevT = $("trans-model").value;
    const prevS = $("shorten-model").value;

    const whisperReady = state.models.filter((m) => m.engine === "whisper" && m.status !== "not_downloaded");
    $("whisper-model").innerHTML =
      whisperReady.length > 0
        ? whisperReady.map((m) => `<option value="${m.id}">${m.id}</option>`).join("")
        : '<option value="ggml-large-v3-turbo-q5_0.bin">ggml-large-v3-turbo-q5_0.bin</option>';
    if (prevW && [...$("whisper-model").options].some((o) => o.value === prevW)) {
      $("whisper-model").value = prevW;
    }

    const llms = state.models.filter((m) => m.engine === "llm" && m.role !== "Utility / Vision");
    $("trans-model").innerHTML =
      '<option value="auto">Auto-pick from server</option>' +
      llms.map((m) => `<option value="${m.id}">${m.id}</option>`).join("");
    if (prevT && [...$("trans-model").options].some((o) => o.value === prevT)) {
      $("trans-model").value = prevT;
    }

    const chats = llms.filter((m) => m.role === "Translation & Shortening");
    $("shorten-model").innerHTML =
      '<option value="auto">Auto-pick chat model</option>' +
      chats.map((m) => `<option value="${m.id}">${m.id}</option>`).join("");
    if (prevS && [...$("shorten-model").options].some((o) => o.value === prevS)) {
      $("shorten-model").value = prevS;
    }
  }

  function renderModelTable() {
    const tbody = $("model-tbody");
    const filtered = state.models.filter((m) => state.modelFilter === "all" || m.engine === state.modelFilter);

    tbody.innerHTML = filtered
      .map((m) => {
        const dl = state.downloadProgress[m.id];
        let badge = '<span class="pill pill-sm">Ready</span>';
        let idCls = "";
        let actionHtml = "";

        if (m.status === "active") {
          badge = '<span class="pill pill-sm pill-success">Active in VRAM</span>';
          idCls = "cyan";
          actionHtml = `<button type="button" class="btn btn-sm btn-ghost" data-model-action="unload" data-model-id="${m.id}">Unload</button>`;
        } else if (m.status === "partial_offload") {
          badge = '<span class="pill pill-sm pill-warning">Partial CPU Offload</span>';
          actionHtml = `<button type="button" class="btn btn-sm" data-model-action="load" data-model-id="${m.id}">Load</button>`;
        } else if (m.status === "not_downloaded") {
          badge = dl
            ? `<span class="pill pill-sm pill-primary">Downloading ${dl.pct.toFixed(0)}%</span>`
            : '<span class="pill pill-sm muted">Not Downloaded</span>';
          actionHtml = `<button type="button" class="btn btn-sm btn-primary" data-model-action="download" data-model-id="${m.id}" ${dl ? "disabled" : ""}>Download</button>`;
        } else if (m.engine === "whisper") {
          badge = '<span class="pill pill-sm">Ready (Unloaded)</span>';
          actionHtml = `<button type="button" class="btn btn-sm" data-model-action="verify" data-model-id="${m.id}">Verify</button>`;
        } else {
          badge = '<span class="pill pill-sm">Ready (Swappable)</span>';
          actionHtml = `<button type="button" class="btn btn-sm" data-model-action="load" data-model-id="${m.id}">Load</button>`;
        }

        const extraMeta = m.ctx_size
          ? `<div class="mono muted" style="font-size:11px;">ctx ${m.ctx_size}${m.kv_quant ? " · " + m.kv_quant : ""}${m.ttl_secs ? " · ttl " + m.ttl_secs + "s" : ""}</div>`
          : "";

        return `
          <tr class="${m.status === "active" ? "row-highlight" : ""}">
            <td>
              <div class="mono ${idCls}" style="font-weight:500;">${escapeHtml(m.id)}</div>
              ${extraMeta}
            </td>
            <td>${escapeHtml(m.role)}</td>
            <td class="mono muted">${escapeHtml(m.quant)}</td>
            <td class="mono tabular">${fmtBytes(m.disk_bytes)} / ${fmtBytes(m.est_vram_bytes)}</td>
            <td>${badge}</td>
            <td style="text-align:right;">${actionHtml}</td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("[data-model-action]").forEach((btn) => {
      btn.addEventListener("click", () => handleModelAction(btn.getAttribute("data-model-action"), btn.getAttribute("data-model-id")));
    });
  }

  async function refreshModels() {
    try {
      const llmUrl = encodeURIComponent($("llm-url").value.trim() || state.defaultLlmUrl);
      const res = await apiJson(`/api/models?llm_url=${llmUrl}`);
      state.models = res.models || [];
      populateModelDropdowns();
      renderModelTable();
    } catch (e) {
      toast(`Failed to load models: ${e.message}`, "error");
    }
  }

  async function handleModelAction(action, modelId) {
    const llm_url = $("llm-url").value.trim() || state.defaultLlmUrl;
    const llm_key = $("llm-key").value.trim() || null;
    try {
      if (action === "verify") {
        const res = await apiJson("/api/models/whisper/verify", {
          method: "POST",
          body: JSON.stringify({ model_id: modelId }),
        });
        toast(res.message, res.valid ? "success" : "error");
      } else if (action === "download") {
        state.downloadProgress[modelId] = { pct: 0 };
        renderModelTable();
        await apiJson("/api/models/whisper/download", {
          method: "POST",
          body: JSON.stringify({ model_id: modelId }),
        });
        toast(`Downloading ${modelId}...`, "");
      } else if (action === "load") {
        toast(`Loading ${modelId}...`, "");
        const res = await apiJson("/api/models/llm/load", {
          method: "POST",
          body: JSON.stringify({ model_id: modelId, llm_url, llm_key }),
        });
        toast(res.message, "success");
        await refreshTelemetry();
        await refreshModels();
      } else if (action === "unload") {
        const res = await apiJson("/api/models/llm/unload", {
          method: "POST",
          body: JSON.stringify({ llm_url, llm_key }),
        });
        toast(res.message, "success");
        await refreshTelemetry();
        await refreshModels();
      }
    } catch (e) {
      toast(`${action} failed: ${e.message}`, "error");
    }
  }

  function exportPayload() {
    return {
      format: state.exportFormat,
      track: state.exportTrack,
      encoding: $("export-encoding").value,
      line_ending: state.exportEol,
      include_speaker_dashes: getSwitch("sw-export-dashes"),
      include_cps_comments: getSwitch("sw-export-cps"),
      filename: $("export-filename").value.trim() || null,
    };
  }

  async function updateExportPreview(updateFilename = false) {
    try {
      const payload = exportPayload();
      const res = await apiJson("/api/export/preview", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (updateFilename && res.suggested_filename) {
        $("export-filename").value = res.suggested_filename;
      }
      const names = { srt: "SubRip (.srt)", ass: "Styled SSA (.ass)", vtt: "WebVTT (.vtt)", txt: "Transcript (.txt)" };
      const encs = { utf8: "UTF-8", utf8_bom: "UTF-8 BOM", shift_jis: "Shift-JIS" };
      $("export-preview-badge").textContent = `${names[state.exportFormat]} · ${encs[payload.encoding]}`;
      $("export-preview").textContent = res.preview_text || "No subtitles loaded yet.";
      $("export-size-label").textContent = `${res.cue_count} cues · ${fmtBytes(res.byte_len)}`;
      $("export-modal-subtitle").textContent = `${state.media ? state.media.filename : "Workspace"} · ${res.cue_count} cues`;
    } catch (e) {
      toast(`Preview failed: ${e.message}`, "error");
    }
  }

  async function openFsModal(purpose, filter) {
    state.fsPurpose = purpose;
    state.fsFilter = filter;
    $("fs-filter-badge").textContent = filter;
    $("fs-modal").hidden = false;
    await browseFs(state.fsCurrent || state.workspaceDir || state.homeDir);
  }

  async function browseFs(path) {
    try {
      const res = await apiJson(
        `/api/fs/list?path=${encodeURIComponent(path || "")}&filter=${encodeURIComponent(state.fsFilter)}`
      );
      state.fsCurrent = res.current;
      state.fsParent = res.parent;
      $("fs-current-path").textContent = res.current;
      $("btn-fs-up").disabled = !res.parent;

      const list = $("fs-list");
      if (!res.entries.length) {
        list.innerHTML = '<div style="padding:20px; text-align:center;" class="muted">No matching files in this directory.</div>';
        return;
      }
      list.innerHTML = res.entries
        .map((e) => {
          const badge = e.is_dir ? "DIR" : fmtBytes(e.size);
          const color = e.is_dir ? "cyan" : e.kind === "srt" ? "success-text" : "muted";
          return `
            <button type="button" class="fs-item" data-fs-path="${escapeHtml(e.path)}" data-fs-dir="${e.is_dir}">
              <span class="fs-item-left">
                <span class="mono ${color}" style="font-size:11px; width:34px;">${e.is_dir ? "[/]" : e.kind.toUpperCase().slice(0, 3)}</span>
                <span class="fs-item-name">${escapeHtml(e.name)}</span>
              </span>
              <span class="mono muted tabular" style="font-size:11px;">${badge}</span>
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
            $("fs-modal").hidden = true;
            if (state.fsPurpose === "media") {
              await probePath(p);
            } else if (state.fsPurpose === "rttm") {
              state.rttmPath = p;
              $("rttm-chip").hidden = false;
              $("rttm-name").textContent = p.split("/").pop();
              setSwitch("sw-diarize", true);
              toast(`Attached RTTM: ${p.split("/").pop()}`, "success");
            } else if (state.fsPurpose === "srt") {
              const res = await apiJson("/api/subtitles/load", {
                method: "POST",
                body: JSON.stringify({
                  source_path: p,
                  target_lang: $("target-lang").value,
                  cps: parseFloat($("reading-speed").value) || 6.0,
                }),
              });
              state.cues = res.cues || [];
              renderCues();
              toast(`Loaded ${res.count} cues`, "success");
            }
          }
        });
      });
    } catch (e) {
      toast(`Browse failed: ${e.message}`, "error");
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
          renderCues();
          toast(`Loaded ${state.cues.length} generated subtitles`, "success");
          refreshTelemetry();
          refreshModels();
        } else if (msg.type === "download_progress") {
          if (msg.done) {
            delete state.downloadProgress[msg.model_id];
            if (msg.error) toast(`Download failed: ${msg.error}`, "error");
            else toast(`Downloaded ${msg.model_id}`, "success");
            refreshModels();
          } else {
            state.downloadProgress[msg.model_id] = { pct: msg.pct };
            renderModelTable();
          }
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
    // Nav tabs
    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-nav");
        document.querySelectorAll("[data-nav]").forEach((b) => {
          if (b === btn) b.setAttribute("aria-current", "page");
          else b.removeAttribute("aria-current");
        });
        $("view-workspace").hidden = target !== "workspace";
        $("view-models").hidden = target !== "models";
        if (target === "models") {
          refreshTelemetry();
          refreshModels();
        }
      });
    });

    // Collapsible headers
    document.querySelectorAll("[data-collapse]").forEach((trigger) => {
      trigger.addEventListener("click", () => {
        const id = trigger.getAttribute("data-collapse");
        const body = $(id);
        if (!body) return;
        const hidden = !body.hidden;
        body.hidden = hidden;
        const chev = trigger.querySelector(".collapse-chevron");
        if (chev) chev.classList.toggle("collapsed", hidden);
      });
    });

    // Generic switch toggling
    document.querySelectorAll('button[role="switch"]').forEach((sw) => {
      sw.addEventListener("click", (e) => {
        e.stopPropagation();
        const next = sw.getAttribute("aria-checked") !== "true";
        sw.setAttribute("aria-checked", String(next));
        savePrefs();
        if (sw.id === "sw-export-dashes" || sw.id === "sw-export-cps") {
          updateExportPreview(false);
        }
      });
    });

    // Dropzone & file input
    const dz = $("media-dropzone");
    const fi = $("media-file-input");
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fi.click();
      }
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

    $("btn-remove-media").addEventListener("click", () => {
      state.media = null;
      $("loaded-file-chip").hidden = true;
      $("audio-track-field").hidden = true;
      $("companion-box").hidden = true;
      updateTimeline();
    });
    $("btn-load-companions").addEventListener("click", async () => {
      if (!state.media) return;
      const trans = state.media.companion_translated && state.media.companion_translated[0];
      try {
        const res = await apiJson("/api/subtitles/load", {
          method: "POST",
          body: JSON.stringify({
            source_path: state.media.companion_srt || null,
            translated_path: trans ? trans.path : null,
            target_lang: trans ? trans.lang : $("target-lang").value,
            cps: parseFloat($("reading-speed").value) || 6.0,
          }),
        });
        state.cues = res.cues || [];
        renderCues();
        toast(`Loaded ${res.count} companion cues`, "success");
      } catch (e) {
        toast(`Load failed: ${e.message}`, "error");
      }
    });

    // Time range controls
    document.querySelectorAll("[data-range-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.rangeMode = btn.getAttribute("data-range-mode");
        document.querySelectorAll("[data-range-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        $("partial-range-controls").hidden = state.rangeMode !== "partial";
        updateTimeline();
      });
    });
    document.querySelectorAll("[data-range-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.getAttribute("data-range-preset");
        document.querySelectorAll("[data-range-preset]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        if (preset === "10m") {
          state.rangeEndMode = "duration";
          $("range-start").value = "00:00:00";
          $("range-limit").value = "10m";
          $("range-limit-label").textContent = "Duration";
          $("btn-toggle-end-mode").textContent = "switch to End";
        } else if (preset === "30m") {
          state.rangeEndMode = "duration";
          $("range-start").value = "00:00:00";
          $("range-limit").value = "30m";
          $("range-limit-label").textContent = "Duration";
          $("btn-toggle-end-mode").textContent = "switch to End";
        }
        updateTimeline();
      });
    });
    $("btn-toggle-end-mode").addEventListener("click", () => {
      state.rangeEndMode = state.rangeEndMode === "duration" ? "end" : "duration";
      $("range-limit-label").textContent = state.rangeEndMode === "duration" ? "Duration" : "End";
      $("btn-toggle-end-mode").textContent = state.rangeEndMode === "duration" ? "switch to End" : "switch to Duration";
      updateTimeline();
    });
    $("range-start").addEventListener("input", updateTimeline);
    $("range-limit").addEventListener("input", updateTimeline);

    // Compute device toggle
    document.querySelectorAll("[data-device]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.device = btn.getAttribute("data-device");
        document.querySelectorAll("[data-device]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      });
    });

    // Diarization controls
    $("btn-attach-rttm").addEventListener("click", () => openFsModal("rttm", "rttm"));
    $("btn-clear-rttm").addEventListener("click", () => {
      state.rttmPath = null;
      $("rttm-chip").hidden = true;
    });
    $("btn-toggle-hf-token").addEventListener("click", () => {
      const input = $("hf-token");
      const btn = $("btn-toggle-hf-token");
      const show = input.type === "password";
      input.type = show ? "text" : "password";
      btn.textContent = show ? "Hide" : "Show";
      btn.setAttribute("aria-pressed", String(show));
    });
    document.querySelectorAll("[data-speaker-style]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setSpeakerStyle(btn.getAttribute("data-speaker-style"));
        savePrefs();
      });
    });

    // Reading speed & language
    $("reading-speed").addEventListener("input", () => {
      updateReadingSpeedLabel();
      renderCues();
    });
    $("target-max-chars").addEventListener("input", updateReadingSpeedLabel);
    $("target-lang").addEventListener("change", () => {
      const code = $("target-lang").value.toLowerCase();
      $("reading-speed").value = CJK_CODES.has(code) ? "6.0" : "15.0";
      updateReadingSpeedLabel();
      savePrefs();
      renderCues();
    });
    $("spoken-lang").addEventListener("change", savePrefs);
    $("whisper-threads").addEventListener("input", () => {
      updateThreadsLabel();
      savePrefs();
    });

    // Pipeline buttons
    $("btn-generate").addEventListener("click", startPipeline);
    $("btn-cancel").addEventListener("click", cancelPipeline);
    $("btn-toggle-logs").addEventListener("click", () => {
      $("log-drawer-wrap").hidden = !$("log-drawer-wrap").hidden;
    });

    // Cue toolbar
    document.querySelectorAll("[data-view-tab]").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.viewMode = tab.getAttribute("data-view-tab");
        document.querySelectorAll("[data-view-tab]").forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
        document.querySelectorAll('[data-col="source"]').forEach((el) => (el.hidden = state.viewMode === "translated"));
        document.querySelectorAll('[data-col="translated"]').forEach((el) => (el.hidden = state.viewMode === "source"));
      });
    });
    $("cue-search").addEventListener("input", renderCues);
    $("cue-warn-pill").addEventListener("click", () => {
      state.warnOnly = !state.warnOnly;
      $("cue-warn-pill").setAttribute("aria-pressed", String(state.warnOnly));
      renderCues();
    });
    $("btn-load-srt").addEventListener("click", () => openFsModal("srt", "srt"));

    // Models & VRAM controls
    $("btn-refresh-telemetry").addEventListener("click", refreshTelemetry);
    $("btn-refresh-models").addEventListener("click", refreshModels);
    $("llm-url").addEventListener("change", () => {
      savePrefs();
      refreshTelemetry();
      refreshModels();
    });
    document.querySelectorAll("[data-model-filter]").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.modelFilter = tab.getAttribute("data-model-filter");
        document.querySelectorAll("[data-model-filter]").forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
        renderModelTable();
      });
    });
    $("btn-llm-unload").addEventListener("click", () => handleModelAction("unload", ""));
    $("btn-llm-pause").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/models/llm/pause", {
          method: "POST",
          body: JSON.stringify({ llm_url: $("llm-url").value.trim(), llm_key: $("llm-key").value.trim() || null }),
        });
        toast(res.message, "success");
      } catch (e) {
        toast(e.message, "error");
      }
    });
    $("btn-llm-resume").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/models/llm/resume", {
          method: "POST",
          body: JSON.stringify({ llm_url: $("llm-url").value.trim(), llm_key: $("llm-key").value.trim() || null }),
        });
        toast(res.message, "success");
      } catch (e) {
        toast(e.message, "error");
      }
    });

    // Export modal
    $("btn-open-export").addEventListener("click", () => {
      $("export-modal").hidden = false;
      updateExportPreview(true);
    });
    ["btn-close-export", "btn-export-cancel"].forEach((id) => {
      $(id).addEventListener("click", () => ($("export-modal").hidden = true));
    });
    document.querySelectorAll("[data-export-format]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.exportFormat = btn.getAttribute("data-export-format");
        document.querySelectorAll("[data-export-format]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        updateExportPreview(true);
      });
    });
    document.querySelectorAll("[data-export-track]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.exportTrack = btn.getAttribute("data-export-track");
        document.querySelectorAll("[data-export-track]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        updateExportPreview(true);
      });
    });
    document.querySelectorAll("[data-export-eol]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.exportEol = btn.getAttribute("data-export-eol");
        document.querySelectorAll("[data-export-eol]").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        updateExportPreview(false);
      });
    });
    $("export-encoding").addEventListener("change", () => updateExportPreview(false));
    $("btn-export-save").addEventListener("click", async () => {
      try {
        const res = await apiJson("/api/export/save", {
          method: "POST",
          body: JSON.stringify(exportPayload()),
        });
        toast(`Saved ${res.path}`, "success");
        $("export-modal").hidden = true;
      } catch (e) {
        toast(`Save failed: ${e.message}`, "error");
      }
    });
    $("btn-export-download").addEventListener("click", async () => {
      try {
        const payload = exportPayload();
        const resp = await fetch("/api/export/download", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const blob = await resp.blob();
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = payload.filename || `subtitles.${payload.format}`;
        a.click();
        URL.revokeObjectURL(a.href);
        toast("Download started", "success");
      } catch (e) {
        toast(`Download failed: ${e.message}`, "error");
      }
    });

    // File browser modal
    ["btn-close-fs", "btn-fs-cancel"].forEach((id) => {
      $(id).addEventListener("click", () => ($("fs-modal").hidden = true));
    });
    $("btn-fs-up").addEventListener("click", () => state.fsParent && browseFs(state.fsParent));
    $("btn-fs-workspace").addEventListener("click", () => browseFs(state.workspaceDir));
    $("btn-fs-home").addEventListener("click", () => browseFs(state.homeDir));

    // Close modals on Escape or backdrop click
    ["export-modal", "fs-modal"].forEach((id) => {
      $(id).addEventListener("click", (e) => {
        if (e.target === $(id)) $(id).hidden = true;
      });
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        $("export-modal").hidden = true;
        $("fs-modal").hidden = true;
      }
    });
  }

  async function init() {
    populateLanguageSelects();
    wireEvents();

    try {
      const health = await apiJson("/api/health");
      $("app-version").textContent = "v" + (health.version || "0.1.0");
      state.workspaceDir = health.workspace_dir || "";
      state.homeDir = health.home_dir || "";
      state.defaultLlmUrl = health.default_llm_url || state.defaultLlmUrl;
      $("llm-url").value = state.defaultLlmUrl;
      $("subs-bin-path").textContent = health.subs_bin + (health.subs_bin_exists ? "" : " (not found)");
      if (health.subtitles && Array.isArray(health.subtitles.cues) && health.subtitles.cues.length > 0) {
        state.cues = health.subtitles.cues;
      }
    } catch {
      // ignore on first paint
    }

    loadPrefs();
    updateReadingSpeedLabel();
    updateThreadsLabel();
    renderCues();

    const status = await apiJson("/api/pipeline/status").catch(() => null);
    if (status) applyPipelineState(status);

    await refreshTelemetry();
    await refreshModels();
    connectSse();

    setInterval(() => {
      if (!document.hidden) refreshTelemetry();
    }, 3000);
  }

  init();
})();
