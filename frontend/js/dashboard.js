(() => {
  "use strict";

  /* ========================================================================
     Constants & Configuration
     ======================================================================== */
  const MOCK = new URLSearchParams(location.search).has("mock");

  const API = {
    VIDEO_FEED: "/video_feed",
    STATUS: "/api/status",
    EVENTS: "/api/events?limit=15",
    EMERGENCY: "/api/emergency",
    CHALLANS: "/api/challans?limit=8",
    SIM_VIOLATION: "/api/simulate_violation",
    SUMMARY: "/api/summary",
    HISTORY: "/api/history?limit=8",
    CHALLAN_FILES: "/challan_files/"
  };

  const POLL_MS = { STATUS: 1000, EVENTS: 2000, CHALLANS: 3000, SUMMARY: 10000, HISTORY: 10000, VIDEO_RETRY: 3000, TIMEOUT: 4000 };
  const THRESHOLDS = { LOW_MAX: 0.13, MED_MAX: 0.20, GAUGE_MAX: 0.40, CHART_POINTS: 120 };
  const TYPE_COLORS = { car: "#00c800", motorcycle: "#ffa500", bus: "#0078ff", truck: "#dc0000", auto: "#ffff00", taxi: "#ff1493", tempo: "#9600c8", others: "#8b98a8" };
  const VIOLATION_LABELS = { wrong_way: "Wrong-way", stopped: "Stopped vehicle", red_light: "Red light", over_speed: "Over-speeding", no_helmet: "No helmet", seat_belt: "No seat belt", mobile_phone: "Mobile phone use" };

  /* ========================================================================
     State & DOM Cache
     ======================================================================== */
  const state = {
    inFlight: Object.create(null),
    densityHistory: [],
    emergencySimulated: false,
    focusMode: false,
    videoRetryTimer: null,
    toastTimer: null,
    resizeTimer: null,
    renderKeys: Object.create(null),
    textCache: new WeakMap()
  };

  /** Select element by ID. */
  const $ = (id) => document.getElementById(id);

  const el = {
    root: $("dashboard-root"), mockBadge: $("mock-badge"), connBadge: $("conn-badge"),
    connSpinner: $("conn-spinner"), connText: $("conn-text"), metaFps: $("meta-fps"),
    metaVideo: $("meta-video"), focusBtn: $("focus-btn"), focusBtnLabel: $("focus-btn-label"),
    errorBanner: $("error-banner"), errorBannerText: $("error-banner-text"),
    emergencyBanner: $("emergency-banner"), emergencyBannerText: $("emergency-banner-text"),
    feed: $("feed"), feedPlaceholder: $("feed-placeholder"), feedOverlay: $("feed-overlay"), feedStatusTag: $("feed-status-tag"),
    vehTotal: $("veh-total"), vehInView: $("veh-in-view"), vehDirection: $("veh-direction"), vehBars: $("veh-bars"),
    densityChip: $("density-chip"), densityPct: $("density-pct"), densityGaugeFill: $("density-gauge-fill"),
    densityOccLine: $("density-occ-line"), densityRoiLine: $("density-roi-line"),
    signalSpeed: $("signal-speed"), lampRed: $("lamp-red"), lampYellow: $("lamp-yellow"), lampGreen: $("lamp-green"),
    signalLeft: $("signal-left"), signalPhaseLabel: $("signal-phase-label"), signalNextGreen: $("signal-next-green"), signalPriorityNote: $("signal-priority-note"),
    emgStateBox: $("emg-state-box"), emgStateText: $("emg-state-text"), emgDetectedList: $("emg-detected-list"), emgBtn: $("emg-btn"),
    violTotal: $("viol-total"), violList: $("viol-list"), alertsList: $("alerts-list"), densityChart: $("density-chart"),
    violationSelect: $("violation-select"), simViolBtn: $("sim-viol-btn"), challansTbody: $("challans-tbody"),
    summaryRange: $("summary-range"), sumSamples: $("sum-samples"), sumVehicles: $("sum-vehicles"),
    sumOcc: $("sum-occ"), sumPeakView: $("sum-peak-view"), sumAlerts: $("sum-alerts"),
    shareLowBar: $("share-low-bar"), shareMedBar: $("share-med-bar"), shareHighBar: $("share-high-bar"),
    shareLowTxt: $("share-low-txt"), shareMedTxt: $("share-med-txt"), shareHighTxt: $("share-high-txt"),
    historyTbody: $("history-tbody"), dlChallans: $("dl-challans"), dlStats: $("dl-stats"), dlEvents: $("dl-events"), toast: $("toast")
  };

  /* ========================================================================
     Formatting & Safe DOM Helpers
     ======================================================================== */
  /** Coerce value to finite number or fallback. */
  const num = (v, fb = 0) => (typeof v === "number" && Number.isFinite(v) ? v : fb);

  /** Coerce value to string or fallback. */
  const str = (v, fb = "") => (typeof v === "string" ? v : fb);

  /** Format 0-1 fraction as whole percentage. */
  const fmtPct = (v) => `${Math.round(num(v, 0) * 100)}%`;

  /** Extract HH:MM:SS from timestamp string. */
  const fmtTime = (ts) => {
    const parts = str(ts, "").trim().split(/\s+/);
    return parts.length > 1 ? parts[parts.length - 1] : (parts[0] || "--:--:--");
  };

  /** Format "2026-11-15 14:26:40" as "2026-11-15 14:26". */
  const fmtDateTime = (ts) => str(ts, "").trim().slice(0, 16) || "--";

  /** Map violation key to display name. */
  const fmtViolation = (slug) => VIOLATION_LABELS[slug] || str(slug, "Unknown").replace(/_/g, " ");

  /** Update textContent only when changed. */
  function setText(node, value) {
    if (!node) return;
    const next = String(value);
    if (state.textCache.get(node) !== next) {
      node.textContent = next;
      state.textCache.set(node, next);
    }
  }

  /** Toggle class only when state differs. */
  function setClass(node, cls, active) {
    if (!node) return;
    const want = Boolean(active);
    if (node.classList.contains(cls) !== want) node.classList.toggle(cls, want);
  }

  /** Create element with className and textContent. */
  function mk(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  /** Show non-blocking toast notification. */
  function showToast(message, isError = false) {
    setText(el.toast, message);
    setClass(el.toast, "toast-error", isError);
    setClass(el.toast, "hidden", false);
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => setClass(el.toast, "hidden", true), 3400);
  }

  /* ========================================================================
     Network Helpers (No Overlap, 4s Timeout, Same-Origin Only)
     ======================================================================== */
  /** Fetch JSON with no-store, 4s timeout, and concurrency guard. */
  async function fetchJson(key, url, options = {}) {
    if (state.inFlight[key]) return null;
    state.inFlight[key] = true;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), POLL_MS.TIMEOUT);
    try {
      const res = await fetch(url, { ...options, cache: "no-store", signal: ctrl.signal });
      const data = await res.json().catch(() => null);
      return { ok: res.ok, status: res.status, data };
    } catch (_err) {
      return { ok: false, status: 0, data: null };
    } finally {
      clearTimeout(timer);
      state.inFlight[key] = false;
    }
  }

  /* ========================================================================
     Render Functions
     ======================================================================== */
  /** Render connection badge, stale state, and error banner. */
  function renderConnection(statusStr, message) {
    const s = str(statusStr, "loading").toLowerCase();
    const msg = str(message, "");
    let label = "Live", cls = "badge badge-live", spin = false;
    if (s === "unreachable") { label = "Server not reachable"; cls = "badge badge-error"; }
    else if (s === "starting" || s === "loading") { label = msg ? `Loading: ${msg}` : "Loading..."; cls = "badge badge-loading"; spin = true; }
    else if (s === "error") { label = "Error"; cls = "badge badge-error"; }
    else if (s === "finished") { label = "Video finished"; cls = "badge badge-finished"; }

    if (el.connBadge.className !== cls) el.connBadge.className = cls;
    setClass(el.connSpinner, "hidden", !spin);
    setText(el.connText, label);
    setClass(el.root, "stale", s === "unreachable");
    const showErr = s === "error" && msg.length > 0;
    setClass(el.errorBanner, "hidden", !showErr);
    if (showErr) setText(el.errorBannerText, msg);
  }

  /** Reset cards to "--" while loading or starting. */
  function renderLoadingState() {
    setText(el.metaFps, "-- FPS");
    setText(el.vehTotal, "--");
    setText(el.vehInView, "In view now -- (avg --)");
    setText(el.vehDirection, "Direction -- up / -- down");
    setText(el.densityPct, "--");
    setText(el.densityChip, "--");
    if (el.densityChip.className !== "status-chip chip-neutral") el.densityChip.className = "status-chip chip-neutral";
    setText(el.densityOccLine, "Road occupancy --");
    setText(el.densityRoiLine, "Vehicles in monitored zone --");
    setText(el.signalLeft, "--");
    setText(el.signalPhaseLabel, "-");
    setText(el.signalNextGreen, "Next green -- s");
    setText(el.violTotal, "--");
    [el.lampRed, el.lampYellow, el.lampGreen].forEach((l) => setClass(l, "active", false));
    [el.signalSpeed, el.signalPriorityNote, el.emergencyBanner].forEach((n) => setClass(n, "hidden", true));
  }

  /** Render vehicles KPI card and per-type bars. */
  function renderVehicles(vehicles) {
    const v = vehicles || {};
    setText(el.vehTotal, Math.round(num(v.total, 0)));
    setText(el.vehInView, `In view now ${Math.round(num(v.live, 0))} (avg ${Math.round(num(v.smoothed, 0))})`);
    setText(el.vehDirection, `Direction ${Math.round(num(v.up, 0))} up / ${Math.round(num(v.down, 0))} down`);

    const byType = v.by_type && typeof v.by_type === "object" ? v.by_type : {};
    const entries = Object.entries(byType).filter(([, c]) => num(c, 0) > 0).sort((a, b) => num(b[1], 0) - num(a[1], 0));
    const key = JSON.stringify(entries);
    if (state.renderKeys.vehBars === key) return;
    state.renderKeys.vehBars = key;

    el.vehBars.textContent = "";
    if (!entries.length) { el.vehBars.appendChild(mk("p", "empty-inline", "No vehicle types counted yet")); return; }
    const maxVal = Math.max(1, ...entries.map(([, c]) => num(c, 0)));
    for (const [type, count] of entries) {
      const c = Math.round(num(count, 0));
      const row = mk("div", "type-row"), track = mk("div", "type-track"), fill = mk("div", "type-fill");
      fill.style.width = `${Math.max(4, Math.round((c / maxVal) * 100))}%`;
      fill.style.backgroundColor = TYPE_COLORS[type] || TYPE_COLORS.others;
      track.appendChild(fill);
      row.append(mk("span", "type-name", type), track, mk("span", "type-count", c));
      el.vehBars.appendChild(row);
    }
  }

  /** Render traffic density card and occupancy gauge. */
  function renderDensity(density) {
    const d = density || {};
    const occ = Math.max(0, num(d.smoothed, num(d.occupancy, 0)));
    const label = str(d.status, occ >= THRESHOLDS.MED_MAX ? "High" : occ >= THRESHOLDS.LOW_MAX ? "Medium" : "Low");
    const lower = label.toLowerCase();
    const chipCls = lower === "high" ? "status-chip chip-high" : lower === "medium" ? "status-chip chip-medium" : "status-chip chip-low";

    setText(el.densityPct, fmtPct(occ));
    setText(el.densityChip, label);
    if (el.densityChip.className !== chipCls) el.densityChip.className = chipCls;
    const gaugePct = Math.min(100, Math.round((occ / THRESHOLDS.GAUGE_MAX) * 100));
    if (el.densityGaugeFill.style.width !== `${gaugePct}%`) el.densityGaugeFill.style.width = `${gaugePct}%`;
    el.densityGaugeFill.style.backgroundSize = `${10000 / Math.max(gaugePct, 1)}% 100%`;
    setText(el.densityOccLine, `Road occupancy ${fmtPct(occ)}`);
    setText(el.densityRoiLine, `Vehicles in monitored zone ${Math.round(num(d.in_roi, 0))}`);
  }

  /** Render traffic signal lamps, countdown, and speed/priority notes. */
  function renderSignal(signal) {
    const s = signal || {};
    const phase = str(s.phase, "-").toUpperCase();
    const scale = num(s.time_scale, 1);
    const note = str(s.priority_note, "").trim();

    setClass(el.lampRed, "active", phase === "RED");
    setClass(el.lampYellow, "active", phase === "YELLOW");
    setClass(el.lampGreen, "active", phase === "GREEN");
    setText(el.signalLeft, phase === "-" ? "--" : num(s.time_left, 0).toFixed(1));
    setText(el.signalPhaseLabel, phase === "-" ? "-" : `${phase} phase`);
    setText(el.signalNextGreen, `Next green lasts ${Math.round(num(s.next_green, 0))} s`);
    setClass(el.signalSpeed, "hidden", !(scale !== 1 && scale > 0));
    if (scale !== 1 && scale > 0) setText(el.signalSpeed, `Demo speed: signal clock x${scale}`);
    setClass(el.signalPriorityNote, "hidden", !note);
    if (note) setText(el.signalPriorityNote, note);
  }

  /** Render emergency vehicle card, detected list, and pulsing banner. */
  function renderEmergency(emergency, signal) {
    const e = emergency || {}, active = Boolean(e.active), simulated = Boolean(e.simulated);
    state.emergencySimulated = simulated;
    const note = str(signal && signal.priority_note, "").replace(/^\s*priority\s*:\s*/i, "").trim() || "signal priority requested";
    setClass(el.emergencyBanner, "hidden", !active);
    if (active) setText(el.emergencyBannerText, `EMERGENCY PRIORITY ACTIVE - ${note}`);

    setClass(el.emgStateBox, "state-alert", active);
    setClass(el.emgStateBox, "state-ok", !active);
    setText(el.emgStateText, active ? (simulated ? "Emergency vehicle detected - priority active (simulated)" : "Emergency vehicle detected - priority active") : "No emergency vehicle");
    setClass(el.emgBtn, "is-active", simulated);
    setText(el.emgBtn, simulated ? "Clear simulated emergency" : "Simulate emergency vehicle");

    const detected = Array.isArray(e.detected) ? e.detected : [];
    const key = JSON.stringify(detected);
    if (state.renderKeys.emgDetected === key) return;
    state.renderKeys.emgDetected = key;
    el.emgDetectedList.textContent = "";
    for (const item of detected) {
      if (!item) continue;
      const li = mk("li", "detected-item");
      li.append(mk("span", null, str(item.label, "Vehicle")), mk("span", "tabular-nums", `${Math.round(num(item.score, 0) * 100)}%`));
      el.emgDetectedList.appendChild(li);
    }
  }

  /** Render violations KPI card. */
  function renderViolations(violations) {
    const v = violations || {}, total = Math.round(num(v.total, 0));
    const bt = v.by_type && typeof v.by_type === "object" ? v.by_type : {};
    const ww = Math.round(num(bt.wrong_way, 0)), st = Math.round(num(bt.stopped, 0)), rl = Math.round(num(bt.red_light, 0));
    setText(el.violTotal, total);

    const key = `${total}:${ww}:${st}:${rl}`;
    if (state.renderKeys.violList === key) return;
    state.renderKeys.violList = key;
    el.violList.textContent = "";
    if (!total && !ww && !st && !rl) { el.violList.appendChild(mk("li", "empty-inline", "No violations detected")); return; }
    for (const [label, count] of [["Wrong-way vehicles", ww], ["Stopped vehicles", st], ["Red-light violations", rl]]) {
      const li = mk("li", "viol-row");
      li.append(mk("span", null, label), mk("strong", null, count));
      el.violList.appendChild(li);
    }
  }

  /** Render full /api/status payload. */
  function renderStatus(data) {
    if (!data || typeof data !== "object") return;
    const statusStr = str(data.status, "loading").toLowerCase();
    renderConnection(statusStr, data.message);
    const video = data.video || {};
    setText(el.metaFps, `${num(video.fps, 0).toFixed(1)} FPS`);
    setText(el.metaVideo, `${str(video.name, "--")} - ${Math.round(num(video.time, 0))} s - round ${Math.round(num(video.loops, 0)) + 1}`);
    if (statusStr === "starting" || statusStr === "loading") return renderLoadingState();

    renderVehicles(data.vehicles);
    renderDensity(data.density);
    renderSignal(data.signal);
    renderEmergency(data.emergency, data.signal);
    renderViolations(data.violations);
    const smoothed = data.density ? data.density.smoothed : null;
    if (typeof smoothed === "number" && Number.isFinite(smoothed)) pushDensityPoint(smoothed);
  }

  /** Render recent alerts list. */
  function renderEvents(events) {
    const list = Array.isArray(events) ? events : [], key = JSON.stringify(list);
    if (state.renderKeys.events === key) return;
    state.renderKeys.events = key;
    el.alertsList.textContent = "";
    if (!list.length) { el.alertsList.appendChild(mk("li", "empty-state", "No alerts yet")); return; }
    for (const ev of list) {
      if (!ev) continue;
      const t = str(ev.type, "info").toLowerCase();
      const dotCls = t === "emergency" ? "dot dot-red" : t === "violation" ? "dot dot-amber" : "dot dot-blue";
      const typeLabel = t === "emergency" ? "EMERGENCY" : t === "violation" ? "VIOLATION" : "INFO";
      const li = mk("li", "alert-item"), meta = mk("div", "alert-meta");
      meta.append(mk("span", dotCls), mk("strong", null, typeLabel), mk("span", "tabular-nums", `${str(ev.wall_time, "--:--:--")} (${num(ev.video_time, 0).toFixed(1)}s)`));
      li.append(meta, mk("div", "alert-msg", str(ev.text, "")));
      el.alertsList.appendChild(li);
    }
  }

  /** Render demo e-challans table. */
  function renderChallans(challans) {
    const list = Array.isArray(challans) ? challans : [], key = JSON.stringify(list);
    if (state.renderKeys.challans === key) return;
    state.renderKeys.challans = key;
    el.challansTbody.textContent = "";
    if (!list.length) {
      const tr = mk("tr"), td = mk("td", "empty-cell", "No demo challans yet. Wait for a detection or press 'Simulate violation'.");
      td.colSpan = 7; tr.appendChild(td); el.challansTbody.appendChild(tr); return;
    }
    for (const row of list) {
      if (!row) continue;
      const tr = mk("tr"), src = str(row.source, "detected").toLowerCase(), srcTd = mk("td"), filesTd = mk("td"), wrap = mk("div", "file-links");
      srcTd.appendChild(mk("span", `src-badge ${src === "simulated" ? "src-simulated" : "src-detected"}`, src.toUpperCase()));
      appendFileLink(wrap, "Evidence", row.evidence_file);
      appendFileLink(wrap, "PDF", row.pdf_file);
      filesTd.appendChild(wrap);
      tr.append(
        mk("td", "tabular-nums", str(row.challan_no, "--")), mk("td", "tabular-nums", fmtTime(row.ts)),
        mk("td", null, fmtViolation(row.violation)), srcTd,
        mk("td", "tabular-nums", `${str(row.plate, "DEMO")} (${str(row.vehicle_class, "vehicle")})`),
        mk("td", "tabular-nums", `Rs ${Math.round(num(row.fine, 0))} (sample)`), filesTd
      );
      el.challansTbody.appendChild(tr);
    }
  }

  /** Append file download link or creating placeholder. */
  function appendFileLink(container, label, fileName) {
    if (!fileName) { container.appendChild(mk("span", "creating-label", `${label}: creating ...`)); return; }
    const a = mk("a", "file-link", label);
    if (MOCK) {
      a.href = "#mock-file";
      a.addEventListener("click", (e) => { e.preventDefault(); showToast(`Mock preview: ${fileName} is simulated`); });
    } else {
      a.href = `${API.CHALLAN_FILES}${encodeURIComponent(String(fileName))}`;
      a.target = "_blank"; a.rel = "noopener noreferrer";
    }
    container.appendChild(a);
  }

  /** Render summary stat tiles and density share bar. */
  function renderSummary(summary) {
    if (!summary || typeof summary !== "object") return;
    setText(el.sumSamples, Math.round(num(summary.samples, 0)));
    setText(el.sumVehicles, Math.round(num(summary.vehicles_counted, 0)));
    setText(el.sumOcc, fmtPct(summary.avg_occupancy));
    setText(el.sumPeakView, Math.round(num(summary.peak_in_view, 0)));
    const ev = summary.events || {};
    setText(el.sumAlerts, Math.round(num(ev.emergency, 0)) + Math.round(num(ev.violation, 0)));
    if (summary.first && summary.last) {
      setText(el.summaryRange, `Stored window: ${fmtDateTime(summary.first)} to ${fmtDateTime(summary.last)} (peak occupancy ${fmtPct(summary.peak_occupancy)}).`);
    }
    const s = summary.status_share || {}, low = Math.max(0, num(s.Low, 0)), med = Math.max(0, num(s.Medium, 0)), high = Math.max(0, num(s.High, 0)), sum = low + med + high || 1;
    el.shareLowBar.style.width = `${(low / sum) * 100}%`;
    el.shareMedBar.style.width = `${(med / sum) * 100}%`;
    el.shareHighBar.style.width = `${(high / sum) * 100}%`;
    setText(el.shareLowTxt, `Low: ${Math.round(low * 100)}% of the time`);
    setText(el.shareMedTxt, `Medium: ${Math.round(med * 100)}% of the time`);
    setText(el.shareHighTxt, `High: ${Math.round(high * 100)}% of the time`);
  }

  /** Render stored history records (newest first). */
  function renderHistory(history) {
    const list = Array.isArray(history) ? history.slice().reverse() : [], key = JSON.stringify(list);
    if (state.renderKeys.history === key) return;
    state.renderKeys.history = key;
    el.historyTbody.textContent = "";
    if (!list.length) {
      const tr = mk("tr"), td = mk("td", "empty-cell", "No stored records yet.");
      td.colSpan = 6; tr.appendChild(td); el.historyTbody.appendChild(tr); return;
    }
    for (const row of list) {
      if (!row) continue;
      const tr = mk("tr");
      tr.append(
        mk("td", "tabular-nums", fmtTime(row.ts)), mk("td", "tabular-nums", Math.round(num(row.vehicles_live, 0))),
        mk("td", "tabular-nums", Math.round(num(row.vehicles_total, 0))),
        mk("td", "tabular-nums", `${str(row.density_status, "Low")} (${fmtPct(row.occupancy)})`),
        mk("td", "tabular-nums", `${str(row.signal_phase, "-")} ${Math.round(num(row.signal_time_left, 0))} s`),
        mk("td", null, num(row.emergency_active, 0) > 0 ? "YES" : "-")
      );
      el.historyTbody.appendChild(tr);
    }
  }

  /* ========================================================================
     Density Chart (Canvas, On-Data Redraw Only)
     ======================================================================== */
  /** Append sample and redraw canvas chart. */
  function pushDensityPoint(val) {
    state.densityHistory.push(Math.max(0, val));
    if (state.densityHistory.length > THRESHOLDS.CHART_POINTS) state.densityHistory.shift();
    drawDensityChart();
  }

  /** Draw 2-minute smoothed density chart with threshold bands. */
  function drawDensityChart() {
    const canvas = el.densityChart;
    if (!canvas) return;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (w <= 0 || h <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const pad = { top: 12, right: 12, bottom: 24, left: 38 }, cw = w - pad.left - pad.right, ch = h - pad.top - pad.bottom;
    const yFor = (val) => pad.top + ch * (1 - Math.min(THRESHOLDS.GAUGE_MAX, Math.max(0, val)) / THRESHOLDS.GAUGE_MAX);
    const [y40, y20, y13, y0] = [0.40, 0.20, 0.13, 0].map(yFor);

    ctx.fillStyle = "rgba(239, 68, 68, 0.10)"; ctx.fillRect(pad.left, y40, cw, y20 - y40);
    ctx.fillStyle = "rgba(245, 158, 11, 0.10)"; ctx.fillRect(pad.left, y20, cw, y13 - y20);
    ctx.fillStyle = "rgba(34, 197, 94, 0.10)"; ctx.fillRect(pad.left, y13, cw, y0 - y13);

    ctx.save(); ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
    for (const [y, color] of [[y13, "rgba(245, 158, 11, 0.45)"], [y20, "rgba(239, 68, 68, 0.45)"]]) {
      ctx.strokeStyle = color; ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + cw, y); ctx.stroke();
    }
    ctx.restore();

    ctx.fillStyle = "#8aa0bd"; ctx.font = "11px 'Segoe UI', system-ui, Arial, sans-serif";
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const mark of [0, 0.13, 0.20, 0.40]) ctx.fillText(`${Math.round(mark * 100)}%`, pad.left - 6, yFor(mark));
    ctx.textBaseline = "top"; ctx.textAlign = "left"; ctx.fillText("-2m", pad.left, pad.top + ch + 7);
    ctx.textAlign = "center"; ctx.fillText("-1m", pad.left + cw / 2, pad.top + ch + 7);
    ctx.textAlign = "right"; ctx.fillText("Now", pad.left + cw, pad.top + ch + 7);

    const pts = state.densityHistory;
    if (!pts.length) {
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("Waiting for density samples...", pad.left + cw / 2, pad.top + ch / 2); return;
    }
    const stepX = cw / (THRESHOLDS.CHART_POINTS - 1), startIdx = THRESHOLDS.CHART_POINTS - pts.length;
    const trace = () => {
      ctx.beginPath();
      pts.forEach((v, i) => { const x = pad.left + (startIdx + i) * stepX, y = yFor(v); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); });
    };
    const firstX = pad.left + startIdx * stepX, lastX = pad.left + (startIdx + pts.length - 1) * stepX;
    trace(); ctx.lineTo(lastX, y0); ctx.lineTo(firstX, y0); ctx.closePath(); ctx.fillStyle = "rgba(59, 130, 246, 0.16)"; ctx.fill();
    trace(); ctx.strokeStyle = "#3b82f6"; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();
    ctx.beginPath(); ctx.arc(lastX, yFor(pts[pts.length - 1]), 3.5, 0, Math.PI * 2);
    ctx.fillStyle = "#e6edf7"; ctx.fill(); ctx.strokeStyle = "#3b82f6"; ctx.lineWidth = 1.5; ctx.stroke();
  }

  /* ========================================================================
     Video Feed & Mock Store (?mock)
     ======================================================================== */
  /** Setup MJPEG stream with 3s retry or mock SVG placeholder. */
  function setupVideoFeed() {
    if (MOCK) {
      setClass(el.feed, "hidden", true); setClass(el.feedPlaceholder, "hidden", false); setText(el.feedStatusTag, "Mock 9:16"); return;
    }
    el.feed.addEventListener("load", () => { setClass(el.feedOverlay, "hidden", true); clearTimeout(state.videoRetryTimer); state.videoRetryTimer = null; });
    el.feed.addEventListener("error", () => {
      setClass(el.feedOverlay, "hidden", false);
      if (state.videoRetryTimer) return;
      state.videoRetryTimer = setTimeout(() => { state.videoRetryTimer = null; el.feed.src = `${API.VIDEO_FEED}?t=${Date.now()}`; }, POLL_MS.VIDEO_RETRY);
    });
    el.feed.src = API.VIDEO_FEED;
  }

  const mockStore = (() => {
    let tick = 0, totalCounted = 14, emergencySim = false, nextChallanId = 3, phaseIndex = 0, phaseLeft = 14;
    const phases = [{ phase: "RED", len: 20 }, { phase: "GREEN", len: 18 }, { phase: "YELLOW", len: 4 }];
    const byType = { car: 6, motorcycle: 5, auto: 2, bus: 1 };
    const today = () => new Date().toISOString().slice(0, 10), clock = () => new Date().toTimeString().slice(0, 8);
    const events = [{ video_time: 12.4, type: "info", text: "Monitoring started on cctv.mp4", wall_time: clock() }];
    const challans = [
      { id: 2, challan_no: "DEMO-00002", ts: `${today()} ${clock()}`, video_time: 18.2, violation: "stopped", source: "detected", vehicle_id: 1084, vehicle_class: "car", plate: "DEMO-1084", camera: "CAM-01", location: "Demo junction (recorded video)", fine: 200, evidence_file: "DEMO-00002.jpg", pdf_file: "DEMO-00002.pdf" },
      { id: 1, challan_no: "DEMO-00001", ts: `${today()} ${clock()}`, video_time: 8.6, violation: "wrong_way", source: "detected", vehicle_id: 1021, vehicle_class: "motorcycle", plate: "DEMO-1021", camera: "CAM-01", location: "Demo junction (recorded video)", fine: 500, evidence_file: "DEMO-00001.jpg", pdf_file: "DEMO-00001.pdf" }
    ];
    const history = Array.from({ length: 8 }, (_, i) => ({
      ts: `${today()} ${new Date(Date.now() - (8 - i) * 5000).toTimeString().slice(0, 8)}`, video_time: 4 + i * 3.2, vehicles_total: 6 + i, vehicles_live: 16 + (i % 5) * 2,
      occupancy: 0.10 + (i % 4) * 0.04, density_status: i % 4 >= 3 ? "High" : i % 4 >= 1 ? "Medium" : "Low",
      signal_phase: i % 2 === 0 ? "RED" : "GREEN", signal_time_left: 12 + i, emergency_active: 0, fps: 3.1
    }));

    return {
      stepStatus() {
        tick += 1;
        if (tick % 3 === 0) { totalCounted += 1; const k = ["car", "motorcycle", "auto", "bus", "truck"][tick % 5]; byType[k] = (byType[k] || 0) + 1; }
        if (--phaseLeft <= 0) { phaseIndex = (phaseIndex + 1) % phases.length; phaseLeft = phases[phaseIndex].len; }
        const occ = Math.max(0.05, Math.min(0.35, Number((0.14 + 0.09 * Math.sin(tick * 0.16)).toFixed(2))));
        return {
          status: "running", message: "",
          video: { name: "cctv.mp4", time: Number((tick * 0.6).toFixed(1)), fps: 3.1, loops: Math.floor(tick / 120) },
          vehicles: { live: Math.round(14 + occ * 60), smoothed: Math.round(15 + occ * 55), total: totalCounted, down: Math.floor(totalCounted * 0.35), up: Math.ceil(totalCounted * 0.65), by_type: { ...byType } },
          density: { occupancy: occ, smoothed: occ, in_roi: Math.round(8 + occ * 38), status: occ >= 0.20 ? "High" : occ >= 0.13 ? "Medium" : "Low" },
          signal: { phase: emergencySim ? "GREEN" : phases[phaseIndex].phase, time_left: emergencySim ? 25 : phaseLeft, phase_length: phases[phaseIndex].len, next_green: Math.round(12 + occ * 30), priority_note: emergencySim ? "Simulated emergency corridor active" : "", time_scale: 1.5 },
          emergency: { active: emergencySim, simulated: emergencySim, detected: emergencySim ? [{ label: "Ambulance (Mock)", score: 0.94, priority: true }] : [] },
          violations: { total: 2, by_type: { wrong_way: 1, stopped: 1, red_light: challans.filter((c) => c.violation === "red_light").length } }
        };
      },
      getEvents: () => events.slice(0, 15),
      getChallans: () => challans.slice(0, 8),
      getSummary: () => ({
        samples: 180 + tick, first: `${today()} 14:26:40`, last: `${today()} ${clock()}`, avg_occupancy: 0.16, peak_occupancy: 0.34, avg_in_view: 18.4, peak_in_view: 31,
        status_share: { Low: 0.38, Medium: 0.34, High: 0.28 }, vehicles_counted: totalCounted + 180,
        events: { emergency: events.filter((e) => e.type === "emergency").length, violation: events.filter((e) => e.type === "violation").length }
      }),
      getHistory: () => history.slice(-8),
      toggleEmergency() {
        emergencySim = !emergencySim;
        events.unshift({ video_time: Number((tick * 0.6).toFixed(1)), type: emergencySim ? "emergency" : "info", text: emergencySim ? "Simulated emergency vehicle - signal priority requested" : "Simulated emergency cleared", wall_time: clock() });
      },
      simulateViolation(type) {
        const id = nextChallanId++, no = `DEMO-${String(id).padStart(5, "0")}`;
        const fines = { red_light: 500, over_speed: 400, no_helmet: 100, seat_belt: 200, mobile_phone: 300 };
        setTimeout(() => {
          const item = { id, challan_no: no, ts: `${today()} ${clock()}`, video_time: Number((tick * 0.6).toFixed(1)), violation: type, source: "simulated", vehicle_id: 1400 + id, vehicle_class: type === "no_helmet" ? "motorcycle" : "car", plate: `DEMO-${1400 + id}`, camera: "CAM-01", location: "Demo junction (recorded video)", fine: fines[type] || 100, evidence_file: null, pdf_file: null };
          challans.unshift(item);
          events.unshift({ video_time: item.video_time, type: "violation", text: `Simulated ${fmtViolation(type)} challan ${no}`, wall_time: clock() });
          setTimeout(() => { item.evidence_file = `${no}.jpg`; item.pdf_file = `${no}.pdf`; }, 1500);
        }, 1500);
      }
    };
  })();

  /* ========================================================================
     Polling & Interactive Actions
     ======================================================================== */
  /** Poll /api/status or mock state. */
  async function pollStatus() {
    if (MOCK) return renderStatus(mockStore.stepStatus());
    const res = await fetchJson("status", API.STATUS);
    if (!res) return;
    if (!res.ok || !res.data) return renderConnection("unreachable");
    renderStatus(res.data);
  }

  /** Poll a secondary JSON endpoint safely. */
  async function pollEndpoint(key, url, mockFn, renderFn, expectArray) {
    if (MOCK) return renderFn(mockFn());
    const res = await fetchJson(key, url);
    if (res && res.ok && res.data && (!expectArray || Array.isArray(res.data))) renderFn(res.data);
  }

  const pollEvents = () => pollEndpoint("events", API.EVENTS, mockStore.getEvents, renderEvents, true);
  const pollChallans = () => pollEndpoint("challans", API.CHALLANS, mockStore.getChallans, renderChallans, true);
  const pollSummary = () => pollEndpoint("summary", API.SUMMARY, mockStore.getSummary, renderSummary, false);
  const pollHistory = () => pollEndpoint("history", API.HISTORY, mockStore.getHistory, renderHistory, true);

  /** Toggle simulated emergency priority. */
  async function handleToggleEmergency() {
    el.emgBtn.disabled = true;
    try {
      if (MOCK) { mockStore.toggleEmergency(); await pollStatus(); await pollEvents(); return; }
      const res = await fetchJson("postEmergency", API.EMERGENCY, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ active: !state.emergencySimulated })
      });
      if (!res) return;
      if (res.ok) { await pollStatus(); await pollEvents(); }
      else showToast("Could not toggle simulated emergency", true);
    } finally {
      el.emgBtn.disabled = false;
    }
  }

  /** Simulate a selected violation. */
  async function handleSimulateViolation() {
    const type = el.violationSelect.value || "red_light";
    el.simViolBtn.disabled = true;
    try {
      if (MOCK) {
        mockStore.simulateViolation(type);
        showToast("Violation simulated - the challan will appear in a moment");
        setTimeout(() => { pollChallans(); pollEvents(); }, 1600);
        setTimeout(pollChallans, 3300);
        return;
      }
      const res = await fetchJson("postViolation", API.SIM_VIOLATION, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ type })
      });
      if (!res) return;
      if (res.ok && (!res.data || res.data.ok !== false)) {
        showToast("Violation simulated - the challan will appear in a moment");
        setTimeout(pollChallans, 1500);
        setTimeout(pollChallans, 4000);
      } else {
        showToast((res.data && res.data.error) || "Could not simulate violation", true);
      }
    } finally {
      el.simViolBtn.disabled = false;
    }
  }

  /** Toggle presentation Focus mode. */
  function toggleFocusMode() {
    state.focusMode = !state.focusMode;
    setClass(document.body, "focus-mode", state.focusMode);
    el.focusBtn.setAttribute("aria-pressed", String(state.focusMode));
    setText(el.focusBtnLabel, state.focusMode ? "Exit focus" : "Focus mode");
    drawDensityChart();
  }

  /** Bind UI controls, resize handler, and E/V/F keyboard shortcuts. */
  function bindEvents() {
    el.emgBtn.addEventListener("click", handleToggleEmergency);
    el.simViolBtn.addEventListener("click", handleSimulateViolation);
    el.focusBtn.addEventListener("click", toggleFocusMode);
    if (MOCK) {
      [el.dlChallans, el.dlStats, el.dlEvents].forEach((link) => {
        if (link) link.addEventListener("click", (e) => { e.preventDefault(); showToast("Mock preview: CSV export requires the Flask backend"); });
      });
    }
    window.addEventListener("resize", () => {
      clearTimeout(state.resizeTimer);
      state.resizeTimer = setTimeout(drawDensityChart, 150);
    });
    document.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const active = document.activeElement, tag = active ? active.tagName : "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || (active && active.isContentEditable)) return;
      const k = e.key.toLowerCase();
      if (k === "e") handleToggleEmergency();
      else if (k === "v") handleSimulateViolation();
      else if (k === "f") toggleFocusMode();
    });
  }

  /** Boot dashboard and polling intervals. */
  function init() {
    if (MOCK) setClass(el.mockBadge, "hidden", false);
    setupVideoFeed();
    bindEvents();
    drawDensityChart();

    pollStatus(); pollEvents(); pollChallans(); pollSummary(); pollHistory();
    setInterval(pollStatus, POLL_MS.STATUS);
    setInterval(pollEvents, POLL_MS.EVENTS);
    setInterval(pollChallans, POLL_MS.CHALLANS);
    setInterval(pollSummary, POLL_MS.SUMMARY);
    setInterval(pollHistory, POLL_MS.HISTORY);
  }

  init();
})();