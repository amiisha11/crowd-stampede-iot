/* ==========================================================================
   CrowdGuard · Command Center logic
   Sections: helpers · sensor metadata · theme/explain · navigation · sensors
             · live telemetry · chart · AI · actions · results · dataset
             · architecture diagrams · guide · init
   ========================================================================== */

const $ = (id) => document.getElementById(id);
const RISK = ["SAFE", "MODERATE", "HIGH", "CRITICAL"];
const RISK_COLOR = ["#22c55e", "#eab308", "#f97316", "#ef4444"];
const RISK_TEXT = [
  ["Safe · normal flow", "Crowd density and environmental stress are within safe limits.", "Normal monitoring"],
  ["Moderate · congestion forming", "Density and inflow are rising. Movement is slowing down.", "Watch entry gates"],
  ["High · bottleneck warning", "Bottleneck forming with rising noise, heat or pushing.", "Divert crowd · PA announcement"],
  ["Critical · stampede risk", "Crowd turbulence likely. People may lose control of movement.", "Open exits · stop inflow"],
];

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.remove("show"), 2600);
}
function scrollToId(id) {
  setTimeout(() => { const el = $(id); if (el) el.scrollIntoView({ behavior: "smooth", block: "start" }); }, 60);
}
function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/* ============================ SENSOR METADATA ============================ */
const SENSORS = [
  { id: "density", key: "aerial_density", group: "Aerial · UAV", name: "Crowd density", unit: "p/m²", dp: 2, color: "#2dd4bf",
    what: "How many people stand in one square metre, estimated from the drone camera. The single most important stampede indicator.",
    hw: "Drone camera + YOLOv8 / CSRNet", wokwi: "Slider pot_density · GPIO 34 (0–7 p/m²)",
    rule: "≥ 2.0 → +1 · ≥ 3.5 → +2 · ≥ 5.0 → +4 points" },
  { id: "rate", key: "density_rate", group: "Aerial · UAV", name: "Surge rate", unit: "/s", dp: 3, color: "#3b82f6",
    what: "How fast density is changing each second. A sudden rise means a crowd surge is building, even before density is very high.",
    hw: "Calculated on the ESP32", wokwi: "Computed from pot_density changes",
    rule: "≥ 0.2/s → +1 · ≥ 0.4/s → +2 points" },
  { id: "noise", key: "noise_db", group: "Ground · IoT", name: "Panic noise", unit: "dB", dp: 1, color: "#eab308",
    what: "Crowd sound level. Screaming and shouting (above ~85 dB) are a strong sign of panic.",
    hw: "MAX9814 / KY-037 microphone", wokwi: "Slider pot_noise · GPIO 35 (40–110 dB)",
    rule: "≥ 78 dB → +1 · ≥ 90 dB → +2 points" },
  { id: "vib", key: "vib_g", group: "Ground · IoT", name: "Barrier vibration", unit: "g", dp: 3, color: "#8b5cf6",
    what: "Shaking of crowd barriers caused by pushing, with Earth's gravity removed. Spikes mean the crowd is pressing hard.",
    hw: "MPU6050 accelerometer on a barrier", wokwi: "MPU6050 · I2C SDA 21 / SCL 22",
    rule: "≥ 0.25 g → +1 · ≥ 0.6 g → +2 points" },
  { id: "temp", key: "temp_c", group: "Ground · IoT", name: "Temperature", unit: "°C", dp: 1, color: "#f97316",
    what: "Air temperature in the zone. Dense crowds heat up quickly, causing fainting and panic.",
    hw: "DHT22 sensor", wokwi: "DHT22 · GPIO 4", rule: "Used through the heat index" },
  { id: "hum", key: "humidity_pct", group: "Ground · IoT", name: "Humidity", unit: "%", dp: 0, color: "#06b6d4",
    what: "Moisture in the air. High humidity makes heat feel much worse.",
    hw: "DHT22 sensor", wokwi: "DHT22 · GPIO 4", rule: "Used through the heat index" },
  { id: "heat", key: "heat_index_c", group: "Ground · IoT", name: "Heat index", unit: "°C", dp: 1, color: "#ef4444",
    what: "“Feels-like” temperature combining heat and humidity. Above 38 °C is dangerous in a packed crowd.",
    hw: "Calculated from DHT22", wokwi: "dht.computeHeatIndex()", rule: "≥ 38 °C → +1 point" },
  { id: "flow", key: "net_inflow", group: "Ground · IoT", name: "Net gate inflow", unit: "ppl", dp: 0, color: "#22c55e",
    what: "People who entered minus people who left, counted by two ultrasonic gates. Positive and rising means the zone is filling up.",
    hw: "2 × HC-SR04 / LiDAR gate counters", wokwi: "us_entry GPIO 18/19 · us_exit GPIO 16/17", rule: "Shown for context (not scored)" },
  { id: "pir", key: "pir_motion", group: "Ground · IoT", name: "PIR motion", unit: "", dp: 0, color: "#a3a3a3",
    what: "Whether movement is detected in the zone (1) or not (0).",
    hw: "PIR motion sensor", wokwi: "PIR · GPIO 27", rule: "Shown for context (not scored)" },
];
const SENSOR_BY_ID = Object.fromEntries(SENSORS.map((s) => [s.id, s]));

const TILE_DEFS = [
  { id: "density", min: 0, max: 7, hint: "Critical above 5.0 p/m²",
    state: (v) => (v >= 5 ? ["Critical", 3] : v >= 3.5 ? ["High", 2] : v >= 2 ? ["Moderate", 1] : ["Safe", 0]) },
  { id: "noise", min: 40, max: 110, hint: "Panic above 90 dB",
    state: (v) => (v >= 90 ? ["Panic", 3] : v >= 78 ? ["Elevated", 2] : ["Normal", 0]) },
  { id: "vib", min: 0, max: 1.2, hint: "Crowd surge above 0.6 g",
    state: (v) => (v >= 0.6 ? ["Surge", 3] : v >= 0.25 ? ["Pushing", 2] : ["Calm", 0]) },
  { id: "heat", min: 20, max: 50, hint: "Heat stress above 38 °C",
    state: (v) => (v >= 38 ? ["Heat stress", 3] : v >= 32 ? ["Warm", 1] : ["Comfortable", 0]) },
];

/* ============================ STATE ============================ */
let isRecording = false;
let replayOn = false;
let lastDataAt = 0;
let lastWasReplay = false;
let lastRisk = null;
let mlLastSeen = 0;
let selectedSensor = "density";
let events = [];
const sensorHistory = Object.fromEntries(SENSORS.map((s) => [s.key, []]));
let resultsCache = null;

/* ============================ THEME / EXPLAIN / PANELS ============================ */
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("cg-theme", theme);
  $("themeIcon").innerHTML = theme === "dark"
    ? '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>'
    : '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>';
  applyChartTheme();
  diagramDirty = true;
  if ($("view-arch").classList.contains("active")) renderDiagram(currentDiagram);
}
function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  toast(next === "dark" ? "Dark mode" : "Light mode");
}
function setExplain(on) {
  document.body.classList.toggle("explain", on);
  localStorage.setItem("cg-explain", on ? "1" : "0");
  if (on) toast("Explanations shown under every section");
}
function toggleInfo(btn) {
  const scope = btn.closest(".panel, .det-sect");
  const info = scope && scope.querySelector(".info-text");
  if (info) info.classList.toggle("show");
}
function toggleDetails() {
  $("app").classList.toggle("no-details");
  setTimeout(() => { trendChart.resize(); }, 300);
}

/* ============================ NAVIGATION ============================ */
function showView(name) {
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  $("canvas").scrollTop = 0;
  // Wide pages (tables, diagrams) get more room: hide the Details panel automatically
  const wide = name === "results" || name === "arch";
  $("app").classList.toggle("no-details", wide);
  setTimeout(() => trendChart.resize(), 300);
  if (name === "results" || name === "data") loadResults();
  if (name === "arch" && (diagramDirty || !$("diagram").querySelector("svg"))) setTimeout(() => renderDiagram(currentDiagram), 320);
  else if (name === "arch") setTimeout(fitDiagram, 320);
}

/* ============================ SENSOR LIST ============================ */
function buildSensorList() {
  let html = "";
  let group = "";
  for (const s of SENSORS) {
    if (s.group !== group) {
      group = s.group;
      html += `<div class="group-label">${group}</div>`;
    }
    html += `<div class="row" id="row-${s.id}" data-name="${s.name.toLowerCase()} ${s.what.toLowerCase()}" onclick="selectSensor('${s.id}')">
      <span class="sw" style="background:${s.color}"></span>
      <span class="name">${s.name}</span>
      <span class="val" id="val-${s.id}">—</span>
      <span class="unit">${s.unit}</span></div>`;
  }
  $("sensorList").innerHTML = html;
}
function filterRows(q) {
  q = q.toLowerCase();
  document.querySelectorAll("#sensorList .row").forEach((r) => {
    r.style.display = r.dataset.name.includes(q) ? "" : "none";
  });
}
function selectSensor(id) {
  selectedSensor = id;
  document.querySelectorAll("#sensorList .row").forEach((r) => r.classList.toggle("selected", r.id === "row-" + id));
  renderSensorDetail();
  if ($("app").classList.contains("no-details")) toggleDetails();
}
function renderSensorDetail() {
  const s = SENSOR_BY_ID[selectedSensor];
  const h = sensorHistory[s.key];
  const v = h.length ? h[h.length - 1] : null;
  $("sensorDetail").innerHTML = `
    <div class="sd-name" style="color:${s.color}">${s.name}</div>
    <div class="sd-val">${v === null ? "—" : formatVal(s, v)}<span>${s.unit}</span></div>
    <div class="sd-p">${s.what}</div>
    <div class="sd-kv">
      <div><span>Real device</span><b>${s.hw}</b></div>
      <div><span>In Wokwi</span><b>${s.wokwi}</b></div>
      <div><span>Danger rule</span><b>${s.rule}</b></div>
    </div>`;
  sparkChart.data.labels = h.map((_, i) => i);
  sparkChart.data.datasets[0].data = h;
  sparkChart.data.datasets[0].borderColor = s.color;
  sparkChart.data.datasets[0].backgroundColor = s.color + "22";
  sparkChart.update();
}
function formatVal(s, v) {
  if (s.id === "pir") return v ? "Active" : "Idle";
  return Number(v).toFixed(s.dp);
}

/* ============================ TILES ============================ */
function buildTiles() {
  $("tiles").innerHTML = TILE_DEFS.map((t) => {
    const s = SENSOR_BY_ID[t.id];
    return `<div class="panel tile" style="cursor:pointer" onclick="selectSensor('${t.id}')" title="Click for details">
      <div class="k"><span>${s.name}</span><span class="state" id="st-${t.id}">—</span></div>
      <div class="v"><span id="tv-${t.id}">—</span><span class="u">${s.unit}</span></div>
      <div class="meter"><div id="tm-${t.id}"></div></div>
      <div class="hint">${t.hint}</div></div>`;
  }).join("");
}

/* ============================ CHARTS ============================ */
const zonePlugin = {
  id: "zones",
  beforeDatasetsDraw(chart) {
    if (chart.data.datasets[0].hidden) return;
    const { ctx, chartArea, scales } = chart;
    const y = scales.y;
    if (!y || !chartArea) return;
    const bands = [[0, 2, "34,197,94"], [2, 3.5, "234,179,8"], [3.5, 5, "249,115,22"], [5, 7.5, "239,68,68"]];
    ctx.save();
    for (const [a, b, rgb] of bands) {
      const top = y.getPixelForValue(b);
      const bot = y.getPixelForValue(a);
      ctx.fillStyle = `rgba(${rgb},0.06)`;
      ctx.fillRect(chartArea.left, top, chartArea.right - chartArea.left, bot - top);
    }
    ctx.restore();
  },
};

Chart.defaults.font.family = '"Inter", system-ui, sans-serif';
Chart.defaults.font.size = 12;

const trendChart = new Chart($("trendChart"), {
  type: "line",
  data: {
    labels: [],
    datasets: [
      { label: "Density (p/m²)", data: [], borderColor: "#2dd4bf", backgroundColor: "rgba(45,212,191,0.1)", fill: true, tension: 0.3, pointRadius: 0, borderWidth: 2.2, yAxisID: "y" },
      { label: "Noise (dB)", data: [], borderColor: "#eab308", tension: 0.3, pointRadius: 0, borderWidth: 1.8, yAxisID: "y1" },
      { label: "Vibration (g)", data: [], borderColor: "#8b5cf6", tension: 0.3, pointRadius: 0, borderWidth: 1.8, yAxisID: "y2", hidden: true },
      { label: "Heat index (°C)", data: [], borderColor: "#ef4444", tension: 0.3, pointRadius: 0, borderWidth: 1.8, yAxisID: "y3", hidden: true },
    ],
  },
  options: {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: "index", intersect: false },
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { maxTicksLimit: 7 } },
      y: { min: 0, max: 7.5, title: { display: true, text: "Density (p/m²)", color: "#2dd4bf" }, ticks: { color: "#2dd4bf" } },
      y1: { min: 35, max: 115, position: "right", title: { display: true, text: "Noise (dB)", color: "#eab308" }, ticks: { color: "#eab308" }, grid: { drawOnChartArea: false } },
      y2: { min: 0, max: 2, display: false },
      y3: { min: 15, max: 60, display: false },
    },
  },
  plugins: [zonePlugin],
});

const sparkChart = new Chart($("sparkChart"), {
  type: "line",
  data: { labels: [], datasets: [{ data: [], borderColor: "#2dd4bf", backgroundColor: "#2dd4bf22", fill: true, tension: 0.35, pointRadius: 0, borderWidth: 2 }] },
  options: {
    responsive: true, maintainAspectRatio: false, animation: false,
    plugins: { legend: { display: false }, tooltip: { enabled: false } },
    scales: { x: { display: false }, y: { display: false } },
  },
});

let classChart = null;

function applyChartTheme() {
  const muted = cssVar("--muted");
  const border = cssVar("--border");
  const panel = cssVar("--panel");
  const text = cssVar("--text");
  Chart.defaults.color = muted;
  const tooltip = { backgroundColor: panel, borderColor: cssVar("--border-2"), borderWidth: 1, titleColor: text, bodyColor: muted, padding: 10 };
  for (const ch of [trendChart, classChart].filter(Boolean)) {
    for (const sc of Object.values(ch.options.scales)) {
      sc.grid = Object.assign(sc.grid || {}, { color: border });
      sc.border = { color: border };
    }
    ch.options.plugins.tooltip = tooltip;
    ch.update();
  }
}
function toggleSeries(i, on) {
  trendChart.data.datasets[i].hidden = !on;
  trendChart.update();
}

/* ============================ LIVE TELEMETRY ============================ */
function computeScore(r) {
  const d = r.aerial_density;
  const items = [
    { name: "Crowd density", val: d.toFixed(2) + " p/m²", pts: d >= 5 ? 4 : d >= 3.5 ? 2 : d >= 2 ? 1 : 0, max: 4, rule: "≥2.0 → 1 · ≥3.5 → 2 · ≥5.0 → 4" },
    { name: "Surge rate", val: r.density_rate.toFixed(3) + " /s", pts: r.density_rate >= 0.4 ? 2 : r.density_rate >= 0.2 ? 1 : 0, max: 2, rule: "≥0.2/s → 1 · ≥0.4/s → 2" },
    { name: "Panic noise", val: r.noise_db.toFixed(1) + " dB", pts: r.noise_db >= 90 ? 2 : r.noise_db >= 78 ? 1 : 0, max: 2, rule: "≥78 dB → 1 · ≥90 dB → 2" },
    { name: "Barrier vibration", val: r.vib_g.toFixed(3) + " g", pts: r.vib_g >= 0.6 ? 2 : r.vib_g >= 0.25 ? 1 : 0, max: 2, rule: "≥0.25 g → 1 · ≥0.6 g → 2" },
    { name: "Heat index", val: r.heat_index_c.toFixed(1) + " °C", pts: r.heat_index_c >= 38 ? 1 : 0, max: 1, rule: "≥38 °C → 1" },
  ];
  const score = items.reduce((a, b) => a + b.pts, 0);
  const cls = score >= 6 || d >= 5.2 ? 3 : score >= 4 ? 2 : score >= 2 ? 1 : 0;
  return { items, score, cls };
}

function renderBreakdown(r) {
  const { items, score, cls } = computeScore(r);
  const rows = items.map((it) => `
    <div class="bd-row">
      <span class="bd-name">${it.name} <span class="bd-val">${it.val}</span></span>
      <span class="pts">${Array.from({ length: it.max }, (_, i) => `<i class="${i < it.pts ? "on" : ""}"></i>`).join("")}</span>
      <span class="bd-rule">${it.rule} · <b>${it.pts}</b> pt${it.pts === 1 ? "" : "s"}</span>
    </div>`).join("");
  const scale = ["0–1 Safe", "2–3 Moderate", "4–5 High", "6+ Critical"]
    .map((l, i) => `<div class="${i === cls ? "cur" : ""}" style="${i === cls ? "color:" + RISK_COLOR[i] : ""}">${l}</div>`).join("");
  $("breakdown").innerHTML = rows + `
    <div class="bd-total"><span>Total danger points</span><b style="color:${RISK_COLOR[cls]}">${score}</b></div>
    <div class="scale">${scale}</div>`;
}

function renderRecord(r, meta) {
  lastDataAt = Date.now();
  lastWasReplay = !!(meta && meta.replay);

  for (const s of SENSORS) {
    const v = Number(r[s.key]);
    const h = sensorHistory[s.key];
    h.push(v);
    if (h.length > 60) h.shift();
    $("val-" + s.id).textContent = formatVal(s, v);
  }
  $("lastUpdate").textContent = new Date(r.received_iso).toLocaleTimeString();

  for (const t of TILE_DEFS) {
    const s = SENSOR_BY_ID[t.id];
    const v = Number(r[s.key]);
    const [label, lvl] = t.state(v);
    $("tv-" + t.id).textContent = v.toFixed(s.dp);
    const st = $("st-" + t.id);
    st.textContent = label;
    st.style.color = RISK_COLOR[lvl];
    st.style.background = RISK_COLOR[lvl] + "1f";
    const m = $("tm-" + t.id);
    m.style.width = Math.max(0, Math.min(100, ((v - t.min) / (t.max - t.min)) * 100)) + "%";
    m.style.background = RISK_COLOR[lvl];
  }

  const k = Number(r.local_risk);
  $("riskBanner").className = "panel hero r" + k;
  $("riskTitle").textContent = RISK_TEXT[k][0];
  $("riskDesc").textContent = RISK_TEXT[k][1] + (lastWasReplay ? " (demo replay)" : "");
  $("edgeBig").textContent = RISK[k];
  $("edgeBig").style.color = RISK_COLOR[k];
  $("actionBig").textContent = RISK_TEXT[k][2];
  $("edgeLabel").textContent = RISK[k];
  $("edgeLabel").style.color = RISK_COLOR[k];

  if (lastRisk !== null && lastRisk !== k) addEvent(lastRisk, k, r);
  lastRisk = k;

  renderBreakdown(r);

  trendChart.data.labels.push(new Date(r.received_iso).toLocaleTimeString());
  trendChart.data.datasets[0].data.push(r.aerial_density);
  trendChart.data.datasets[1].data.push(r.noise_db);
  trendChart.data.datasets[2].data.push(r.vib_g);
  trendChart.data.datasets[3].data.push(r.heat_index_c);
  if (trendChart.data.labels.length > 60) {
    trendChart.data.labels.shift();
    trendChart.data.datasets.forEach((d) => d.data.shift());
  }
  trendChart.update();
  renderSensorDetail();
  refreshLiveState();
}

function addEvent(from, to, r) {
  events.unshift({ t: new Date().toLocaleTimeString(), from, to, d: r.aerial_density, n: r.noise_db });
  if (events.length > 100) events.pop();
  renderEvents();
}
function renderEvents() {
  if (!events.length) {
    $("events").innerHTML = '<div class="muted pad">No changes recorded yet.</div>';
    return;
  }
  $("events").innerHTML = events.map((e) => {
    const up = e.to > e.from;
    return `<div class="ev"><span class="t">${e.t}</span>
      <span class="chg">${up ? "▲" : "▼"} <b style="color:${RISK_COLOR[e.from]}">${RISK[e.from]}</b> → <b style="color:${RISK_COLOR[e.to]}">${RISK[e.to]}</b></span>
      <span class="ctx">${e.d.toFixed(2)} p/m² · ${e.n.toFixed(0)} dB</span></div>`;
  }).join("");
}
function clearEvents() { events = []; renderEvents(); }

function refreshLiveState() {
  const fresh = Date.now() - lastDataAt < 6000;
  $("emptyState").style.display = fresh || replayOn ? "none" : "flex";
  const dot = $("srcDot");
  if (replayOn) { dot.className = "dot warn"; $("srcText").textContent = "Demo replay"; }
  else if (fresh && !lastWasReplay) { dot.className = "dot on"; $("srcText").textContent = "Wokwi live"; }
  else { dot.className = "dot"; $("srcText").textContent = "No live data"; }
  if (!fresh && !replayOn && lastDataAt) {
    $("riskBanner").className = "panel hero r-none";
    $("riskTitle").textContent = "Data stopped";
    $("riskDesc").textContent = "No reading for more than 6 seconds. Wokwi may be paused or the tab hidden.";
  }
}

/* ============================ STATUS / SSE ============================ */
function applyStatus(s) {
  $("mqttDot").className = "dot " + (s.mqttConnected ? "on" : "off");
  $("mqttText").textContent = s.mqttConnected ? "MQTT connected" : "MQTT offline";
  $("topicInput").value = s.currentTopic;
  $("totalRows").textContent = s.totalRows;
  isRecording = s.isRecording;
  const btn = $("recBtn");
  btn.textContent = isRecording ? "■ Stop recording" : "● Start recording";
  btn.classList.toggle("rec-on", isRecording);
  $("recDot").className = "dot " + (isRecording ? "warn" : "");
  $("recText").textContent = isRecording ? "Recording CSV" : "Recording off";
  replayOn = !!s.replayOn;
  $("replayBar").classList.toggle("show", replayOn);
  document.querySelectorAll(".seg[data-speed]").forEach((b) => b.classList.toggle("active", replayOn && Number(b.dataset.speed) === Number(s.replaySpeed)));
  updateBalance(s.classCounts || {});
  refreshLiveState();
}
function updateBalance(counts) {
  const total = Math.max(1, [0, 1, 2, 3].reduce((a, i) => a + (counts[i] || 0), 0));
  $("balance").innerHTML = [0, 1, 2, 3].map((i) => {
    const c = counts[i] || 0;
    return `<div class="bal"><div class="bal-h"><span>${RISK[i][0] + RISK[i].slice(1).toLowerCase()}</span><b>${c}</b></div>
      <div class="bal-bar"><div style="width:${(c / total) * 100}%; background:${RISK_COLOR[i]}"></div></div></div>`;
  }).join("");
}

const evtSource = new EventSource("/events");
evtSource.addEventListener("init", (e) => {
  const d = JSON.parse(e.data);
  applyStatus(d);
});
evtSource.addEventListener("status", (e) => applyStatus(JSON.parse(e.data)));
evtSource.addEventListener("telemetry", (e) => {
  const d = JSON.parse(e.data);
  $("totalRows").textContent = d.totalRows;
  if (d.replay) {
    $("replayPos").textContent = d.replayIdx;
    $("replayTotal").textContent = d.replayTotal;
  } else {
    updateBalance(d.classCounts);
  }
  renderRecord(d.record, d);
});

/* ============================ LIVE AI ============================ */
evtSource.addEventListener("ml", (e) => {
  const m = JSON.parse(e.data);
  mlLastSeen = Date.now();
  $("aiEmpty").style.display = "none";
  $("aiLive").style.display = "block";
  $("mlLabel").textContent = RISK[m.mlRisk] || "?";
  $("mlLabel").style.color = RISK_COLOR[m.mlRisk] || "";
  $("mlModel").textContent = m.model + " · " + m.totalPredictions + " predictions";
  $("mlConf").textContent = (m.confidence * 100).toFixed(1) + "%";
  $("confBar").style.width = m.confidence * 100 + "%";
  $("mlAgree").textContent = m.agreementPct.toFixed(1) + "%";
  $("mlLatency").textContent = m.latencyMs === null ? "—" : m.latencyMs + " ms";
  $("mlAvgLatency").textContent = m.avgLatencyMs.toFixed(0) + " ms";
  $("aiBig").textContent = RISK[m.mlRisk];
  $("aiBig").style.color = RISK_COLOR[m.mlRisk];
  $("aiDot").className = "dot on";
  $("aiText").textContent = "AI online";
});

setInterval(() => {
  refreshLiveState();
  if (mlLastSeen && Date.now() - mlLastSeen > 8000) {
    $("aiEmpty").style.display = "grid";
    $("aiLive").style.display = "none";
    $("aiBig").textContent = "off";
    $("aiBig").style.color = "";
    $("aiDot").className = "dot";
    $("aiText").textContent = "AI offline";
  }
}, 1000);

/* ============================ ACTIONS ============================ */
async function postJson(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const s = await res.json();
  applyStatus(s);
  return s;
}
function updateTopic() { postJson("/api/topic", { topic: $("topicInput").value }).then(() => toast("Listening on new topic")); }
function toggleRecording() {
  postJson("/api/recording", { recording: !isRecording }).then((s) => toast(s.isRecording ? "Recording live readings to CSV" : "Recording stopped"));
}
function resetCsv() {
  if (confirm("Erase ALL recorded rows in the CSV and start fresh?\nTip: click Download first to keep a copy.")) {
    postJson("/api/reset-csv").then(() => toast("CSV cleared"));
  }
}
function startReplay(speed) {
  postJson("/api/replay", { on: true, speed }).then((s) => {
    if (!s.replayOn) toast("No recorded data to replay yet");
    else toast(`Demo replay started at ${speed}×`);
  });
}
function stopReplay() { postJson("/api/replay", { on: false }).then(() => toast("Demo replay stopped")); }

/* ============================ AI RESULTS ============================ */
const MODEL_INFO = {
  "Random Forest": {
    how: "Builds 150 different decision trees on random parts of the data and lets them vote. The majority answer wins.",
    good: "Very accurate, handles sharp thresholds well, resistant to noisy sensors, shows feature importance.",
    bad: "Slower to train and larger to store than a single tree.",
  },
  "Gradient Boosting": {
    how: "Builds trees one after another; each new tree fixes the mistakes of the previous ones.",
    good: "Often the most accurate on tabular data, fast prediction.",
    bad: "Slowest to train here; can overfit if not tuned.",
  },
  "K-Nearest Neighbors": {
    how: "Finds the 7 most similar past readings and copies their most common risk level.",
    good: "Very simple, almost no training time.",
    bad: "Needs all data at prediction time; sensitive to scaling and noise.",
  },
  "SVM (RBF Kernel)": {
    how: "Draws flexible curved boundaries between the risk levels in the feature space.",
    good: "Strong on medium-sized datasets with clear margins.",
    bad: "Slower on large data, harder to explain.",
  },
  "Decision Tree": {
    how: "A single flowchart of yes/no questions (for example “density ≥ 4.1?”) leading to a risk level.",
    good: "Fastest prediction and fully explainable — small enough to run on the ESP32 itself.",
    bad: "Less accurate than a forest; one tree can be unstable.",
  },
  "Logistic Regression": {
    how: "Draws straight-line (linear) boundaries between risk levels using weighted sums of the sensors.",
    good: "Simple, fast and a good baseline.",
    bad: "Lowest score here because crowd risk changes at sharp thresholds, not in straight lines.",
  },
};

const FIG_INFO = {
  "fig1_class_distribution.png": {
    t: "Class distribution",
    shows: "How many readings were recorded for each risk level.",
    how: "Taller bar = more examples. Very short bars would mean the AI rarely sees that level.",
    take: "Every risk level is represented, so the model can learn all four.",
  },
  "fig2_density_vs_noise.png": {
    t: "Crowd density vs. panic noise",
    shows: "Each dot is one reading placed by its density (x) and noise (y), coloured by risk level.",
    how: "Look for colour groups. Where colours overlap, the AI will find it hardest to decide.",
    take: "Risk rises towards the top-right (dense and loud). Safe and Moderate overlap the most.",
  },
  "fig3_model_comparison.png": {
    t: "Model comparison",
    shows: "Test accuracy and F1-score for all six models side by side.",
    how: "Higher bars are better. Compare the two bars of each model to see if precision/recall are balanced.",
    take: "Tree-based models (Random Forest, Gradient Boosting) score highest; Logistic Regression lowest.",
  },
  "fig4_confusion_matrix.png": {
    t: "Confusion matrix (best model)",
    shows: "Actual risk level (rows) against predicted level (columns) for the test set.",
    how: "Numbers on the diagonal are correct. Off-diagonal numbers are mistakes — check which levels get confused.",
    take: "Most mistakes are between neighbouring levels (Safe ↔ Moderate). Dangerous cases under-rated are the most important errors to discuss.",
  },
  "fig5_feature_importance.png": {
    t: "Feature importance",
    shows: "How much the Random Forest relied on each sensor feature.",
    how: "Longer bar = more influence on the decision.",
    take: "Stress index and crowd density dominate; vibration is lowest because it varied little in the data.",
  },
  "fig6_roc_curves.png": {
    t: "ROC curves",
    shows: "For each risk level, how well the model separates it from the others at every threshold.",
    how: "Curves hugging the top-left corner are best. AUC (area under curve) near 1.0 = excellent, 0.5 = random guessing.",
    take: "High AUC values show the model ranks risk levels reliably even when its top choice is wrong.",
  },
  "fig7_isolation_forest_anomalies.png": {
    t: "Isolation Forest anomaly scores",
    shows: "Scores from an unsupervised detector trained only on normal (Safe/Moderate) readings.",
    how: "Left of the dashed line = flagged as anomaly. Good separation means red (danger) sits left and green (normal) right.",
    take: "The two groups overlap, so it misses many dangerous readings — supervised models perform much better when labels exist.",
  },
};

let sortKey = null;
let sortDir = -1;
let selectedModel = null;

async function loadResults() {
  resultsCache = await (await fetch("/api/results")).json();
  renderResultKpis();
  renderModelTable();
  renderFigures();
  renderDataset();
}

function kpi(label, value, hint, color) {
  return `<div class="panel tile"><div class="k"><span>${label}</span></div>
    <div class="v text" style="${color ? "color:" + color : ""}">${value}</div><div class="hint">${hint}</div></div>`;
}
function renderResultKpis() {
  const r = resultsCache;
  if (!r.models.length) {
    $("resultKpis").innerHTML = kpi("No results", "—", "Run the Step 4 notebook and copy its files into ml/outputs.");
    return;
  }
  const best = r.models[0];
  const inferKey = Object.keys(best).find((k) => k.toLowerCase().startsWith("infer"));
  const fastest = [...r.models].sort((a, b) => Number(a[inferKey]) - Number(b[inferKey]))[0];
  $("resultKpis").innerHTML =
    kpi("Best model", best.Model, "Highest F1-score on the hidden test set") +
    kpi("Best F1-score", best["F1-Score (%)"] + "%", "Balance of precision and recall", cssVar("--accent")) +
    kpi("Fastest model", fastest.Model, `${fastest[inferKey]} ms per prediction`) +
    kpi("Live AI agreement", r.live.agreementPct === null ? "—" : r.live.agreementPct.toFixed(1) + "%",
      r.live.predictions ? `${r.live.predictions} live predictions logged` : "Empty until Step 5 live AI has run") +
    kpi("Avg round-trip", r.live.avgLatencyMs === null ? "—" : r.live.avgLatencyMs.toFixed(0) + " ms",
      r.live.avgLatencyMs === null ? "Needs Wokwi + Step 5 running together" : "Cloud → AI → back");
}

function renderModelTable() {
  const models = resultsCache.models;
  const table = $("modelTable");
  if (!models.length) {
    table.innerHTML = '<tr><td class="muted">No results yet.</td></tr>';
    return;
  }
  const cols = Object.keys(models[0]);
  const bestName = models[0].Model;
  let rows = [...models];
  if (sortKey) {
    rows.sort((a, b) => {
      const x = a[sortKey], y = b[sortKey];
      const nx = Number(x), ny = Number(y);
      const cmp = isNaN(nx) || isNaN(ny) ? String(x).localeCompare(String(y)) : nx - ny;
      return cmp * sortDir;
    });
  }
  let html = "<tr>" + cols.map((c) => `<th onclick="sortBy('${c}')">${c}${sortKey === c ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("") + "</tr>";
  for (const m of rows) {
    const cls = ["clickable", m.Model === bestName ? "best" : "", m.Model === selectedModel ? "sel" : ""].join(" ");
    html += `<tr class="${cls}" onclick="showModelInfo('${m.Model}')">` + cols.map((c) => `<td>${m[c]}</td>`).join("") + "</tr>";
  }
  table.innerHTML = html;
}
function sortBy(col) {
  if (sortKey === col) sortDir = -sortDir;
  else { sortKey = col; sortDir = col === "Model" ? 1 : -1; }
  renderModelTable();
}
function showModelInfo(name) {
  selectedModel = name;
  renderModelTable();
  const info = MODEL_INFO[name];
  const m = resultsCache.models.find((x) => x.Model === name);
  const box = $("modelInfo");
  if (!info || !m) { box.classList.remove("show"); return; }
  box.innerHTML = `<h4>${name}</h4>
    <div class="muted">Your result: <b style="color:var(--text)">${m["F1-Score (%)"]}% F1</b> · ${m["Test Accuracy (%)"]}% accuracy</div>
    <div class="mi-grid">
      <div><b>How it works</b>${info.how}</div>
      <div><b>Strengths</b>${info.good}</div>
      <div><b>Weaknesses</b>${info.bad}</div>
    </div>`;
  box.classList.add("show");
}

function renderFigures() {
  const figs = resultsCache.figures;
  $("figGrid").innerHTML = figs.map((f, i) => {
    const info = FIG_INFO[f] || { t: f, shows: "", how: "", take: "" };
    return `<div class="panel fig">
      <img src="/outputs/${f}?t=${Date.now()}" alt="${info.t}" onclick="openFig(this.src)" />
      <div class="fig-body">
        <h4>Fig. ${i + 1} · ${info.t}</h4>
        <p>${info.shows}</p>
        <span class="lbl">How to read it</span><p>${info.how}</p>
        <span class="lbl">Key takeaway</span><p>${info.take}</p>
      </div></div>`;
  }).join("") || '<div class="muted">No figures found in ml/outputs.</div>';
}
function openFig(src) {
  $("lightboxImg").src = src;
  $("lightbox").style.display = "flex";
}

/* ============================ DATASET ============================ */
function renderDataset() {
  const d = resultsCache.dataset;
  $("dataKpis").innerHTML =
    kpi("Total readings", d.rows, "Rows in crowd_simulation_data.csv") +
    kpi("Unique situations", d.uniqueStates, "Different sensor combinations (variety)") +
    kpi("Features per reading", "8", "7 sensor values + 1 engineered stress index") +
    kpi("Risk classes", "4", "Safe · Moderate · High · Critical");

  const names = {
    aerial_density: ["Crowd density", "p/m²"], noise_db: ["Panic noise", "dB"], vib_g: ["Barrier vibration", "g"],
    temp_c: ["Temperature", "°C"], humidity_pct: ["Humidity", "%"], heat_index_c: ["Heat index", "°C"],
  };
  let t = "<tr><th>Sensor</th><th>Min</th><th>Max</th><th>Unit</th></tr>";
  for (const [k, [label, unit]] of Object.entries(names)) {
    const v = d.ranges[k];
    if (v) t += `<tr><td>${label}</td><td>${v.min.toFixed(2)}</td><td>${v.max.toFixed(2)}</td><td class="muted">${unit}</td></tr>`;
  }
  $("rangeTable").innerHTML = t;

  const counts = [0, 1, 2, 3].map((i) => d.classCounts[i] || 0);
  if (classChart) classChart.destroy();
  classChart = new Chart($("classChart"), {
    type: "bar",
    data: { labels: ["Safe", "Moderate", "High", "Critical"], datasets: [{ data: counts, backgroundColor: RISK_COLOR, borderRadius: 6, barThickness: 46 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { grid: { display: false } }, y: {} } },
  });
  applyChartTheme();
}

/* ============================ ARCHITECTURE DIAGRAMS ============================ */
const DIAGRAMS = {
  system: {
    title: "① System architecture",
    sub: "All components and how they connect",
    src: `flowchart LR
  subgraph L1["① Sensing and Embedded · Wokwi"]
    direction TB
    uav["Drone density feed<br/>slider · GPIO 34"]
    mic["Panic noise<br/>slider · GPIO 35"]
    gate["Ultrasonic gates<br/>HC-SR04 x2"]
    env["DHT22 · PIR · MPU6050"]
    esp["ESP32 DevKit<br/>sensor fusion + edge rules"]
    alarm["Local alarm<br/>OLED · LEDs · buzzer"]
    uav --> esp
    mic --> esp
    gate --> esp
    env --> esp
    esp --> alarm
  end
  subgraph L3["③ Cloud and Visualization"]
    direction TB
    broker["MQTT broker<br/>HiveMQ"]
    dash["Command center<br/>this web app"]
    csv[("CSV dataset")]
    broker --> dash
    dash --> csv
  end
  subgraph L2["② Processing and AI · Python"]
    direction TB
    train["Training notebook<br/>6 models compared"]
    model["Best model<br/>Random Forest"]
    live["Live inference<br/>Google Colab"]
    train --> model
    model --> live
  end
  esp -- "JSON telemetry · 1 Hz" --> broker
  csv --> train
  broker -- "telemetry" --> live
  live -- "prediction 0-3" --> broker
  broker -- "ml_alert" --> esp
  classDef l1 stroke:#22c55e,stroke-width:2px
  classDef l2 stroke:#8b5cf6,stroke-width:2px
  classDef l3 stroke:#2dd4bf,stroke-width:2px
  class uav,mic,gate,env,esp,alarm l1
  class train,model,live l2
  class broker,dash,csv l3`,
  },
  flow: {
    title: "② Data flowchart",
    sub: "The journey of one reading, every second",
    src: `flowchart TD
  fa(["Every 1 second"]) --> fb["ESP32 reads 9 sensor values"]
  fb --> fc["Compute edge risk score"]
  fc --> fd["Update OLED · LEDs · buzzer"]
  fc --> fe["Publish JSON to MQTT broker"]
  fe --> ff["Command center shows live values"]
  ff --> fg{"Recording on?"}
  fg -- "yes" --> fh[("Append row to CSV")]
  fg -- "no" --> fi["Display only"]
  fe --> fj["Colab AI receives reading"]
  fj --> fk["Prepare 8 features<br/>same cleaning as training"]
  fk --> fl["Random Forest predicts<br/>level + confidence"]
  fl --> fm["Publish ml_alert + ml_detail"]
  fm --> fn["ESP32 shows ML tag on OLED"]
  fm --> fo["Dashboard AI panel + latency"]`,
  },
  decision: {
    title: "③ Risk decision logic",
    sub: "How the ESP32 edge rules decide the risk level",
    src: `flowchart TD
  d_s(["New sensor reading"]) --> d_p1["Density points<br/>≥2.0 → 1 · ≥3.5 → 2 · ≥5.0 → 4"]
  d_p1 --> d_p2["Surge points<br/>≥0.2/s → 1 · ≥0.4/s → 2"]
  d_p2 --> d_p3["Noise points<br/>≥78 dB → 1 · ≥90 dB → 2"]
  d_p3 --> d_p4["Vibration points<br/>≥0.25 g → 1 · ≥0.6 g → 2"]
  d_p4 --> d_p5["Heat points<br/>heat index ≥38 °C → 1"]
  d_p5 --> d_q1{"Score ≥ 6 or<br/>density ≥ 5.2?"}
  d_q1 -- "yes" --> d_c3["CRITICAL"]
  d_q1 -- "no" --> d_q2{"Score ≥ 4?"}
  d_q2 -- "yes" --> d_c2["HIGH"]
  d_q2 -- "no" --> d_q3{"Score ≥ 2?"}
  d_q3 -- "yes" --> d_c1["MODERATE"]
  d_q3 -- "no" --> d_c0["SAFE"]
  d_c3 --> d_ai{"AI prediction in<br/>last 6 seconds?"}
  d_c2 --> d_ai
  d_c1 --> d_ai
  d_c0 --> d_ai
  d_ai -- "yes" --> d_f1["Final = higher of edge and AI"]
  d_ai -- "no" --> d_f2["Final = edge rule only"]
  classDef c3 fill:#ef4444,stroke:#ef4444,color:#ffffff
  classDef c2 fill:#f97316,stroke:#f97316,color:#ffffff
  classDef c1 fill:#eab308,stroke:#eab308,color:#1a1a1a
  classDef c0 fill:#22c55e,stroke:#22c55e,color:#ffffff
  class d_c3 c3
  class d_c2 c2
  class d_c1 c1
  class d_c0 c0`,
  },
  pipeline: {
    title: "④ ML pipeline",
    sub: "From simulation data to a live AI model",
    src: `flowchart TD
  pa["Wokwi simulation<br/>4 crowd scenarios"] --> pb[("541 readings<br/>CSV")]
  pb --> pc["Clean outliers<br/>temp capped 15-45 °C"]
  pc --> pd["Feature engineering<br/>stress index"]
  pd --> pe["Split 75 / 25<br/>before adding noise"]
  pd --> pk["Isolation Forest<br/>unsupervised check"]
  pe --> pf["Add realistic<br/>sensor noise x3"]
  pf --> pg["Train 6 classifiers<br/>5-fold group CV"]
  pg --> ph["Evaluate<br/>accuracy · F1 · confusion · ROC"]
  ph --> pi["Best model<br/>Random Forest"]
  pi --> pj["Live closed-loop<br/>inference"]`,
  },
};

const NODE_INFO = {
  uav: { t: "Drone density feed", l: "Layer 1 · Sensing", x: "Represents a drone camera running a crowd-counting model (YOLOv8 or CSRNet) that outputs people per m². In the simulation, the slider pot_density gives 0–7 p/m².", kv: [["Wokwi part", "Slide potentiometer"], ["Pin", "GPIO 34 (ADC1, works with Wi-Fi)"], ["Real device", "Drone + Jetson / Raspberry Pi"]] },
  mic: { t: "Panic noise sensor", l: "Layer 1 · Sensing", x: "Crowd sound level. Screaming above ~85 dB is a strong panic indicator. Simulated by slider pot_noise (40–110 dB).", kv: [["Wokwi part", "Slide potentiometer"], ["Pin", "GPIO 35 (ADC1)"], ["Real device", "MAX9814 / KY-037 microphone"]] },
  gate: { t: "Ultrasonic gate counters", l: "Layer 1 · Sensing", x: "Two HC-SR04 sensors at the entry and exit. When something passes closer than 80 cm, one person is counted (edge detection avoids double counting).", kv: [["Entry pins", "TRIG 18 · ECHO 19"], ["Exit pins", "TRIG 16 · ECHO 17"], ["Output", "net_inflow = in − out"]] },
  env: { t: "Environment sensors", l: "Layer 1 · Sensing", x: "DHT22 measures temperature and humidity (heat stress). PIR detects movement. MPU6050 measures barrier vibration with gravity removed.", kv: [["DHT22", "GPIO 4"], ["PIR", "GPIO 27"], ["MPU6050", "I2C 0x68 · SDA 21 / SCL 22"]] },
  esp: { t: "ESP32 DevKit", l: "Layer 1 · Embedded", x: "The microcontroller. Every second it reads all sensors, calculates a danger-point score (edge rules), drives the local alarm and publishes JSON over Wi-Fi. It also listens for AI predictions and uses the higher of the two levels.", kv: [["Language", "Arduino C++"], ["Loop", "Non-blocking millis(), 1 Hz"], ["Failsafe", "Works offline with edge rules"]] },
  alarm: { t: "Local alarm", l: "Layer 1 · Embedded", x: "On-site warning that works even without internet: SSD1306 OLED shows values and risk, green/yellow/red LEDs show level, buzzer beeps on High and Critical.", kv: [["OLED", "I2C 0x3C"], ["LEDs", "GPIO 25 / 26 / 33"], ["Buzzer", "GPIO 32"]] },
  broker: { t: "MQTT broker (HiveMQ)", l: "Layer 3 · Cloud", x: "A public message server on the internet. Devices publish messages to a topic and anyone subscribed to that topic receives them instantly — like a YouTube channel for sensor data.", kv: [["Address", "broker.hivemq.com:1883"], ["Telemetry topic", "…/zone1/telemetry"], ["AI topics", "…/ml_alert · …/ml_detail"]] },
  dash: { t: "Command center (this app)", l: "Layer 3 · Visualization", x: "A Node.js server subscribes to the MQTT topics and streams updates to this browser page. It also records the CSV, logs AI predictions and measures latency.", kv: [["Backend", "Node.js · mqtt.js"], ["Frontend", "HTML · CSS · Chart.js · Mermaid"], ["Address", "localhost:3000"]] },
  csv: { t: "CSV dataset", l: "Layer 3 · Storage", x: "Every recorded reading becomes one row in data/crowd_simulation_data.csv. This file is the training data for the AI.", kv: [["Rows", "541"], ["Columns", "14"], ["Label", "local_risk (0–3)"]] },
  train: { t: "Training notebook", l: "Layer 2 · AI", x: "Google Colab notebook that cleans the data, engineers the stress index, adds realistic sensor noise and trains six classifiers, then produces seven result figures.", kv: [["File", "ml/crowd_stampede_ml_colab.ipynb"], ["Library", "scikit-learn"], ["Output", "Tables + figures + model .pkl"]] },
  model: { t: "Best model · Random Forest", l: "Layer 2 · AI", x: "150 decision trees voting together. It achieved about 89.6% F1-score on the hidden test set and relies mostly on the stress index and crowd density.", kv: [["F1-score", "≈ 89.6%"], ["Prediction time", "≈ 0.06 ms"], ["File", "best_stampede_model.pkl"]] },
  live: { t: "Live inference (Colab)", l: "Layer 2 · AI", x: "Loads the saved model, subscribes to telemetry, prepares the same 8 features and publishes a prediction back for every reading — closing the loop.", kv: [["File", "ml/step5_live_ai_colab.ipynb"], ["Sends", "ml_alert (0–3) + ml_detail (JSON)"], ["Library", "paho-mqtt"]] },

  fa: { t: "1 Hz cycle", l: "Data flow", x: "The ESP32 runs this whole cycle once per second using non-blocking timing." },
  fb: { t: "Read sensors", l: "Data flow", x: "Density, surge rate, noise, vibration, temperature, humidity, heat index, gate counts and motion are read or calculated." },
  fc: { t: "Edge risk score", l: "Data flow", x: "Danger points are added up (see diagram ③) to give Safe, Moderate, High or Critical — instantly, on the device." },
  fd: { t: "Local alarm", l: "Data flow", x: "LEDs, buzzer and OLED react immediately, even if the internet is down." },
  fe: { t: "Publish to MQTT", l: "Data flow", x: "The reading is sent as a small JSON message over Wi-Fi to the broker topic." },
  ff: { t: "Live display", l: "Data flow", x: "This app receives the message and updates every value, chart and the risk banner." },
  fg: { t: "Recording switch", l: "Data flow", x: "Controlled by the Start/Stop recording button in the Details panel." },
  fh: { t: "Save to CSV", l: "Data flow", x: "The reading is appended as a new row in the dataset file." },
  fi: { t: "Display only", l: "Data flow", x: "When recording is off, readings are shown but not saved." },
  fj: { t: "AI receives reading", l: "Data flow", x: "The Colab notebook is subscribed to the same telemetry topic." },
  fk: { t: "Feature preparation", l: "Data flow", x: "Live data must be cleaned exactly like the training data, otherwise the model gets inputs it never learned." },
  fl: { t: "Prediction", l: "Data flow", x: "The Random Forest outputs a risk level and a confidence (share of trees that voted for it)." },
  fm: { t: "Publish prediction", l: "Data flow", x: "A plain number goes to the ESP32; a detailed JSON message goes to this app." },
  fn: { t: "ESP32 uses AI", l: "Data flow", x: "The OLED shows [ML]. The final level is the higher of edge and AI, so AI can only add caution." },
  fo: { t: "Dashboard AI panel", l: "Data flow", x: "Shows the AI level, confidence, agreement with the edge rules and round-trip latency." },

  d_s: { t: "New reading", l: "Decision logic", x: "The scoring runs on every new reading." },
  d_p1: { t: "Density points", l: "Decision logic", x: "The strongest factor — up to 4 points. Above 5 people/m² people lose control of their movement." },
  d_p2: { t: "Surge points", l: "Decision logic", x: "Rapid increase in density means a surge is building." },
  d_p3: { t: "Noise points", l: "Decision logic", x: "Loud screaming indicates panic." },
  d_p4: { t: "Vibration points", l: "Decision logic", x: "Barrier shaking means people are pushing hard." },
  d_p5: { t: "Heat points", l: "Decision logic", x: "Heat stress causes fainting and panic in dense crowds." },
  d_q1: { t: "Critical check", l: "Decision logic", x: "6 or more points, or density alone at 5.2+, means Critical." },
  d_q2: { t: "High check", l: "Decision logic", x: "4–5 points means High." },
  d_q3: { t: "Moderate check", l: "Decision logic", x: "2–3 points means Moderate; 0–1 means Safe." },
  d_ai: { t: "AI available?", l: "Decision logic", x: "If an AI prediction arrived in the last 6 seconds it is combined; otherwise the ESP32 falls back safely to its own rules." },
  d_f1: { t: "Combine edge + AI", l: "Decision logic", x: "Taking the higher level means the AI can raise an alarm earlier but can never silence the edge rules." },
  d_f2: { t: "Edge only", l: "Decision logic", x: "Safety does not depend on the internet or the AI server." },
  d_c0: { t: "SAFE", l: "Risk level", x: "Normal monitoring. Green LED." },
  d_c1: { t: "MODERATE", l: "Risk level", x: "Watch entry gates. Yellow LED." },
  d_c2: { t: "HIGH", l: "Risk level", x: "Divert crowd, make announcements. Yellow LED + short beep." },
  d_c3: { t: "CRITICAL", l: "Risk level", x: "Open emergency exits, stop inflow. Red LED + alarm." },

  pa: { t: "Wokwi simulation", l: "ML pipeline", x: "Data was generated by moving the virtual sensors through Safe, Moderate, High and Critical scenarios." },
  pb: { t: "Recorded dataset", l: "ML pipeline", x: "541 readings with 254 unique sensor situations, saved automatically by this app." },
  pc: { t: "Cleaning", l: "ML pipeline", x: "Unrealistic simulator values (temperature above 50 °C) are capped to a realistic range." },
  pd: { t: "Feature engineering", l: "ML pipeline", x: "A stress index combines density (45%), noise (25%), vibration (20%) and heat (10%) into one number." },
  pe: { t: "Train / test split", l: "ML pipeline", x: "75% for training, 25% hidden for testing. Splitting happens before adding noise to prevent data leakage." },
  pf: { t: "Sensor noise", l: "ML pipeline", x: "Realistic random errors are added (drone ±0.45 p/m², mic ±4.5 dB, IMU ±0.1 g, DHT22 ±1 °C) to test robustness." },
  pg: { t: "Training", l: "ML pipeline", x: "Six classifiers are trained and checked with 5-fold group cross-validation." },
  ph: { t: "Evaluation", l: "ML pipeline", x: "Accuracy, precision, recall, F1, confusion matrix, ROC curves and timing are measured." },
  pi: { t: "Best model", l: "ML pipeline", x: "Random Forest had the highest F1-score and is saved as best_stampede_model.pkl." },
  pj: { t: "Live inference", l: "ML pipeline", x: "The saved model predicts on live Wokwi data and sends results back to the ESP32 and this app." },
  pk: { t: "Isolation Forest", l: "ML pipeline", x: "An unsupervised comparison trained only on normal readings — inspired by Alzahrani & Algethami (2025)." },
};

let currentDiagram = "system";
let diagramDirty = true;
let diagramCounter = 0;

let diagramNaturalW = 0;
let diagramScale = 1;

function applyDiagramScale() {
  const svgEl = $("diagram").querySelector("svg");
  if (!svgEl || !diagramNaturalW) return;
  svgEl.style.width = Math.round(diagramNaturalW * diagramScale) + "px";
  svgEl.style.height = "auto";
}
function fitDiagram() {
  const box = $("diagram");
  if (!diagramNaturalW) return;
  const avail = box.clientWidth - 40;
  diagramScale = Math.max(0.35, Math.min(1.25, avail / diagramNaturalW));
  applyDiagramScale();
}
function zoomDiagram(f) {
  diagramScale = Math.max(0.3, Math.min(3, diagramScale * f));
  applyDiagramScale();
}
window.addEventListener("resize", () => { if ($("view-arch").classList.contains("active")) fitDiagram(); });

function mermaidConfig() {
  const dark = document.documentElement.dataset.theme === "dark";
  return {
    startOnLoad: false,
    securityLevel: "loose",
    theme: "base",
    flowchart: { curve: "basis", htmlLabels: true, padding: 14, nodeSpacing: 36, rankSpacing: 48, useMaxWidth: false },
    themeVariables: dark
      ? { fontFamily: "Inter", fontSize: "14px", background: "#111214", primaryColor: "#1c1e22", primaryTextColor: "#ececee", primaryBorderColor: "#3a3e45", lineColor: "#6d727b", secondaryColor: "#16171a", tertiaryColor: "#16171a", clusterBkg: "#0d0e10", clusterBorder: "#31343a", edgeLabelBackground: "#111214", titleColor: "#a0a5ae" }
      : { fontFamily: "Inter", fontSize: "14px", background: "#ffffff", primaryColor: "#f8f9fb", primaryTextColor: "#16181c", primaryBorderColor: "#c9cdd4", lineColor: "#8a909a", secondaryColor: "#f3f4f6", tertiaryColor: "#f3f4f6", clusterBkg: "#fbfbfc", clusterBorder: "#d3d7de", edgeLabelBackground: "#ffffff", titleColor: "#555c67" },
  };
}

async function renderDiagram(name) {
  currentDiagram = name;
  const def = DIAGRAMS[name];
  $("diagTitle").textContent = def.title;
  $("diagSub").textContent = def.sub;
  const el = $("diagram");
  if (typeof mermaid === "undefined") {
    el.innerHTML = '<div class="muted pad">Diagram library could not load (no internet?). Refresh when online.</div>';
    return;
  }
  try {
    mermaid.initialize(mermaidConfig());
    const { svg } = await mermaid.render("mmd-" + name + "-" + ++diagramCounter, def.src);
    el.innerHTML = svg;
    const svgEl = el.querySelector("svg");
    const vb = svgEl.viewBox && svgEl.viewBox.baseVal;
    diagramNaturalW = vb && vb.width ? vb.width : svgEl.getBoundingClientRect().width;
    fitDiagram();
    el.querySelectorAll("g.node").forEach((n) => {
      let id = n.getAttribute("data-id");
      if (!id) {
        const m = (n.id || "").match(/flowchart-(.+)-\d+$/);
        id = m && m[1];
      }
      if (id && NODE_INFO[id]) {
        n.classList.add("clickable");
        n.addEventListener("click", () => {
          el.querySelectorAll("g.node.active-node").forEach((x) => x.classList.remove("active-node"));
          n.classList.add("active-node");
          showNodeInfo(id);
        });
      }
    });
    diagramDirty = false;
  } catch (err) {
    el.innerHTML = `<div class="muted pad">Could not draw this diagram: ${err.message || err}</div>`;
  }
}
function selectDiagram(name) {
  document.querySelectorAll(".seg-tab").forEach((b) => b.classList.toggle("active", b.dataset.diag === name));
  $("nodeInfo").innerHTML = '<div class="muted">Select any box in the diagram to see what it is, what it does, and how it maps to real hardware.</div>';
  renderDiagram(name);
}
function showNodeInfo(id) {
  const n = NODE_INFO[id];
  $("nodeInfo").innerHTML = `
    <div class="ni-layer">${n.l}</div>
    <div class="ni-title">${n.t}</div>
    <div class="ni-text">${n.x}</div>
    ${n.kv ? `<div class="ni-kv">${n.kv.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("")}</div>` : ""}`;
}

/* ============================ GUIDE ============================ */
function buildSensorGuide() {
  $("sensorGuide").innerHTML = "<tr><th>Sensor</th><th>What it measures</th><th>Real device</th><th>In Wokwi</th><th>Danger rule</th></tr>" +
    SENSORS.map((s) => `<tr><td><b style="color:${s.color}">${s.name}</b></td><td>${s.what}</td><td>${s.hw}</td><td>${s.wokwi}</td><td>${s.rule}</td></tr>`).join("");
}

/* ============================ INIT ============================ */
(function init() {
  buildSensorList();
  buildTiles();
  buildSensorGuide();
  selectSensor("density");
  const savedTheme = localStorage.getItem("cg-theme") || "dark";
  applyTheme(savedTheme);
  const explain = localStorage.getItem("cg-explain") === "1";
  $("explainToggle").checked = explain;
  document.body.classList.toggle("explain", explain);
  updateBalance({});
  refreshLiveState();
})();
