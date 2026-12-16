/**
 * Live IoT Dashboard & Automatic CSV Recorder
 * Layer 3: Receives real-time JSON telemetry from Wokwi ESP32 over MQTT,
 * saves readings into data/crowd_simulation_data.csv, and streams live updates
 * to a browser dashboard at http://localhost:3000.
 */

const http = require("http");
const fs = require("fs");
const path = require("path");
const mqtt = require("mqtt");

const PORT = process.env.PORT || 3000;
const MQTT_BROKER = "mqtt://broker.hivemq.com:1883";

// Default topic matches wokwi/sketch.ino (can be changed live from the dashboard UI!)
let currentTopic = process.env.MQTT_TOPIC || "crowd_stampede/amiisha11/zone1/telemetry";
let isRecording = false; // data collection is finished; switch ON from the Live tab if you need more rows

// CSV output file path
const DATA_DIR = path.join(__dirname, "..", "data");
const CSV_PATH = path.join(DATA_DIR, "crowd_simulation_data.csv");
const CSV_HEADER =
  "received_iso,timestamp_ms,aerial_density,density_rate,entry_dist_cm,exit_dist_cm,net_inflow,pir_motion,temp_c,humidity_pct,heat_index_c,noise_db,vib_g,local_risk\n";

fs.mkdirSync(DATA_DIR, { recursive: true });
if (!fs.existsSync(CSV_PATH)) {
  fs.writeFileSync(CSV_PATH, CSV_HEADER, "utf8");
}

// Live ML prediction log (for the Results section: agreement rate + cloud latency)
const ML_LOG_PATH = path.join(DATA_DIR, "ml_live_predictions_log.csv");
const ML_LOG_HEADER = "received_iso,timestamp_ms,edge_risk,ml_risk,ml_confidence,round_trip_latency_ms\n";
if (!fs.existsSync(ML_LOG_PATH)) {
  fs.writeFileSync(ML_LOG_PATH, ML_LOG_HEADER, "utf8");
}
const telemetryArrival = new Map(); // timestamp_ms -> { arrivedAt, edgeRisk }
let mlStats = { total: 0, agree: 0, latencySum: 0 };

function mlTopicFor(topic) {
  return topic.replace(/\/telemetry$/, "/ml_detail");
}

// Track live stats & connected browser SSE clients
let totalRows = 0;
let classCounts = { 0: 0, 1: 0, 2: 0, 3: 0 };
let recentHistory = [];
let mqttConnected = false;
const sseClients = new Set();

// Load existing CSV counts on startup so progress persists across restarts
function loadExistingStats() {
  totalRows = 0;
  classCounts = { 0: 0, 1: 0, 2: 0, 3: 0 };
  if (!fs.existsSync(CSV_PATH)) return;
  const lines = fs.readFileSync(CSV_PATH, "utf8").trim().split("\n");
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",");
    if (cols.length >= 14) {
      totalRows++;
      const risk = parseInt(cols[13], 10);
      if (risk >= 0 && risk <= 3) classCounts[risk]++;
    }
  }
}
loadExistingStats();

function broadcastSSE(eventName, payload) {
  const frame = `event: ${eventName}\ndata: ${JSON.stringify(payload)}\n\n`;
  for (const res of sseClients) {
    try {
      res.write(frame);
    } catch {
      sseClients.delete(res);
    }
  }
}

// ======================== MQTT CLIENT ========================
const mqttClient = mqtt.connect(MQTT_BROKER, {
  clientId: `crowd-dashboard-${Math.floor(Math.random() * 1e6)}`,
  reconnectPeriod: 3000,
});

mqttClient.on("connect", () => {
  mqttConnected = true;
  console.log(`[MQTT] Connected to ${MQTT_BROKER}`);
  subscribeToTopic(currentTopic);
  subscribeToTopic(mlTopicFor(currentTopic));
  broadcastSSE("status", getStatusPayload());
});

mqttClient.on("close", () => {
  mqttConnected = false;
  broadcastSSE("status", getStatusPayload());
});

mqttClient.on("error", (err) => {
  console.error("[MQTT] Error:", err.message);
});

function subscribeToTopic(topic) {
  mqttClient.subscribe(topic, (err) => {
    if (err) {
      console.error("[MQTT] Subscribe error:", err.message);
    } else {
      console.log(`[MQTT] Listening on topic: ${topic}`);
    }
  });
}

mqttClient.on("message", (topic, message) => {
  // ---- Live ML prediction coming back from the Colab AI server ----
  if (topic === mlTopicFor(currentTopic)) {
    try {
      const ml = JSON.parse(message.toString());
      const ts = Number(ml.timestamp_ms ?? -1);
      const sent = telemetryArrival.get(ts);
      const latencyMs = sent ? Date.now() - sent.arrivedAt : null;
      const edgeRisk = sent ? sent.edgeRisk : Number(ml.edge_risk ?? -1);
      const mlRisk = Number(ml.ml_risk);
      const conf = Number(ml.confidence ?? 0);

      mlStats.total++;
      if (edgeRisk === mlRisk) mlStats.agree++;
      if (latencyMs !== null) mlStats.latencySum += latencyMs;

      fs.appendFileSync(
        ML_LOG_PATH,
        `${new Date().toISOString()},${ts},${edgeRisk},${mlRisk},${conf.toFixed(3)},${latencyMs ?? ""}\n`,
        "utf8"
      );

      broadcastSSE("ml", {
        mlRisk,
        edgeRisk,
        confidence: conf,
        latencyMs,
        model: ml.model || "ML Model",
        agreementPct: mlStats.total ? (mlStats.agree / mlStats.total) * 100 : 0,
        avgLatencyMs: mlStats.total ? mlStats.latencySum / mlStats.total : 0,
        totalPredictions: mlStats.total,
      });
    } catch (err) {
      console.warn("[ML] Ignored bad ML message:", err.message);
    }
    return;
  }

  if (topic !== currentTopic) return;
  if (replay.on) stopReplay(); // real ESP32 data arrived -> leave demo mode automatically
  try {
    const data = JSON.parse(message.toString());
    const receivedIso = new Date().toISOString();
    const record = {
      received_iso: receivedIso,
      timestamp_ms: Number(data.timestamp_ms ?? 0),
      aerial_density: Number(data.aerial_density ?? 0),
      density_rate: Number(data.density_rate ?? 0),
      entry_dist_cm: Number(data.entry_dist_cm ?? 400),
      exit_dist_cm: Number(data.exit_dist_cm ?? 400),
      net_inflow: Number(data.net_inflow ?? 0),
      pir_motion: Number(data.pir_motion ?? 0),
      temp_c: Number(data.temp_c ?? 0),
      humidity_pct: Number(data.humidity_pct ?? 0),
      heat_index_c: Number(data.heat_index_c ?? 0),
      noise_db: Number(data.noise_db ?? 40),
      vib_g: Number(data.vib_g ?? 0),
      local_risk: Number(data.local_risk ?? 0),
      risk_label: data.risk_label || ["SAFE", "MODERATE", "HIGH", "CRITICAL"][data.local_risk ?? 0] || "SAFE",
    };

    if (isRecording) {
      const row =
        [
          record.received_iso,
          record.timestamp_ms,
          record.aerial_density.toFixed(2),
          record.density_rate.toFixed(3),
          record.entry_dist_cm.toFixed(1),
          record.exit_dist_cm.toFixed(1),
          record.net_inflow,
          record.pir_motion,
          record.temp_c.toFixed(1),
          record.humidity_pct.toFixed(1),
          record.heat_index_c.toFixed(1),
          record.noise_db.toFixed(1),
          record.vib_g.toFixed(3),
          record.local_risk,
        ].join(",") + "\n";

      fs.appendFileSync(CSV_PATH, row, "utf8");
      totalRows++;
      if (record.local_risk >= 0 && record.local_risk <= 3) {
        classCounts[record.local_risk]++;
      }
    }

    recentHistory.push(record);
    if (recentHistory.length > 60) recentHistory.shift();

    // Remember arrival time so we can measure ESP32 -> Cloud AI -> back latency
    telemetryArrival.set(record.timestamp_ms, { arrivedAt: Date.now(), edgeRisk: record.local_risk });
    if (telemetryArrival.size > 200) {
      telemetryArrival.delete(telemetryArrival.keys().next().value);
    }

    broadcastSSE("telemetry", {
      record,
      totalRows,
      classCounts,
      isRecording,
    });
  } catch (err) {
    console.warn("[MQTT] Ignored non-JSON message:", err.message);
  }
});

function getStatusPayload() {
  return {
    mqttConnected,
    currentTopic,
    isRecording,
    totalRows,
    classCounts,
    csvPath: CSV_PATH,
    replayOn: replay.on,
    replaySpeed: replay.speed,
  };
}

// ======================== DEMO REPLAY ========================
// Plays back the recorded CSV through the live screen when Wokwi is not running.
// Replayed rows are NEVER written back to the CSV.
const replay = { on: false, timer: null, rows: [], idx: 0, speed: 1 };

function stopReplay() {
  if (replay.timer) clearInterval(replay.timer);
  replay.timer = null;
  replay.on = false;
  broadcastSSE("status", getStatusPayload());
}

function startReplay(speed) {
  const rows = readCsvRows(CSV_PATH);
  if (!rows.length) return false;
  if (replay.timer) clearInterval(replay.timer);
  replay.rows = rows;
  replay.idx = 0;
  replay.speed = speed;
  replay.on = true;
  replay.timer = setInterval(() => {
    const r = replay.rows[replay.idx % replay.rows.length];
    replay.idx++;
    const risk = Number(r.local_risk ?? 0);
    // Same cleaning as the ML notebook: cap unrealistic simulator temperature spikes
    const rawTemp = Number(r.temp_c ?? 28);
    const hum = Number(r.humidity_pct ?? 55);
    const temp = Math.min(45, Math.max(15, rawTemp));
    let heat = Number(r.heat_index_c ?? temp);
    if (heat > 60 || rawTemp !== temp) heat = Math.min(55, temp + 0.1 * hum - 1.5);
    const record = {
      received_iso: new Date().toISOString(),
      timestamp_ms: Number(r.timestamp_ms ?? 0),
      aerial_density: Number(r.aerial_density ?? 0),
      density_rate: Number(r.density_rate ?? 0),
      entry_dist_cm: Number(r.entry_dist_cm ?? 400),
      exit_dist_cm: Number(r.exit_dist_cm ?? 400),
      net_inflow: Number(r.net_inflow ?? 0),
      pir_motion: Number(r.pir_motion ?? 0),
      temp_c: temp,
      humidity_pct: hum,
      heat_index_c: heat,
      noise_db: Number(r.noise_db ?? 40),
      vib_g: Number(r.vib_g ?? 0),
      local_risk: risk,
      risk_label: ["SAFE", "MODERATE", "HIGH", "CRITICAL"][risk] || "SAFE",
      replay: true,
    };
    broadcastSSE("telemetry", {
      record,
      totalRows,
      classCounts,
      isRecording,
      replay: true,
      replayIdx: ((replay.idx - 1) % replay.rows.length) + 1,
      replayTotal: replay.rows.length,
    });
  }, Math.max(100, Math.round(1000 / speed)));
  broadcastSSE("status", getStatusPayload());
  return true;
}

// ======================== RESULTS (for the AI Results & Dataset tabs) ========================
const OUTPUTS_DIR = path.join(__dirname, "..", "ml", "outputs");

function readCsvRows(filePath) {
  if (!fs.existsSync(filePath)) return [];
  const lines = fs.readFileSync(filePath, "utf8").trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const header = lines[0].split(",");
  return lines.slice(1).map((line) => {
    const cols = line.split(",");
    const obj = {};
    header.forEach((h, i) => (obj[h] = cols[i]));
    return obj;
  });
}

function buildResultsPayload() {
  const models = readCsvRows(path.join(OUTPUTS_DIR, "model_comparison_results.csv"));

  const rows = readCsvRows(CSV_PATH);
  const classCountsAll = { 0: 0, 1: 0, 2: 0, 3: 0 };
  const states = new Set();
  const ranges = {};
  const numericCols = ["aerial_density", "noise_db", "vib_g", "temp_c", "humidity_pct", "heat_index_c"];
  for (const r of rows) {
    const risk = parseInt(r.local_risk, 10);
    if (risk >= 0 && risk <= 3) classCountsAll[risk]++;
    states.add(
      [r.aerial_density, r.noise_db, r.vib_g, r.temp_c].map((v) => Number(v).toFixed(1)).join("|")
    );
    for (const c of numericCols) {
      const v = Number(r[c]);
      if (Number.isNaN(v)) continue;
      if (!ranges[c]) ranges[c] = { min: v, max: v };
      ranges[c].min = Math.min(ranges[c].min, v);
      ranges[c].max = Math.max(ranges[c].max, v);
    }
  }

  const mlRows = readCsvRows(ML_LOG_PATH);
  let agree = 0;
  let latSum = 0;
  let latN = 0;
  for (const m of mlRows) {
    if (m.edge_risk === m.ml_risk) agree++;
    if (m.round_trip_latency_ms) {
      latSum += Number(m.round_trip_latency_ms);
      latN++;
    }
  }

  const figures = fs.existsSync(OUTPUTS_DIR)
    ? fs.readdirSync(OUTPUTS_DIR).filter((f) => f.endsWith(".png")).sort()
    : [];

  return {
    models,
    dataset: { rows: rows.length, classCounts: classCountsAll, uniqueStates: states.size, ranges },
    live: {
      predictions: mlRows.length,
      agreementPct: mlRows.length ? (agree / mlRows.length) * 100 : null,
      avgLatencyMs: latN ? latSum / latN : null,
    },
    figures,
  };
}

// ======================== HTTP SERVER ========================
function readJsonBody(req) {
  return new Promise((resolve) => {
    let body = "";
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => {
      try {
        resolve(JSON.parse(body || "{}"));
      } catch {
        resolve({});
      }
    });
  });
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://localhost:${PORT}`);

  // Serve ML result figures from ml/outputs (PNG files only)
  if (req.method === "GET" && url.pathname.startsWith("/outputs/")) {
    const name = path.basename(decodeURIComponent(url.pathname));
    const filePath = path.join(OUTPUTS_DIR, name);
    if (name.endsWith(".png") && fs.existsSync(filePath)) {
      res.writeHead(200, { "Content-Type": "image/png", "Cache-Control": "no-cache" });
      fs.createReadStream(filePath).pipe(res);
    } else {
      res.writeHead(404);
      res.end("Figure not found");
    }
    return;
  }

  // All project results in one JSON (model table, dataset stats, live AI stats, figures)
  if (req.method === "GET" && url.pathname === "/api/results") {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(buildResultsPayload()));
    return;
  }

  // Static front-end assets (app.css / app.js)
  if (req.method === "GET" && (url.pathname === "/app.css" || url.pathname === "/app.js")) {
    const assetPath = path.join(__dirname, "public", path.basename(url.pathname));
    const type = url.pathname.endsWith(".css") ? "text/css" : "application/javascript";
    res.writeHead(200, { "Content-Type": `${type}; charset=utf-8`, "Cache-Control": "no-cache" });
    fs.createReadStream(assetPath).pipe(res);
    return;
  }

  // Serve main dashboard HTML
  if (req.method === "GET" && url.pathname === "/") {
    const htmlPath = path.join(__dirname, "public", "index.html");
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    fs.createReadStream(htmlPath).pipe(res);
    return;
  }

  // Server-Sent Events live stream
  if (req.method === "GET" && url.pathname === "/events") {
    res.writeHead(200, {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
    });
    sseClients.add(res);
    res.write(`event: init\ndata: ${JSON.stringify({ ...getStatusPayload(), recentHistory })}\n\n`);
    req.on("close", () => sseClients.delete(res));
    return;
  }

  // Change subscribed MQTT topic live
  if (req.method === "POST" && url.pathname === "/api/topic") {
    const { topic } = await readJsonBody(req);
    if (topic && typeof topic === "string" && topic.trim().length > 0) {
      mqttClient.unsubscribe(currentTopic);
      mqttClient.unsubscribe(mlTopicFor(currentTopic));
      currentTopic = topic.trim();
      subscribeToTopic(currentTopic);
      subscribeToTopic(mlTopicFor(currentTopic));
      broadcastSSE("status", getStatusPayload());
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(getStatusPayload()));
    return;
  }

  // Start / stop demo replay of the recorded dataset
  if (req.method === "POST" && url.pathname === "/api/replay") {
    const { on, speed } = await readJsonBody(req);
    if (on) {
      startReplay(Math.min(10, Math.max(0.5, Number(speed) || 1)));
    } else {
      stopReplay();
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(getStatusPayload()));
    return;
  }

  // Pause / resume CSV recording
  if (req.method === "POST" && url.pathname === "/api/recording") {
    const { recording } = await readJsonBody(req);
    isRecording = Boolean(recording);
    broadcastSSE("status", getStatusPayload());
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(getStatusPayload()));
    return;
  }

  // Clear CSV file and start fresh
  if (req.method === "POST" && url.pathname === "/api/reset-csv") {
    fs.writeFileSync(CSV_PATH, CSV_HEADER, "utf8");
    recentHistory = [];
    loadExistingStats();
    broadcastSSE("status", getStatusPayload());
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(getStatusPayload()));
    return;
  }

  // Download CSV file directly
  if (req.method === "GET" && url.pathname === "/api/download-csv") {
    res.writeHead(200, {
      "Content-Type": "text/csv",
      "Content-Disposition": 'attachment; filename="crowd_simulation_data.csv"',
    });
    fs.createReadStream(CSV_PATH).pipe(res);
    return;
  }

  res.writeHead(404);
  res.end("Not found");
});

server.listen(PORT, () => {
  console.log("==========================================================");
  console.log(` Live Crowd IoT Dashboard: http://localhost:${PORT}`);
  console.log(` Listening MQTT Topic:     ${currentTopic}`);
  console.log(` Saving CSV Data to:       ${CSV_PATH}`);
  console.log("==========================================================");
});
