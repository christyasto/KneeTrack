// Live brace page: two knee boards --Web Bluetooth--> this page (decode) --WebSocket /v1/live--> two-knee model.
// One Start/Stop for both knees; the server's model reads all 6 sensors and returns one answer for the person.
// The decoding copies the NeatSearch phone app. Full description: knee-rehab-ml/docs/LIVE_DEMO_SETUP.md.
const SERVICE = "19b10000-e8f2-537e-4f6c-d104768a1214";
const DATA = "19b10001-e8f2-537e-4f6c-d104768a1214";
const PACKET_BYTES = 124;       // board millis (4 bytes) + 8 samples x 15 bytes
const HOLD = 3;                 // the big label changes once 3 guesses in a row agree (0.3 s)
const TRACE_SAMPLES = 1000;     // 10 s at 100 Hz
const OPEN_CIRCUIT = 9999;      // what adcToOhms gives for an unplugged sensor
const NAMES = {heel_slide: "Heel slide", seated_knee_extension: "Knee extension", sit_to_stand: "Sit to stand",
               none_detected: "No exercise"};
const CHANNEL_COLOURS = ["#7b5cd6", "#1b1f22", "#c9a24f"];   // lateral, central, medial

const $ = selector => document.querySelector(selector);
function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}
const kneeName = leg => (leg === "left" ? "Left" : "Right") + " knee";

/* ---------- Decoding (NeatSearch _adcToOhms and its 124-byte knee packet) ---------- */
function adcToOhms(adc) {                          // 120 ohm divider; open circuit -> 9999
  if (adc <= 0) return 0;
  if (adc >= 4095) return OPEN_CIRCUIT;
  return Math.min(120 * adc / (4095 - adc), OPEN_CIRCUIT);
}

// One notification -> 8 samples: t in s (board clock), ohms as [lateral, central, medial].
// Wire slots 0 and 2 are lateral/medial on the right knee and medial/lateral on the left knee.
function decodeKneePacket(view, leg) {
  const base = view.getUint32(0, true);
  const t = [], ohms = [];
  for (let i = 0; i < 8; i++) {
    const b = 4 + 15 * i;
    const s = [0, 1, 2].map(k => adcToOhms(view.getUint16(b + 2 * k, true)));
    t.push((base - (7 - i) * 10 + view.getUint8(b + 14)) / 1000);
    ohms.push(leg === "right" ? [s[0], s[1], s[2]] : [s[2], s[1], s[0]]);
  }
  return {t, ohms};
}

/* ---------- Server connection ---------- */
let socket = null, ready = false, stopReconnecting = false, running = false;
let recent = [], guesses = 0;

function setStatus(text) { $("#live-status").textContent = text; }
function setSession(label, probability) {
  $("#session-label").textContent = label;
  $("#session-prob").textContent = probability === undefined ? "" : `${Math.round(100 * probability)}% sure`;
}
function setSessionState(text) { $("#session-state").textContent = text; }

function openSocket() {
  socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/v1/live`);
  socket.onmessage = event => onMessage(JSON.parse(event.data));
  socket.onclose = event => {
    ready = false;
    if (running) stop("Connection to the server dropped. Press Start again.");
    if (event.code === 1008) { stopReconnecting = true; setStatus("You are signed out. Reload the page and sign in again."); }
    if (!stopReconnecting) { setStatus("Server connection lost. Reconnecting…"); setTimeout(openSocket, 2000); }
    updateAll();
  };
}

function onMessage(m) {
  if ("ready" in m) {
    ready = m.ready;
    if (!ready) { stopReconnecting = true; setStatus(m.error + " Ask the operator to install it (see LIVE_DEMO_SETUP.md)."); }
    else setStatus(environmentNote() || "Ready. Connect the board on each knee, or replay a recording below.");
    updateAll();
    return;
  }
  if (m.error) {
    if (m.calibration) stop(`Calibration failed: the ${kneeName(m.leg).toLowerCase()} moved in the first second. Keep both legs straight and still, then press Start.`);
    else setStatus("Server: " + m.error);
    return;
  }
  if (!running) return;                            // a guess still in flight after Stop
  guessLog.push(m);
  if (guesses++ === 0) setSessionState("Listening. Do your exercise.");
  recent = [...recent, m.label].slice(-HOLD);
  if (recent.length === HOLD && recent.every(x => x === m.label)) {
    setSession(NAMES[m.label], m.probabilities[m.label]);
    if (m.held) $("#session-prob").textContent = "Between reps";   // the server's exercise memory is holding it
  }
  for (const [cls, fill] of Object.entries(bars)) fill.style.width = `${Math.round(100 * (m.probabilities[cls] || 0))}%`;
}

/* ---------- One answer for both knees ---------- */
const bars = {};
for (const cls of Object.keys(NAMES)) {
  const row = node("div", undefined, "live-bar"), track = node("span", undefined, "live-track"),
        fill = node("span", undefined, "live-fill " + cls);
  track.append(fill); row.append(node("span", NAMES[cls]), track); $("#session-bars").append(row);
  bars[cls] = fill;
}

const bothReady = () => Object.values(legs).every(L => L.device || L.source === "replay");

function start() {
  if (!bothReady() || !ready) return;
  socket.send(JSON.stringify({type: "reset"}));
  running = true; recent = []; guesses = 0;
  saved = {left: [], right: []}; guessLog = [];
  Object.values(bars).forEach(fill => { fill.style.width = "0%"; });
  for (const L of Object.values(legs)) setLabel(L, "Calibrating");
  setSession("Hold still…");
  setSessionState("Keep both legs straight and still for 1 s. The first guess comes after 2 s.");
  updateAll();
}

function stop(message = "Stopped.") {
  running = false;
  stopReplay();
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({type: "reset"}));
  for (const L of Object.values(legs)) setLabel(L, L.device ? "Connected" : "Not connected");
  setSession("Not started");
  setSessionState(message);
  updateAll();
}

/* ---------- Save what was streamed, to check the model offline ---------- */
let saved = {left: [], right: []}, guessLog = [];
const RAW_HEADER = ["LEFT", "Left Phone Timestamp", "Left Arduino Timestamp", "Lateral", "Central", "Medial",
  "Quat_W", "Quat_I", "Quat_J", "Quat_K", "RIGHT", "Right Phone Timestamp", "Right Arduino Timestamp", "Lateral",
  "Central", "Medial", "Quat_W", "Quat_I", "Quat_J", "Quat_K", "Left Elapsed (s)", "Right Elapsed (s)", "LEFT THIGH",
  "Left Thigh Phone Timestamp", "Left Thigh Arduino Timestamp", "Left Thigh Quat_W", "Left Thigh Quat_I",
  "Left Thigh Quat_J", "Left Thigh Quat_K", "Left Thigh Accel_X (m/s2)", "Left Thigh Accel_Y (m/s2)",
  "Left Thigh Accel_Z (m/s2)", "RIGHT THIGH", "Right Thigh Phone Timestamp", "Right Thigh Arduino Timestamp",
  "Right Thigh Quat_W", "Right Thigh Quat_I", "Right Thigh Quat_J", "Right Thigh Quat_K", "Right Thigh Accel_X (m/s2)",
  "Right Thigh Accel_Y (m/s2)", "Right Thigh Accel_Z (m/s2)", "Left Thigh Elapsed (s)", "Right Thigh Elapsed (s)"];

function download(name, text) {
  const link = node("a"); link.href = URL.createObjectURL(new Blob([text], {type: "text/csv"})); link.download = name;
  link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
const stamp = () => new Date().toISOString().slice(0, 19).replace(/[-:T]/g, "");

// The app's 44-column upload format (thigh columns empty), so the file can be replayed here or uploaded.
function recordingCsv() {
  const n = Math.min(saved.left.length, saved.right.length);
  const lines = ["Device Information,live brace page", "LEFT Knee Device,", "LEFT Device Address,",
                 "RIGHT Knee Device,", "RIGHT Device Address,", "", RAW_HEADER.join(",")];
  const t0 = {left: saved.left[0]?.[0], right: saved.right[0]?.[0]};
  for (let i = 0; i < n; i++) {
    const [tl, l] = saved.left[i], [tr, r] = saved.right[i];
    lines.push(["LEFT", "", Math.round(tl * 1000), ...l.map(v => v.toFixed(4)), "", "", "", "",
                "RIGHT", "", Math.round(tr * 1000), ...r.map(v => v.toFixed(4)), "", "", "", "",
                (tl - t0.left).toFixed(2), (tr - t0.right).toFixed(2), ...Array(22).fill("")].join(","));
  }
  return lines.join("\n") + "\n";
}

function guessesCsv() {
  const classes = Object.keys(NAMES);
  return ["time_s,shown,held,model_label," + classes.join(","),
          ...guessLog.map(g => [g.time.toFixed(2), g.label, g.held ? 1 : 0, g.model_label,
                                ...classes.map(c => (g.probabilities[c] ?? 0).toFixed(3))].join(","))].join("\n") + "\n";
}

$("#save-recording").onclick = () => download(`live-recording-${stamp()}.csv`, recordingCsv());
$("#save-guesses").onclick = () => download(`live-guesses-${stamp()}.csv`, guessesCsv());

$("#start").onclick = start;
$("#stop").onclick = () => stop();

/* ---------- One card per knee: connection, trace, sensor health ---------- */
const legs = {};
for (const leg of ["left", "right"]) legs[leg] = makeLeg(leg);

function makeLeg(leg) {
  const card = $("#leg-template").content.firstElementChild.cloneNode(true);
  $("#legs").append(card);
  const q = selector => card.querySelector(selector);
  q(".leg-name").textContent = kneeName(leg);
  q(".connect").onclick = () => connectBoard(legs[leg]);
  q(".disconnect").onclick = () => legs[leg].device?.gatt.disconnect();
  return {leg, q, device: null, source: null, trace: [], dirty: false, prev: null, packets: 0, gaps: 0, filled: 0,
          wrongSize: 0, lastSize: 0};
}

function setLabel(L, text) { L.q(".leg-label").textContent = text; }

function updateAll() {
  const replaying = Object.values(legs).some(L => L.source === "replay");
  for (const L of Object.values(legs)) {
    L.q(".connect").disabled = !!L.device || replaying || running;
    L.q(".disconnect").disabled = !L.device;
  }
  $("#start").disabled = !ready || running || !Object.values(legs).every(L => L.device);
  $("#stop").disabled = !running;
  $("#save-recording").disabled = running || !saved.left.length || !saved.right.length;
  $("#save-guesses").disabled = running || !guessLog.length;
  $("#replay-start").disabled = !ready || running || !$("#replay-file").files.length;
  if (!running && ready) {
    const missing = Object.values(legs).filter(L => !L.device).map(L => kneeName(L.leg).toLowerCase());
    if (missing.length === 1) setSessionState(`Connect the ${missing[0]} board too: the model needs both knees.`);
  }
}

// The model counts samples and expects one every 10 ms. Bluetooth loses some (about 10% on the real brace), so
// lost samples are filled with a straight line between their neighbours, placed by the board's own clock.
// Gaps longer than MAX_FILL_S are not filled; repeated or backwards timestamps are dropped.
const MAX_FILL_S = 0.2;
function evenSamples(L, t, ohms) {
  const outT = [], outOhms = [];
  t.forEach((x, i) => {
    if (L.prev) {
      const steps = Math.round((x - L.prev.t) / 0.01);
      if (steps < 1) return;
      if (steps > 1) L.gaps++;
      if (steps > 1 && steps * 0.01 <= MAX_FILL_S + 1e-9) {
        for (let k = 1; k < steps; k++) {
          outT.push(L.prev.t + 0.01 * k);
          outOhms.push(L.prev.ohms.map((v, c) => v + (ohms[i][c] - v) * k / steps));
        }
        L.filled += steps - 1;
      }
    }
    outT.push(x); outOhms.push(ohms[i]);
    L.prev = {t: x, ohms: ohms[i]};
  });
  return {t: outT, ohms: outOhms};
}

// Every decoded sample goes to its knee's trace; it goes to the server only between Start and Stop.
// The downloaded recording keeps the samples as received (gaps included); the server gets the filled ones.
function feed(L, t, ohms) {
  if (running) t.forEach((x, i) => saved[L.leg].push([x, ohms[i]]));
  const even = evenSamples(L, t, ohms);
  if (!even.t.length) return;
  L.trace.push(...even.ohms);
  if (L.trace.length > TRACE_SAMPLES) L.trace.splice(0, L.trace.length - TRACE_SAMPLES);
  L.dirty = true;
  if (running && ready && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({leg: L.leg, ...even}));
}

/* ---------- Bluetooth ---------- */
async function connectBoard(L) {
  if (!navigator.bluetooth) return void (L.q(".leg-state").textContent = "This browser has no Web Bluetooth. Use Chrome or Edge.");
  const options = $("#all-devices").checked ? {acceptAllDevices: true, optionalServices: [SERVICE]}
    : {filters: [{services: [SERVICE]}, {namePrefix: "WYESP32C3"}], optionalServices: [SERVICE]};
  try {
    const device = await navigator.bluetooth.requestDevice(options);
    L.q(".leg-state").textContent = `Connecting to ${device.name || "the board"}…`;
    const server = await device.gatt.connect();
    const data = await (await server.getPrimaryService(SERVICE)).getCharacteristic(DATA);
    data.addEventListener("characteristicvaluechanged", event => onPacket(L, event.target.value));
    device.addEventListener("gattserverdisconnected", () => {
      L.device = null;
      L.q(".leg-state").textContent = "Board disconnected.";
      if (running) stop(`The ${kneeName(L.leg).toLowerCase()} board disconnected.`);
      else { setLabel(L, "Not connected"); updateAll(); }
    });
    await data.startNotifications();
    Object.assign(L, {device, source: "ble", prev: null, packets: 0, gaps: 0, filled: 0, wrongSize: 0, trace: []});
    setLabel(L, "Connected");
    L.q(".leg-state").textContent = `${device.name || "Board"} connected. Bend this knee: its trace should move.`;
  } catch (error) {
    if (error.name !== "NotFoundError") L.q(".leg-state").textContent = "Could not connect: " + error.message;   // NotFound: picker cancelled
  }
  updateAll();
}

function onPacket(L, view) {
  L.packets++;
  if (view.byteLength !== PACKET_BYTES) { L.wrongSize++; L.lastSize = view.byteLength; return; }
  const {t, ohms} = decodeKneePacket(view, L.leg);
  feed(L, t, ohms);
}

/* ---------- Replay a saved recording (backup when Bluetooth fails) ---------- */
let replayTimer = null;

// Both knees from the 44-column upload format; columns are already lateral, central, medial.
function parseRecording(text) {
  const lines = text.split(/\r?\n/);
  const header = lines.findIndex(line => line.startsWith("LEFT,Left Phone Timestamp"));
  if (header < 0) throw new Error("This is not a brace recording (no 44-column header).");
  const rows = {};
  for (const [leg, time, lateral] of [["left", 2, 3], ["right", 12, 13]]) {
    const t = [], ohms = [];
    for (const line of lines.slice(header + 1)) {
      const cols = line.split(",");
      if (!cols[time] || !cols[lateral]) continue;
      t.push(Number(cols[time]) / 1000);
      ohms.push([Number(cols[lateral]), Number(cols[lateral + 1]), Number(cols[lateral + 2])]);
    }
    rows[leg] = {t, ohms};
  }
  if (!rows.left.t.length || !rows.right.t.length) throw new Error("The model needs both knees; this recording has only one.");
  return rows;
}

async function startReplay() {
  if (Object.values(legs).some(L => L.device)) return void ($("#replay-state").textContent = "Disconnect the boards first.");
  let rows;
  try { rows = parseRecording(await $("#replay-file").files[0].text()); }
  catch (error) { return void ($("#replay-state").textContent = error.message); }
  for (const L of Object.values(legs)) Object.assign(L, {source: "replay", prev: null, trace: []});
  start();
  const total = Math.min(rows.left.t.length, rows.right.t.length);
  let i = 0;
  replayTimer = setInterval(() => {
    if (i >= total) return stop("Replay finished.");
    for (const [leg, r] of Object.entries(rows)) feed(legs[leg], r.t.slice(i, i + 8), r.ohms.slice(i, i + 8));
    i += 8;
    $("#replay-state").textContent = `Replaying: ${(i / 100).toFixed(1)} of ${(total / 100).toFixed(1)} s`;
  }, 80);
}

function stopReplay() {
  if (!replayTimer) return;
  clearInterval(replayTimer); replayTimer = null;
  for (const L of Object.values(legs)) if (L.source === "replay") L.source = null;
  $("#replay-state").textContent = "Replay stopped.";
}

$("#replay-file").onchange = updateAll;
$("#replay-start").onclick = startReplay;

/* ---------- Traces and packet health, redrawn each frame ---------- */
function draw(L) {
  const canvas = L.q(".live-trace"), g = canvas.getContext("2d"), {width: w, height: h} = canvas;
  g.clearRect(0, 0, w, h);
  if (L.trace.length < 2) return;
  const means = [0, 1, 2].map(c => L.trace.reduce((s, row) => s + row[c], 0) / L.trace.length);
  const change = L.trace.map(row => row.map((v, c) => 100 * (v / means[c] - 1)));
  const scale = Math.max(2, ...change.flat().map(Math.abs));   // at least +-2 % so a still leg looks flat
  for (let c = 0; c < 3; c++) {
    g.strokeStyle = CHANNEL_COLOURS[c]; g.lineWidth = 1.5; g.beginPath();
    change.forEach((row, i) => {
      const x = (i / (TRACE_SAMPLES - 1)) * w, y = h / 2 - (row[c] / scale) * (h / 2 - 4);
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    });
    g.stroke();
  }
}

function stats(L) {
  if (!L.device) return "";
  const parts = [`${L.packets} packets`, `${L.gaps} gaps in the board clock (${L.filled} lost samples filled in)`];
  if (L.wrongSize) parts.push(`${L.wrongSize} packets of ${L.lastSize} bytes ignored (expected ${PACKET_BYTES})`);
  const last = L.trace[L.trace.length - 1];
  if (last && last.some(v => v >= OPEN_CIRCUIT)) parts.push("a sensor reads 9999 Ω: unplugged?");
  return parts.join(" · ");
}

function frame() {
  for (const L of Object.values(legs)) {
    if (L.dirty) { draw(L); L.dirty = false; }
    L.q(".leg-stats").textContent = stats(L);
  }
  requestAnimationFrame(frame);
}

function environmentNote() {
  if (!window.isSecureContext) return "This page is not a secure context, so Bluetooth is blocked. Open it over https.";
  if (!navigator.bluetooth) return "This browser has no Web Bluetooth (use Chrome or Edge). Replay still works.";
  return "";
}

setStatus(environmentNote() || "Connecting to the server…");
updateAll();
openSocket();
requestAnimationFrame(frame);
