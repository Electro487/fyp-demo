// Seat Sense: live seat map. Speaks protocol v1 (see PROTOCOL.md in the repo root).
//
// Backend address, first match wins:
//   1. ?backend=https://host        in the page URL (handy for testing)
//   2. VITE_BACKEND_URL             set at build time (e.g. in Vercel's settings)
//   3. http://localhost:8000        when the page itself runs on localhost
//   4. the Render backend

const RENDER_BACKEND = 'https://fyp-demo-70f8.onrender.com';

function backendBase() {
  const fromQuery = new URLSearchParams(location.search).get('backend');
  if (fromQuery) return fromQuery.replace(/\/+$/, '');
  const fromEnv = import.meta.env?.VITE_BACKEND_URL;
  if (fromEnv) return fromEnv.replace(/\/+$/, '');
  if (['localhost', '127.0.0.1'].includes(location.hostname)) return 'http://localhost:8000';
  return RENDER_BACKEND;
}

const HTTP = backendBase();
const WS = HTTP.replace(/^http/, 'ws') + '/ws/seats';

const STATE_NAME = { 0: 'Free', 1: 'Occupied', 2: 'Bag, nobody sitting' };
const DETECTOR_TEXT = {
  live: 'Detector live',
  starting: 'Detector starting',
  offline: 'Detector offline',
  camera_lost: 'Camera lost',
  misaligned: 'Camera moved',
};
const NOTICE_TEXT = {
  starting: 'The detector has just started and is still watching. Seats show their last known state.',
  offline: 'The detector is not running. Seats show their last known state.',
  camera_lost: 'The detector gets no picture from the camera. Seats are frozen at their last known state.',
  misaligned: 'The camera has moved. Seats are frozen at their last known state until it is re-aligned.',
};

const $ = (id) => document.getElementById(id);

// ---- state ----
let layout = null;
let seats = {};          // id -> 0 | 1 | 2
let updated = null;      // ms, or null if the backend never got any state
let detector = 'offline';
let connected = false;
let seq = null;
const seatEls = {};

// ---- layout ----
async function loadLayout() {
  let wait = 1000;
  for (;;) {
    try {
      const res = await fetch(`${HTTP}/api/layout`, { cache: 'no-store' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (err) {
      setConn('wait', 'Waking the server…');
      await new Promise((r) => setTimeout(r, wait));
      wait = Math.min(wait * 2, 10000);
    }
  }
}

function buildMap() {
  $('room-name').textContent = layout.room?.name || layout.room?.id || 'Classroom';
  const columns = $('columns');
  columns.innerHTML = '';
  for (const id of Object.keys(seatEls)) delete seatEls[id];
  for (const col of layout.columns) {
    const colEl = document.createElement('div');
    colEl.className = 'column';
    const title = document.createElement('div');
    title.className = 'col-title';
    title.textContent = col === 'L' ? 'Left side' : col === 'R' ? 'Right side' : col;
    colEl.append(title);

    // Back row at the top, front row (nearest the camera) at the bottom.
    for (let row = layout.rows; row >= 1; row--) {
      const bench = layout.benches.find((b) => b.column === col && b.row === row);
      if (!bench) continue;
      const benchEl = document.createElement('div');
      benchEl.className = 'bench';
      const label = document.createElement('span');
      label.className = 'bench-id';
      label.textContent = bench.id;
      benchEl.append(label);
      const seatRow = document.createElement('div');
      seatRow.className = 'bench-seats';
      const perBench = layout.seats_per_bench || layout.seats.filter((s) => s.bench === bench.id).length;
      seatRow.style.gridTemplateColumns = `repeat(${perBench}, minmax(0, 1fr))`;
      layout.seats
        .filter((s) => s.bench === bench.id)
        .sort((a, b) => a.pos - b.pos)
        .forEach((s) => {
          const el = document.createElement('div');
          el.className = 'seat su';
          el.innerHTML = `<span class="seat-id">${s.id}</span>`;
          seatEls[s.id] = el;
          seatRow.append(el);
        });
      benchEl.append(seatRow);
      colEl.append(benchEl);
    }
    columns.append(colEl);
  }
}

// ---- drawing ----
function render(changed = []) {
  const known = updated !== null;
  let free = 0, occ = 0, item = 0;
  for (const [id, el] of Object.entries(seatEls)) {
    const st = known ? seats[id] : undefined;
    const cls = st === 0 || st === 1 || st === 2 ? `s${st}` : 'su';
    el.className = `seat ${cls}`;
    el.title = `${id}: ${cls === 'su' ? 'Unknown' : STATE_NAME[st]}`;
    if (st === 0) free++; else if (st === 1) occ++; else if (st === 2) item++;
  }
  for (const id of changed) {
    const el = seatEls[id];
    if (!el) continue;
    el.classList.remove('flash');
    void el.offsetWidth; // restart the animation
    el.classList.add('flash');
  }
  $('n-free').textContent = known ? free : '–';
  $('n-occ').textContent = known ? occ : '–';
  $('n-item').textContent = known ? item : '–';

  const isLive = connected && detector === 'live';
  document.querySelector('.room-map').classList.toggle('stale', !isLive);

  const kind = detector === 'live' ? 'ok' : detector === 'starting' ? 'wait' : 'bad';
  $('det-badge').dataset.kind = connected ? kind : 'wait';
  $('det-text').textContent = connected ? (DETECTOR_TEXT[detector] || `Detector: ${detector}`) : 'Detector: –';

  const notice = $('notice');
  let msg = '';
  if (!connected) msg = 'Lost the connection to the server. Reconnecting… Seats show their last known state.';
  else if (!known) msg = 'The server has not received any seat states yet. Start the detector.';
  else if (detector !== 'live') msg = NOTICE_TEXT[detector] || `Detector status: ${detector}.`;
  notice.hidden = !msg;
  notice.textContent = msg;
  tickUpdated();
}

function tickUpdated() {
  if (updated === null) { $('updated').textContent = 'Last change: never'; return; }
  const s = Math.max(0, Math.round((Date.now() - updated) / 1000));
  let ago;
  if (s < 5) ago = 'just now';
  else if (s < 60) ago = `${s} s ago`;
  else if (s < 3600) ago = `${Math.floor(s / 60)} min ago`;
  else ago = new Date(updated).toLocaleString();
  $('updated').textContent = `Last change: ${ago}`;
}

function setConn(kind, text) {
  $('conn-badge').dataset.kind = kind;
  $('conn-text').textContent = text;
}

// ---- live connection ----
let ws = null;
let retry = 1000;
let pingTimer = null;
let lastMsg = 0;

function connect() {
  setConn('wait', 'Connecting…');
  ws = new WebSocket(WS);

  ws.onopen = () => {
    retry = 1000;
    lastMsg = Date.now();
    clearInterval(pingTimer);
    pingTimer = setInterval(() => {
      if (ws.readyState !== WebSocket.OPEN) return;
      // No message for a long time: the link is probably dead without anyone noticing.
      if (Date.now() - lastMsg > 45000) { ws.close(); return; }
      ws.send('ping');
    }, 20000);
  };

  ws.onmessage = (ev) => {
    lastMsg = Date.now();
    let p;
    try { p = JSON.parse(ev.data); } catch { return; }
    if (p.type === 'snapshot') {
      if (layout && p.room && p.room !== layout.room?.id) {
        // The backend now serves another room (the detector for the other classroom
        // connected): fetch its layout, rebuild the map, then take this snapshot.
        switchRoom();
        return;
      }
      seq = p.seq;
      seats = { ...p.seats };
      updated = p.updated ?? null;
      detector = p.detector || 'offline';
      connected = true;
      setConn('ok', 'Connected');
      render();
    } else if (p.type === 'delta') {
      if (seq === null || p.seq !== seq + 1) {
        // A packet went missing: start again from a fresh snapshot.
        ws.close();
        return;
      }
      seq = p.seq;
      Object.assign(seats, p.changes);
      updated = p.ts ?? Date.now();
      render(Object.keys(p.changes || {}));
    } else if (p.type === 'status') {
      detector = p.detector || detector;
      render();
    }
    // pong and unknown types: nothing to do
  };

  ws.onclose = () => {
    clearInterval(pingTimer);
    connected = false;
    seq = null;
    setConn('bad', 'Reconnecting…');
    render();
    setTimeout(connect, retry);
    retry = Math.min(retry * 2, 10000);
  };

  ws.onerror = () => { /* onclose follows */ };
}

let switching = false;
async function switchRoom() {
  if (switching) return;
  switching = true;
  const old = ws;
  old.onmessage = null;            // ignore the old room's packets from here on
  layout = await loadLayout();
  buildMap();
  switching = false;
  old.close();                     // reconnect: the fresh snapshot is for the new room
}

// ---- start ----
(async () => {
  layout = await loadLayout();
  buildMap();
  render();
  connect();
  setInterval(tickUpdated, 1000);
})();
