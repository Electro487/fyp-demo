// Scroll intro (index.html). The plan behind it is in PROGRESS.md, section "Website plan".
//
// A simple model of the college block (made in code, no model file): L-shaped, 3 floors
// + roof band. Each floor is just rooms (floor tiles + partition walls), seen from
// outside / above - no furniture, nothing to walk into. Facade details from the photos:
// 3 tall blue glass strips on the main wing, green wing with an open entrance on the
// ground floor, an open space on the 1st floor from the balcony back to the inner stairs,
// green top floor with AC units, a leaning green column, an external stair on the right.
//
// Scroll story (p = scroll progress 0..1):
//   0    - 0.42  floor slices + roof come together while the building turns
//   0.45 - 0.62  the camera floor (ground floor) is picked: the floors above go see-through
//   0.62 - 0.80  the camera room lights up, the camera moves above it (outside view)
//   0.88 - 1     "Open the room" button; keep scrolling to the very end -> opens it too
// "Open the room" goes to NEXT_PAGE. Today that is the live 2D seat map (live.html);
// later it will be the inside 3D view of the room with live seat colours (+ login first).
//
// Test hook: ?p=0.8 fixes the scroll progress (no auto-open then).
// ?backend=... is passed on to the next page.
//
// To use a Blender model later: export one object per floor + the roof as .glb, load it
// with GLTFLoader and put each object into pieces[i].inner instead of what makeFloor() /
// makeRoof() build; keep a mesh named after REAL_ROOM for the highlight.

import * as THREE from 'three';

const FLOORS = 3;          // ground, 1st, 2nd (the roof band is one more piece on top)
const REAL_FLOOR = 0;      // the camera is on the ground floor
const REAL_ROOM = 'G-R2';  // which room has the camera - PLACEHOLDER until known (see ROOMS)
const NEXT_PAGE = 'live.html';
const H = 3.6;             // floor-to-floor height (m)
const SLAB = 0.3;          // slab thickness
const GAP = 6.0;           // extra space between pieces when pulled apart
const BASE_ROT = -0.62;    // final turn: inner corner of the L towards the viewer (like the photos)
const ROOM_ROT = -0.3;     // turn while looking at the room (main facade more frontal)

// Footprint in metres. x to the right, z towards the viewer. Inner corner of the L at (0,0).
//   wing R = main block with the glass strips: x 0..24, z -13..0 (front face z = 0)
//   wing L = green block:                      x -12..0, z -13..14 (front face x = 0)
const CENTER = { x: 6, z: 0.5 };      // pivot for turning
const STRIPS = [[3.6, 5.4], [9.6, 11.4], [15.6, 17.4]]; // glass strips on wing R (x ranges)

// Rooms per floor: [id suffix, x0, z0, x1, z1]. Ids are "<floor>-<suffix>", floor G/1/2.
// Wing R: 3 rooms behind the glass facade + a corridor along the back (z -13..-10.5).
// Wing L: 3 rooms along the left, the stair core (x -5..-1, z -13..-8), and the front
// zone x -5..0: open entrance (G), open space up to the stairs (1st), two rooms (2nd).
const ROOMS_COMMON = [
  ['R1', 0, -10.5, 8, 0], ['R2', 8, -10.5, 16, 0], ['R3', 16, -10.5, 24, 0],
  ['L1', -12, -13, -5, -3], ['L2', -12, -3, -5, 5.5], ['L3', -12, 5.5, -5, 14],
];
const ROOMS_TOP_EXTRA = [['L4', -5, -8, 0, 3], ['L5', -5, 3, 0, 14]];
const FLOOR_NAMES = ['G', '1', '2'];
function roomsOf(i) {
  return (i === FLOORS - 1 ? [...ROOMS_COMMON, ...ROOMS_TOP_EXTRA] : ROOMS_COMMON)
    .map(([s, x0, z0, x1, z1]) => ({ id: `${FLOOR_NAMES[i]}-${s}`, x0, z0, x1, z1 }));
}

const COLORS = {
  white: 0xe3e8ee,
  green: 0x9fcb93,
  glass: 0x3f78c0,
  frame: 0x8e98a4,
  slab: 0xd9dee5,
  metal: 0x3b4048,
  tile: 0x56627f,
  part: 0xc9d0da,
  edge: 0x9aa6c0,
  accent: 0x5eead4,
};

const params = new URLSearchParams(location.search);
const forcedP = params.has('p') ? clamp(Number(params.get('p')) || 0, 0, 1) : null;
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------- small helpers ----------
function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
function lerp(a, b, t) { return a + (b - a) * t; }
function seg(p, a, b) { return clamp((p - a) / (b - a), 0, 1); }
function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }

// ---------- links: keep ?backend= ----------
function nextHref() {
  const b = params.get('backend');
  return NEXT_PAGE + (b ? '?backend=' + encodeURIComponent(b) : '');
}
const $ = (id) => document.getElementById(id);
$('skip').href = nextHref();
$('open-room').href = nextHref();
$('room-label').textContent = `Room ${REAL_ROOM}`;
let leaving = false;
function goNext() {
  if (leaving) return;
  leaving = true;
  location.href = nextHref();
}

// ---------- renderer (the page still works without WebGL) ----------
const canvas = $('stage');
let renderer = null;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
} catch (err) {
  console.warn('No WebGL, 3D view off:', err);
  canvas.hidden = true;
}

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 800);
scene.add(new THREE.HemisphereLight(0xdfe6ff, 0x1a2040, 1.3));
const sun = new THREE.DirectionalLight(0xffffff, 2.0);
sun.position.set(30, 50, 40);
scene.add(sun);
const fill = new THREE.DirectionalLight(0x9fb4ff, 0.5);
fill.position.set(-40, 20, -10);
scene.add(fill);

const building = new THREE.Group();
scene.add(building);

// Soft round "ground" under the building.
{
  const g = new THREE.Mesh(
    new THREE.CircleGeometry(34, 72),
    new THREE.MeshBasicMaterial({ color: 0x1b2448, transparent: true, opacity: 0.55 }),
  );
  g.rotation.x = -Math.PI / 2;
  g.position.y = -0.03;
  building.add(g);
}

// ---------- geometry helpers ----------
function box(w, h, d, mat) { return new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat); }

// A wall (or glass pane, rail...) along the line a -> b, from height y0, h high, t thick.
function wall(g, m, ax, az, bx, bz, y0, h, t = 0.25) {
  const len = Math.hypot(bx - ax, bz - az);
  const w = box(len, h, t, m);
  w.position.set((ax + bx) / 2, y0 + h / 2, (az + bz) / 2);
  w.rotation.y = -Math.atan2(bz - az, bx - ax);
  g.add(w);
  return w;
}

// A wall from a to b with full-height openings [t0, t1] (metres from a): glass, or a
// plain gap (door) when glassM is null.
function facade(g, M, ax, az, bx, bz, wallM, openings = [], glassM = M.glass, t = 0.25) {
  const len = Math.hypot(bx - ax, bz - az);
  const ux = (bx - ax) / len;
  const uz = (bz - az) / len;
  const P = (s) => [ax + ux * s, az + uz * s];
  const h = H - SLAB;
  let s = 0;
  for (const [o0, o1] of [...openings, [len, len]]) {
    if (o0 > s + 1e-3) wall(g, wallM, ...P(s), ...P(o0), SLAB, h, t);
    if (o1 > o0 && glassM) {
      wall(g, glassM, ...P(o0), ...P(o1), SLAB, h, 0.08);
      wall(g, M.frame, ...P(o0), ...P(o1), SLAB + h * 0.5, 0.08, 0.16);
      const mid = (o0 + o1) / 2;
      wall(g, M.frame, ...P(mid - 0.04), ...P(mid + 0.04), SLAB, h, 0.16);
    }
    s = o1;
  }
}

function makeMats(list) {
  // base = normal opacity; shell = outer walls, faded when the camera room is shown
  return (opts, { base = 1, shell = false } = {}) => {
    const m = new THREE.MeshStandardMaterial({ roughness: 0.75, metalness: 0.05, ...opts });
    m.userData.base = base;
    m.userData.shell = shell;
    if (base < 1) { m.transparent = true; m.opacity = base; m.depthWrite = false; }
    list.push(m);
    return m;
  };
}

// Outline of the L at height y (turns teal on the camera floor).
function outline(g, edgeM, y) {
  const pts = [[-12, -13], [24, -13], [24, 0], [0, 0], [0, 14], [-12, 14]]
    .map(([x, z]) => new THREE.Vector3(x, y, z));
  g.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), edgeM));
}

// ---------- one floor slice ----------
function makeFloor(i) {
  const mats = [];
  const mat = makeMats(mats);
  const inner = new THREE.Group();
  const shell = { shell: true };
  const h = H - SLAB;

  const M = {
    white: mat({ color: COLORS.white }, shell),
    green: mat({ color: COLORS.green }, shell),
    glass: mat({ color: COLORS.glass, roughness: 0.15, metalness: 0.35, emissive: COLORS.accent, emissiveIntensity: 0 }, shell),
    frame: mat({ color: COLORS.frame }, shell),
    metal: mat({ color: COLORS.metal, metalness: 0.5 }, shell),
    rail: mat({ color: 0xbfd8ee, roughness: 0.1 }, { base: 0.35, shell: true }),
    slab: mat({ color: COLORS.slab }),
    part: mat({ color: COLORS.part }),
    tile: mat({ color: COLORS.tile }),
  };

  // Slabs (one per wing).
  const sR = box(24, SLAB, 13, M.slab); sR.position.set(12, SLAB / 2, -6.5); inner.add(sR);
  const sL = box(12, SLAB, 27, M.slab); sL.position.set(-6, SLAB / 2, 0.5); inner.add(sL);

  // ---- outer walls ----
  facade(inner, M, -12, -13, 24, -13, M.white);
  facade(inner, M, 24, -13, 24, 0, M.green);
  facade(inner, M, 0, 14, -12, 14, M.white);
  facade(inner, M, -12, 14, -12, -13, M.white);
  facade(inner, M, 0, 0, 24, 0, M.white, STRIPS);       // glass strips (line up when stacked)

  // Wing L front (x = 0).
  if (i === 0) {
    // open entrance on columns
    for (const z of [1.2, 5.4, 9.6, 13.4]) {
      const c = box(0.45, h, 0.45, M.white); c.position.set(-0.3, SLAB + h / 2, z); inner.add(c);
    }
  } else if (i === 1) {
    // balcony: glass railing, open space behind it up to the stairs
    wall(inner, M.rail, 0, 0.3, 0, 13.7, SLAB, 1.0, 0.06);
    wall(inner, M.frame, 0, 0.3, 0, 13.7, SLAB + 1.0, 0.06, 0.1);
  } else {
    facade(inner, M, 0, 0, 0, 14, M.green);
    // AC units on a ledge, block sign
    const ledge = box(1.4, 0.15, 7, M.white); ledge.position.set(0.7, SLAB + 0.05, 9.5); inner.add(ledge);
    for (const z of [7.2, 9.5, 11.8]) {
      const ac = box(1.0, 1.5, 1.9, M.white); ac.position.set(0.65, SLAB + 0.9, z); inner.add(ac);
      const grill = box(0.02, 1.1, 1.5, M.frame); grill.position.set(1.16, SLAB + 0.95, z); inner.add(grill);
    }
    const logo = box(0.08, 0.7, 0.7, M.white); logo.position.set(0.17, SLAB + 1.6, 12.4); inner.add(logo);
  }

  // Leaning green column in front of wing L, cut per floor (ground + 1st).
  if (i <= 1) {
    const lean = 0.22;
    const a = Math.atan(lean);
    const c = box(0.55, H / Math.cos(a), 1.3, M.green);
    c.rotation.x = a;
    c.position.set(0.9, H / 2, 3.2 + (i * H + H / 2) * lean);
    inner.add(c);
  }

  // External stair at the right end: one zig-zag flight + landing per floor.
  {
    const up = i % 2 === 0;
    const z0 = up ? -3 : -10;
    const z1 = up ? -10 : -3;
    const run = Math.abs(z1 - z0);
    const a = Math.atan2(H, run);
    const len = Math.hypot(H, run);
    const flight = box(1.2, 0.14, len, M.metal);
    flight.rotation.x = up ? a : -a;
    flight.position.set(25.0, H / 2, (z0 + z1) / 2);
    inner.add(flight);
    const land = box(1.4, 0.14, 1.6, M.metal);
    land.position.set(25.0, 0.07, z0 + (up ? 0.6 : -0.6));
    inner.add(land);
    const rail = box(0.05, 0.05, len, M.metal);
    rail.rotation.x = flight.rotation.x;
    rail.position.set(25.6, H / 2 + 1.0, (z0 + z1) / 2);
    inner.add(rail);
    for (const z of [z0, z1]) {
      const post = box(0.1, H, 0.1, M.metal); post.position.set(25.65, H / 2, z); inner.add(post);
    }
  }

  // ---- inside: rooms (tiles + partition walls), stair core ----
  const rooms = roomsOf(i);
  for (const r of rooms) {
    const t = box(r.x1 - r.x0 - 0.3, 0.02, r.z1 - r.z0 - 0.3, M.tile);
    t.position.set((r.x0 + r.x1) / 2, SLAB + 0.01, (r.z0 + r.z1) / 2);
    inner.add(t);
  }
  const T = 0.15;   // partition thickness; door gaps 1 m
  facade(inner, M, 0, -10.5, 24, -10.5, M.part, [[3, 4], [11, 12], [19, 20]], null, T); // corridor wall
  wall(inner, M.part, 8, -10.5, 8, 0, SLAB, h, T);
  wall(inner, M.part, 16, -10.5, 16, 0, SLAB, h, T);
  wall(inner, M.part, -12, -3, -5, -3, SLAB, h, T);
  wall(inner, M.part, -12, 5.5, -5, 5.5, SLAB, h, T);
  // Front wall of the left rooms (x = -5). Ground floor: glass doors to the entrance.
  facade(inner, M, -5, -8, -5, 14, i === 0 ? M.white : M.part,
    i === 0 ? [[10.5, 15.5]] : [[4, 5], [12, 13], [19, 20]], i === 0 ? M.glass : null, T);
  // Stair core: two walls + steps going up (the "stairs inside").
  wall(inner, M.part, -5, -8, -1, -8, SLAB, h, T);
  wall(inner, M.part, -1, -13, -1, -9.2, SLAB, h, T);
  for (let s = 0; s < 8; s++) {
    const step = box(1.6, (s + 1) * (h / 8), 0.55, M.slab);
    step.position.set(-3.9, SLAB + ((s + 1) * (h / 8)) / 2, -8.6 - s * 0.55);
    inner.add(step);
  }
  if (i === FLOORS - 1) wall(inner, M.part, -5, 3, 0, 3, SLAB, h, T);   // the two top-floor front rooms

  // Outline (top and bottom of the slice) - turns teal on the camera floor.
  const edgeM = new THREE.LineBasicMaterial({ color: COLORS.edge, transparent: true, opacity: 0.35 });
  edgeM.userData.base = 0.35;
  mats.push(edgeM);
  outline(inner, edgeM, 0.01);
  outline(inner, edgeM, H - 0.01);

  const piece = { inner, mats, real: i === REAL_FLOOR, M, edgeM, rooms };
  if (piece.real) Object.assign(piece, makeCameraRoom(inner, mat, rooms));
  return piece;
}

// Highlight for the camera room: glowing tile, teal frame, light, the phone camera,
// and an invisible box to click on.
function makeCameraRoom(inner, mat, rooms) {
  const r = rooms.find((x) => x.id === REAL_ROOM);
  if (!r) throw new Error(`REAL_ROOM ${REAL_ROOM} is not a room on floor ${REAL_FLOOR}`);
  const w = r.x1 - r.x0;
  const d = r.z1 - r.z0;
  const h = H - SLAB;
  const room = new THREE.Group();
  room.position.set((r.x0 + r.x1) / 2, 0, (r.z0 + r.z1) / 2);
  inner.add(room);

  const glowM = mat({ color: COLORS.tile, emissive: COLORS.accent, emissiveIntensity: 0 });
  const tile = box(w - 0.3, 0.03, d - 0.3, glowM);
  tile.position.y = SLAB + 0.02;
  room.add(tile);

  const frameM = new THREE.LineBasicMaterial({ color: COLORS.accent, transparent: true, opacity: 0 });
  const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, d)), frameM);
  frame.position.y = SLAB + h / 2;
  room.add(frame);

  const cam = box(0.25, 0.4, 0.1, mat({ color: COLORS.accent, emissive: COLORS.accent, emissiveIntensity: 0.9 }));
  cam.position.set(-w / 2 + 0.4, 2.3, d / 2 - 0.4);      // front-left corner, ~2.3 m
  cam.rotation.y = -Math.PI / 4;
  room.add(cam);

  const light = new THREE.PointLight(COLORS.accent, 0, 22, 1.2);
  light.position.set(0, 2.4, 0);
  room.add(light);

  const pick = box(w, h, d, new THREE.MeshBasicMaterial());
  pick.visible = false;                                    // still hit by the raycaster
  pick.position.y = SLAB + h / 2;
  room.add(pick);

  return { roomGroup: room, glowM, frameM, light, pick };
}

// ---------- the roof band ----------
function makeRoof() {
  const mats = [];
  const mat = makeMats(mats);
  const inner = new THREE.Group();
  const band = mat({ color: 0xf2f4f7 });
  const top = mat({ color: 0xaab2be });
  const r = box(25, 1.1, 14, band); r.position.set(12, 0.55, -6.5); inner.add(r);
  const l = box(13, 1.12, 28.1, band); l.position.set(-6, 0.56, 0.45); inner.add(l);
  const tr = box(23.4, 0.04, 12.4, top); tr.position.set(12, 1.12, -6.5); inner.add(tr);
  const tl = box(11.4, 0.04, 26.4, top); tl.position.set(-6, 1.14, 0.5); inner.add(tl);
  const lad = box(0.7, 2.4, 0.7, mat({ color: COLORS.metal, metalness: 0.5 }));
  lad.position.set(25.0, 1.2, -10.6);
  inner.add(lad);
  return { inner, mats, real: false };
}

// ---------- pieces: floors 0..FLOORS-1, then the roof ----------
const pieces = [];
for (let i = 0; i <= FLOORS; i++) {
  const piece = i < FLOORS ? makeFloor(i) : makeRoof();
  piece.g = new THREE.Group();
  piece.inner.position.set(-CENTER.x, 0, -CENTER.z);
  piece.g.add(piece.inner);
  building.add(piece.g);
  piece.opacity = 1;
  piece.shellOpacity = 1;
  pieces.push(piece);
}
const R = pieces[REAL_FLOOR];
const MID = FLOORS / 2;
const edgeBase = new THREE.Color(COLORS.edge);
const edgeLit = new THREE.Color(COLORS.accent);

// o = opacity of the whole piece, so = extra factor for its outer walls ("shell").
function setPieceOpacity(f, o, so = 1) {
  if (Math.abs(o - f.opacity) < 1e-4 && Math.abs(so - f.shellOpacity) < 1e-4) return;
  f.opacity = o;
  f.shellOpacity = so;
  f.g.visible = o > 0.01;
  for (const m of f.mats) {
    if (m === f.edgeM) continue;
    const k = o * (m.userData.shell ? so : 1);
    const base = m.userData.base;
    m.opacity = base * k;
    m.transparent = base < 1 || k < 0.999;
    m.depthWrite = base >= 1 && k > 0.5;
  }
}

// ---------- state ----------
let pTarget = 0;   // scroll progress 0..1
let p = 0;         // smoothed progress
let roomSel = 0;   // how far the camera room is highlighted (for clicks)

function readScroll() {
  if (forcedP !== null) { pTarget = forcedP; return; }
  const max = document.documentElement.scrollHeight - innerHeight;
  pTarget = max > 0 ? clamp(scrollY / max, 0, 1) : 0;
}
addEventListener('scroll', readScroll, { passive: true });

const tmp = new THREE.Vector3();
function updateScene() {
  const e = ease(seg(p, 0.03, 0.42));          // assemble
  const fs = ease(seg(p, 0.45, 0.62));         // pick the floor
  const rs = ease(seg(p, 0.62, 0.8));          // light the room
  roomSel = rs;

  pieces.forEach((f, i) => {
    const spread = 1 - e;
    f.g.position.set((i - MID) * 3 * spread, i * H + i * GAP * spread, 0);
    f.g.rotation.y = (i - MID) * 0.45 * spread;
    if (f.real) setPieceOpacity(f, 1, 1 - 0.8 * rs);
    else setPieceOpacity(f, (1 - 0.85 * fs) * (1 - 0.85 * rs));
    if (f.edgeM) f.edgeM.opacity = f.edgeM.userData.base * f.opacity;
  });
  building.rotation.y = lerp(BASE_ROT + (1 - e) * Math.PI * 1.25, ROOM_ROT, rs);

  // Camera floor: teal outline once picked. Camera room: glow, frame, light.
  R.edgeM.color.copy(edgeBase).lerp(edgeLit, fs);
  R.edgeM.opacity = lerp(0.35, 1, fs);
  R.glowM.emissiveIntensity = 0.75 * rs;
  R.frameM.opacity = rs;
  R.light.intensity = 40 * rs;
  R.M.glass.emissiveIntensity = 0.5 * fs * (1 - rs);

  // Camera: whole building -> ground floor -> above the camera room's front.
  const aspectK = Math.max(1, 1.45 / camera.aspect);
  const ty = lerp((FLOORS * (H + GAP) + 1) / 2, (FLOORS * H + 1) / 2, e);
  const dist = lerp(100, 62, e) * aspectK;
  const target = new THREE.Vector3(0, ty - dist * 0.05, 0);
  const pos = new THREE.Vector3(0, ty + dist * 0.3, dist);

  const fDist = 54 * aspectK;
  target.lerp(new THREE.Vector3(0, 0.5, 0), fs);
  pos.lerp(new THREE.Vector3(0, 0.5 + fDist * 0.5, fDist), fs);

  building.updateMatrixWorld(true);
  R.roomGroup.getWorldPosition(tmp);
  const k = Math.max(1, 1.2 / camera.aspect);
  // (far enough to see the neighbouring rooms too; aimed in front of the room so it sits
  // above the captions)
  target.lerp(tmp.clone().add(new THREE.Vector3(0, 0, 4)), rs);
  pos.lerp(tmp.clone().add(new THREE.Vector3(0, 26 * k, 30 * k)), rs);

  camera.position.copy(pos);
  camera.lookAt(target);
}

// Auto-open: reaching the very end by scrolling opens the room after a short hold.
// Only "armed" after the user has been above the end in this visit, so coming back
// with the browser's Back button (scroll restored to the end) does not bounce away.
const HOLD_MS = 900;
let armed = false;
let holdStart = null;
function updateAutoOpen(now) {
  if (forcedP !== null || leaving) return;
  if (pTarget < 0.95) armed = true;
  const atEnd = armed && pTarget >= 0.985;
  if (!atEnd) holdStart = null;
  else if (holdStart === null) holdStart = now;
  const k = holdStart === null ? 0 : clamp((now - holdStart) / HOLD_MS, 0, 1);
  $('hold-bar').style.transform = `scaleX(${k})`;
  if (k >= 1) goNext();
}

// Back button: browsers may restore this page from their back/forward cache with all
// JS state kept (leaving = true would block every way forward). Start fresh, not armed.
addEventListener('pageshow', (ev) => {
  if (!ev.persisted) return;
  leaving = false;
  armed = false;
  holdStart = null;
  readScroll();
});

function updateOverlay() {
  document.querySelectorAll('.cap').forEach((el) => {
    const from = Number(el.dataset.from);
    const to = Number(el.dataset.to);
    const fadeIn = from <= 0 ? 1 : seg(p, from, from + 0.04);
    const fadeOut = to >= 1 ? 1 : 1 - seg(p, to - 0.04, to);
    const o = Math.min(fadeIn, fadeOut);
    el.style.opacity = o.toFixed(3);
    el.classList.toggle('on', o > 0.5);
  });
  document.body.dataset.stage = p < 0.45 ? 'assembling' : p < 0.62 ? 'floor'
    : p < 0.88 ? 'room' : 'ready';
}

// ---------- clicks ----------
const ray = new THREE.Raycaster();
const ndc = new THREE.Vector2();
function aim(ev) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
}
function hitsRoom(ev) {
  if (!renderer) return false;
  aim(ev);
  return ray.intersectObject(R.pick, false).length > 0;
}
function hitsBuilding(ev) {
  if (!renderer) return false;
  aim(ev);
  // Outlines count too (a click in the gap between floating floors); the ground does not.
  return ray.intersectObject(building, true).some((h) => h.object.geometry.type !== 'CircleGeometry');
}
function scrollToP(target) {
  const max = document.documentElement.scrollHeight - innerHeight;
  scrollTo({ top: max * target, behavior: reduceMotion ? 'auto' : 'smooth' });
}

canvas.addEventListener('click', (ev) => {
  if (roomSel > 0.5 && hitsRoom(ev)) { goNext(); return; }
  // Clicking the building before the room is lit: jump to the lit room (not the very
  // end, so it does not auto-open).
  if (roomSel <= 0.5 && forcedP === null && hitsBuilding(ev)) scrollToP(0.9);
});
canvas.addEventListener('pointermove', (ev) => {
  if (ev.pointerType !== 'mouse') return;
  canvas.style.cursor = roomSel > 0.5 && hitsRoom(ev) ? 'pointer' : '';
});

// ---------- loop ----------
let lastKey = '';
function resize() {
  if (!renderer) return;
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  lastKey = '';
}
addEventListener('resize', resize);

let lastT = performance.now();
function frame(t) {
  const dt = Math.min(0.1, (t - lastT) / 1000);
  lastT = t;
  const k = reduceMotion ? 1 : 1 - Math.exp(-dt * 7);
  p += (pTarget - p) * k;
  if (Math.abs(pTarget - p) < 1e-4) p = pTarget;

  updateOverlay();
  updateAutoOpen(t);
  if (renderer) {
    const key = p.toFixed(4);
    if (key !== lastKey) {   // draw only when something moved
      lastKey = key;
      updateScene();
      renderer.render(scene, camera);
    }
  }
  requestAnimationFrame(frame);
}

readScroll();
p = pTarget;
resize();
requestAnimationFrame(frame);
