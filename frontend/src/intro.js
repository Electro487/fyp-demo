// Scroll intro (index.html). The plan behind it is in PROGRESS.md, section "Website plan".
//
// The college block (ING block) is a Blender model: public/models/ing_block.glb, built by
// blender/build_ing_block.py (built from the user's photos of the real building; how to
// rebuild it is at the top of that script). L-shaped, 3 floors + roof. Each floor has
// its rooms, corridors, doors, stairs and toilets, seen from outside / above - no
// furniture. The model has one node per piece (Floor_0..2, Roof), a "room_<id>" tile per
// room (its rectangle in the node's extras), and materials named as in MAT_SPEC below.
// If the model cannot be loaded the page still works, without the 3D view.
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

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const FLOORS = 3;          // ground, 1st, 2nd (the roof band is one more piece on top)
const REAL_FLOOR = 0;      // the camera is on the ground floor
const REAL_ROOM = 'G-R6';  // which room has the camera: ground floor, back row, by the steel stair
const NEXT_PAGE = 'live.html';
const H = 3.6;             // floor-to-floor height (m)
const SLAB = 0.3;          // slab thickness
const GAP = 6.0;           // extra space between pieces when pulled apart
const BASE_ROT = -0.62;    // final turn: inner corner of the L towards the viewer (like the photos)
const ROOM_ROT = -0.3;     // turn while looking at the room (main facade more frontal)

const MODEL_URL = `${import.meta.env.BASE_URL}models/ing_block.glb`;

// Footprint in metres (same numbers as the Blender script; the model carries its own copy).
// x to the right, z towards the viewer, inner corner of the L at (0,0).
//   long wing  (glass strips, steel stair at its end): x -14.5..13,  z -15..0.75
//   short wing (porch / balcony, green end with logo):  x -14.5..0,   z -15..9.2
//   (the 2nd floor reaches z 11.1 over the short wing's end)
// Room ids: <G|1>-<R1..R3 long wing front | R4..R6 long wing back | L1..L4 short wing>,
// 2-<R1, R2 long wing halls | L1 short wing hall>.
const FOOTPRINT = [[-14.5, -15], [13, -15], [13, 0.75], [0, 0.75], [0, 9.2], [-14.5, 9.2]];
const CENTER = { x: -0.75, z: -2.9 };  // pivot for turning (middle of the footprint)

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

function makeMats(list) {
  // base = normal opacity; shell = outer walls, faded when the camera room is shown
  return (opts, { base = 1, shell = false } = {}) => {
    const m = new THREE.MeshStandardMaterial({ roughness: 0.75, metalness: 0.05, ...opts });
    m.userData.base = base;
    m.userData.shell = shell;
    // Always "transparent", even at full opacity: three.js builds a solid-only shader
    // for a material that is opaque when first drawn, and a later fade then has no
    // effect (the floors stayed solid or not depending on where the page was loaded).
    // Flipping the flag at run time would need a shader rebuild (a stutter mid-scroll).
    m.transparent = true;
    if (base < 1) { m.opacity = base; m.depthWrite = false; }
    list.push(m);
    return m;
  };
}

// Website look per Blender material name (the .blend colours are for previews only).
const SHELL = { shell: true };
const MAT_SPEC = {
  shell_white: [{ color: COLORS.white }, SHELL],
  shell_green: [{ color: COLORS.green }, SHELL],
  glass: [{ color: COLORS.glass, roughness: 0.15, metalness: 0.35, emissive: COLORS.accent, emissiveIntensity: 0 }, SHELL],
  frame: [{ color: COLORS.frame }, SHELL],
  metal: [{ color: COLORS.metal, metalness: 0.5 }, SHELL],
  rail: [{ color: 0xbfd8ee, roughness: 0.1 }, { base: 0.35, shell: true }],
  door: [{ color: 0x9c8f7c }, SHELL],
  ac: [{ color: 0xe8ebef }, SHELL],
  slab: [{ color: COLORS.slab }],
  part: [{ color: COLORS.part }],
  tile: [{ color: COLORS.tile }],
  stripe: [{ color: 0x3f7a3a }],          // green wall bands inside (corridors)
  stripe_light: [{ color: 0x8cc47e }],
  roof_band: [{ color: 0xf2f4f7 }],
  roof_top: [{ color: 0xaab2be }],
  roof_sheet: [{ color: 0x9a5c4c }],
};

// Outline of the L at height y (turns teal on the camera floor).
function outline(g, edgeM, y, footprint) {
  const pts = footprint.map(([x, z]) => new THREE.Vector3(x, y, z));
  g.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), edgeM));
}

// ---------- one piece (a floor or the roof) from the Blender model ----------
// node = "Floor_<i>" or "Roof" from the .glb; every piece gets its own materials so its
// opacity can change on its own.
function makePiece(node, i, footprint) {
  const mats = [];
  const mat = makeMats(mats);
  const M = {};
  const get = (name) => (M[name] ??= mat(...(MAT_SPEC[name] ?? [{ color: 0xcccccc }])));
  const inner = new THREE.Group();
  node.position.set(0, 0, 0);       // the height comes from piece.g
  const rooms = [];
  node.traverse((o) => {
    if (!o.isMesh) return;
    o.material = get(o.material.name);
    if (o.name.startsWith('room_')) {
      const { x0, z0, x1, z1 } = o.userData;
      rooms.push({ id: o.name.slice(5), x0, z0, x1, z1 });
    }
  });
  inner.add(node);
  const piece = { inner, mats, real: i === REAL_FLOOR, M: { glass: get('glass') }, rooms };
  if (i < FLOORS) {
    const edgeM = new THREE.LineBasicMaterial({ color: COLORS.edge, transparent: true, opacity: 0.35 });
    edgeM.userData.base = 0.35;
    mats.push(edgeM);
    outline(inner, edgeM, 0.01, footprint);
    outline(inner, edgeM, H - 0.01, footprint);
    piece.edgeM = edgeM;
  }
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

// ---------- pieces: floors 0..FLOORS-1, then the roof (loaded from the .glb) ----------
const pieces = [];
let R = null;      // the camera floor, set once the model is loaded
function buildPieces(gltf) {
  let footprint = FOOTPRINT;
  try { footprint = JSON.parse(gltf.scene.userData.footprint) || FOOTPRINT; } catch { /* keep */ }
  for (let i = 0; i <= FLOORS; i++) {
    const name = i < FLOORS ? `Floor_${i}` : 'Roof';
    const node = gltf.scene.getObjectByName(name);
    if (!node) throw new Error(`model has no ${name}`);
    const piece = makePiece(node, i, footprint);
    piece.g = new THREE.Group();
    piece.inner.position.set(-CENTER.x, 0, -CENTER.z);
    piece.g.add(piece.inner);
    building.add(piece.g);
    piece.opacity = 1;
    piece.shellOpacity = 1;
    pieces.push(piece);
  }
  R = pieces[REAL_FLOOR];
  floorRadius = Math.max(...footprint.map(([x, z]) => Math.hypot(x - CENTER.x, z - CENTER.z)));
  lastKey = '';      // draw now
}
if (renderer) {
  new GLTFLoader().load(MODEL_URL, buildPieces, undefined, (err) => {
    console.warn('Building model not loaded, 3D view off:', err);
    canvas.hidden = true;
  });
}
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
    // the floors above the camera floor (and the roof) lift away and fade out fully:
    // half see-through floors over the room looked messy and got in the camera's way
    // one after the other, from the top: roof first, then 2nd floor, then 1st floor
    const up = FLOORS - i;
    const fi = f.real ? 0 : ease(seg(p, 0.45 + 0.025 * up, 0.55 + 0.03 * up));
    const lift = (i - REAL_FLOOR) * 5 * fi;
    f.g.position.set((i - MID) * 3 * spread, i * H + i * GAP * spread + lift, 0);
    f.g.rotation.y = (i - MID) * 0.45 * spread;
    if (f.real) setPieceOpacity(f, 1, 1 - 0.7 * rs);
    else setPieceOpacity(f, 1 - fi);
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

  // Ground floor: the whole floor fits the screen (portrait phones too), seen from the
  // front and above.
  const fView = new THREE.Vector3(0, 0.75, 1).normalize();
  target.lerp(new THREE.Vector3(0, 1.2, 0), fs);
  pos.lerp(new THREE.Vector3(0, 1.2, 0).addScaledVector(fView, fitDist(floorRadius)), fs);

  // Camera room: it and its neighbours fill the screen, seen from the courtyard side
  // (the side the room's front faces, so the turn of the building is followed).
  building.updateMatrixWorld(true);
  R.roomGroup.getWorldPosition(tmp);
  tmp.y += 1.2;
  const rView = new THREE.Vector3(0, 1.05, 1).applyAxisAngle(UP, building.rotation.y).normalize();
  target.lerp(tmp, rs);
  pos.lerp(tmp.clone().addScaledVector(rView, fitDist(ROOM_RADIUS)), rs);

  camera.position.copy(pos);
  camera.lookAt(target);
  // Once the floor is picked, shift the picture up a bit so the captions at the bottom
  // do not cover the building.
  const w = innerWidth, h = innerHeight;
  camera.setViewOffset(w, h, 0, h * 0.12 * fs, w, h);
}

// Distance at which a sphere of radius r fills the smaller of the two view angles
// (height on a laptop, width on a phone held upright).
const UP = new THREE.Vector3(0, 1, 0);
const ROOM_RADIUS = 14;    // the camera room plus about one room on each side
let floorRadius = 19;      // set from the model's footprint once it is loaded
function fitDist(r) {
  const v = THREE.MathUtils.degToRad(camera.fov) / 2;
  const half = Math.min(v, Math.atan(Math.tan(v) * camera.aspect));
  return (r / Math.sin(half)) * 1.05;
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
  if (!renderer || !R) return false;
  aim(ev);
  return ray.intersectObject(R.pick, false).length > 0;
}
function hitsBuilding(ev) {
  if (!renderer || !R) return false;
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
  if (renderer && R) {      // R is set once the model has loaded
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
