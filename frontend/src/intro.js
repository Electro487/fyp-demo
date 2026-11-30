// Scroll intro: a sample 4-floor building (made in code, no model file).
//
// Scroll 0 -> 0.6   the floors start pulled apart and come together while the
//                   building turns.
// Scroll 0.6 -> 0.85  the camera floor (floor 3) lights up, the others dim.
// Click the lit floor (or "Look inside")  -> the camera flies into that room
//                   (static 3D preview, no live data).
// Click the room (or "Open live seat map") -> live.html, the real seat map.
//
// Test hooks: ?p=0.8 fixes the scroll progress, ?zoom=1 starts inside the room.
// ?backend=... is passed on to the live page.
//
// To use a Blender model later: export one object per floor (+ the room) as .glb,
// load it with GLTFLoader and put each floor's object into floors[i].g instead of
// what makeFloor() builds. Everything else (animation, clicks) stays the same.

import * as THREE from 'three';

const FLOORS = 4;
const REAL = 2;          // 0-based index of the floor with the camera (floor 3)
const H = 3.2;           // floor-to-floor height (m)
const W = 10.6;          // building width (x)
const D = 12.6;          // building depth (z); +z = front of the room, camera side
const GAP = 5.0;         // extra space between floors when pulled apart
const BASE_ROT = -0.55;  // final turn of the building (shows the front-left corner)

const COLORS = {
  slab: 0x2b3557,
  desk: 0x6f7fb0,
  chair: 0x3f4b74,
  glass: 0x8fa6ff,
  edge: 0x7f8bb3,
  accent: 0x5eead4,
  board: 0xdfe6f5,
};

const params = new URLSearchParams(location.search);
const forcedP = params.has('p') ? clamp(Number(params.get('p')) || 0, 0, 1) : null;
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------- small helpers ----------
function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
function lerp(a, b, t) { return a + (b - a) * t; }
function seg(p, a, b) { return clamp((p - a) / (b - a), 0, 1); }
function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }

// ---------- links to the live page keep ?backend= ----------
function liveHref() {
  const b = params.get('backend');
  return 'live.html' + (b ? '?backend=' + encodeURIComponent(b) : '');
}
const $ = (id) => document.getElementById(id);
$('skip').href = liveHref();
$('open-live').href = liveHref();
function goLive() { location.href = liveHref(); }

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
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 500);
scene.add(new THREE.HemisphereLight(0xc4cfff, 0x1a2040, 1.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(10, 25, 14);
scene.add(sun);

const building = new THREE.Group();
scene.add(building);

// Soft round "ground" under the building.
{
  const g = new THREE.Mesh(
    new THREE.CircleGeometry(16, 64),
    new THREE.MeshBasicMaterial({ color: 0x1b2448, transparent: true, opacity: 0.55 }),
  );
  g.rotation.x = -Math.PI / 2;
  g.position.y = -0.02;
  building.add(g);
}

function box(w, h, d, mat) { return new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat); }

// One floor = slab + glass walls + outline + furniture.
// Only the camera floor gets chairs, the whiteboard and the camera.
function makeFloor(i) {
  const real = i === REAL;
  const g = new THREE.Group();
  const mats = [];
  const mat = (opts, base = 1) => {
    const m = new THREE.MeshStandardMaterial({ roughness: 0.8, metalness: 0.05, ...opts });
    m.userData.base = base;
    if (base < 1) { m.transparent = true; m.opacity = base; m.depthWrite = false; }
    mats.push(m);
    return m;
  };

  const slabM = mat({ color: COLORS.slab, emissive: COLORS.accent, emissiveIntensity: 0 });
  const slab = box(W, 0.3, D, slabM);
  slab.position.y = 0.15;
  g.add(slab);

  const glassM = mat({ color: COLORS.glass, roughness: 0.2 }, 0.1);
  const glass = box(W - 0.05, H - 0.35, D - 0.05, glassM);
  glass.position.y = 0.3 + (H - 0.35) / 2;
  g.add(glass);

  const edgeM = new THREE.LineBasicMaterial({ color: COLORS.edge, transparent: true, opacity: 0.55 });
  edgeM.userData.base = 0.55;
  mats.push(edgeM);
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(W, H, D)), edgeM);
  edges.position.y = H / 2;
  g.add(edges);

  // Benches: columns L (x<0) and R (x>0), rows 1 (front, +z) to 4 (back), 4 seats each.
  const deskM = mat({ color: COLORS.desk });
  const chairM = real ? mat({ color: COLORS.chair }) : null;
  for (const side of [-1, 1]) {
    for (let r = 0; r < 4; r++) {
      const z = 4.2 - r * 2.8;
      const x = side * 2.9;
      const top = box(4.2, 0.1, 0.8, deskM);
      top.position.set(x, 1.05, z);
      g.add(top);
      for (const lx of [-2.0, 2.0]) {
        const leg = box(0.08, 0.75, 0.7, deskM);
        leg.position.set(x + lx, 0.675, z);
        g.add(leg);
      }
      if (!real) continue;
      for (let s = 0; s < 4; s++) {
        const cx = x + (s - 1.5) * 1.02;
        const seat = box(0.55, 0.08, 0.5, chairM);
        seat.position.set(cx, 0.72, z - 0.75);
        const back = box(0.55, 0.6, 0.06, chairM);
        back.position.set(cx, 1.05, z - 1.02);
        g.add(seat, back);
      }
    }
  }

  let light = null;
  if (real) {
    // Whiteboard on the front wall (students face it and the camera),
    // phone camera at the front-left corner (~2.3 m).
    const board = box(5, 1.2, 0.05, mat({ color: COLORS.board, roughness: 0.4 }));
    board.position.set(0, 1.8, D / 2 - 0.12);
    g.add(board);
    const camM = mat({ color: COLORS.accent, emissive: COLORS.accent, emissiveIntensity: 0.8 });
    const cam = box(0.18, 0.32, 0.08, camM);
    cam.position.set(-W / 2 + 0.35, 2.3, D / 2 - 0.35);
    cam.rotation.y = -Math.PI / 4;
    g.add(cam);

    light = new THREE.PointLight(COLORS.accent, 0, 16, 1.2);
    light.position.set(0, 2.2, 0);
    g.add(light);
  }

  building.add(g);
  return { g, mats, real, slabM, glassM, edgeM, light, opacity: 1 };
}

const floors = Array.from({ length: FLOORS }, (_, i) => makeFloor(i));
const realFloor = floors[REAL];
const edgeBase = new THREE.Color(COLORS.edge);
const edgeLit = new THREE.Color(COLORS.accent);

function setFloorOpacity(f, o) {
  if (Math.abs(o - f.opacity) < 1e-4) return;
  f.opacity = o;
  f.g.visible = o > 0.01;
  for (const m of f.mats) {
    const base = m.userData.base;
    m.opacity = base * o;
    m.transparent = base < 1 || o < 0.999;
    m.depthWrite = base >= 1 && o > 0.5;
  }
}

// ---------- state ----------
let pTarget = 0;    // scroll progress 0..1
let p = 0;          // smoothed progress
let zoomTarget = params.get('zoom') === '1' ? 1 : 0;
let zoom = zoomTarget; // 0 = building view, 1 = inside the room
let glow = 0;

function readScroll() {
  if (forcedP !== null) { pTarget = forcedP; return; }
  const max = document.documentElement.scrollHeight - innerHeight;
  pTarget = max > 0 ? clamp(scrollY / max, 0, 1) : 0;
}
addEventListener('scroll', readScroll, { passive: true });

function updateScene() {
  const e = ease(seg(p, 0.05, 0.6));
  glow = ease(seg(p, 0.6, 0.85));
  const z = ease(zoom);

  floors.forEach((f, i) => {
    const spread = 1 - e;
    f.g.position.set((i - 1.5) * 1.2 * spread, i * H + i * GAP * spread, 0);
    f.g.rotation.y = (i - 1.5) * 0.55 * spread;
    if (!f.real) setFloorOpacity(f, (1 - 0.72 * glow) * (1 - z));
  });
  building.rotation.y = (BASE_ROT + (1 - e) * Math.PI * 1.25) * (1 - z);

  // Light up the camera floor.
  // (softer once inside, so the room does not glare)
  realFloor.slabM.emissiveIntensity = 0.55 * glow * (1 - 0.75 * z);
  realFloor.edgeM.color.copy(edgeBase).lerp(edgeLit, glow);
  realFloor.edgeM.opacity = lerp(0.55, 1, glow);
  realFloor.light.intensity = 14 * glow * (1 - 0.6 * z);
  realFloor.glassM.opacity = 0.1 * (1 - z) + 0.04 * glow * (1 - z);

  // Camera: wide orbit view -> inside the room.
  const aspectK = Math.max(1, 1.3 / camera.aspect);
  const ty = lerp(((FLOORS - 1) * (H + GAP) + H) / 2, (FLOORS * H) / 2, e);
  const dist = lerp(62, 38, e) * aspectK;
  const orbitTarget = new THREE.Vector3(0, ty - dist * 0.06, 0);
  const orbitPos = new THREE.Vector3(0, ty + dist * 0.3, dist);

  const ry = REAL * H;
  const roomK = Math.max(1, 1.15 / camera.aspect);
  // Looking from above the front wall towards the back; aimed a bit in front of the
  // room's centre so the whole room sits above the info card.
  const roomTarget = new THREE.Vector3(0, ry - 0.6, 2.4);
  const roomPos = new THREE.Vector3(0, ry + 16 * roomK, 15.5 * roomK);

  camera.position.copy(orbitPos).lerp(roomPos, z);
  camera.lookAt(orbitTarget.lerp(roomTarget, z));
}

function updateOverlay() {
  const inRoom = zoomTarget === 1;
  document.querySelectorAll('.cap').forEach((el) => {
    const from = Number(el.dataset.from);
    const to = Number(el.dataset.to);
    const fadeIn = from <= 0 ? 1 : seg(p, from, from + 0.04);
    const fadeOut = to >= 1 ? 1 : 1 - seg(p, to - 0.04, to);
    const o = inRoom ? 0 : Math.min(fadeIn, fadeOut);
    el.style.opacity = o.toFixed(3);
    el.classList.toggle('on', o > 0.5);
  });
  $('room-ui').hidden = !(inRoom && zoom > 0.85);
  document.body.classList.toggle('locked', inRoom);
  document.body.dataset.stage = inRoom ? (zoom > 0.99 ? 'room' : 'zooming')
    : glow > 0.99 ? 'lit' : p > 0.6 ? 'lighting' : 'assembling';
}

// ---------- clicks ----------
const ray = new THREE.Raycaster();
const ndc = new THREE.Vector2();

function hitsRealFloor(ev) {
  if (!renderer) return false;
  const r = canvas.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  return ray.intersectObject(realFloor.g, true).length > 0;
}
function hitsBuilding(ev) {
  if (!renderer) return false;
  return ray.intersectObject(building, true).some((h) => h.object.type === 'Mesh' && h.object.geometry.type === 'BoxGeometry');
}

function enterRoom() {
  if (!renderer) { goLive(); return; }
  zoomTarget = 1;
}
function leaveRoom() { zoomTarget = 0; }

canvas.addEventListener('click', (ev) => {
  const onReal = hitsRealFloor(ev);
  if (zoomTarget === 1) {
    if (zoom > 0.95 && onReal) goLive();
    return;
  }
  if (onReal && glow > 0.5) { enterRoom(); return; }
  // Clicking the building early: jump to the end of the scroll animation.
  if (hitsBuilding(ev) && glow <= 0.5 && forcedP === null) {
    scrollTo({ top: document.documentElement.scrollHeight, behavior: reduceMotion ? 'auto' : 'smooth' });
  }
});
canvas.addEventListener('pointermove', (ev) => {
  if (ev.pointerType !== 'mouse') return;
  const clickable = hitsRealFloor(ev) && (zoomTarget === 1 ? zoom > 0.95 : glow > 0.5);
  canvas.style.cursor = clickable ? 'pointer' : '';
});
$('enter').addEventListener('click', enterRoom);
$('back').addEventListener('click', leaveRoom);
addEventListener('keydown', (ev) => { if (ev.key === 'Escape' && zoomTarget === 1) leaveRoom(); });

// ---------- loop ----------
function resize() {
  if (!renderer) return;
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  lastKey = '';
}
addEventListener('resize', resize);

let lastKey = '';
let lastT = performance.now();
function frame(t) {
  const dt = Math.min(0.1, (t - lastT) / 1000);
  lastT = t;
  const k = reduceMotion ? 1 : 1 - Math.exp(-dt * 7);
  p += (pTarget - p) * k;
  if (Math.abs(pTarget - p) < 1e-4) p = pTarget;
  const kz = reduceMotion ? 1 : 1 - Math.exp(-dt * 3);
  zoom += (zoomTarget - zoom) * kz;
  if (Math.abs(zoomTarget - zoom) < 1e-3) zoom = zoomTarget;

  updateOverlay();
  if (renderer) {
    const key = p.toFixed(4) + '|' + zoom.toFixed(4);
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
