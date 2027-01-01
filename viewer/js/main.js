// SPDX-License-Identifier: GPL-3.0-or-later
// k3d viewer: a seat in a recorded room, on a headset (WebXR) or an ordinary screen.
// Everything shown comes from one scene file; see viewer/README.md.

import * as THREE from '../vendor/three/three.module.js';
import { Governor } from './governor.js';
import { loadScene } from './scene.js';
import { SplatRoom, RoomCover, SEEN_MODES } from './splats.js';
import { Clock, VideoLayer, Display, AudioStage, Captions } from './media.js';
import { VRPanel, Pointer, CaptionStrip, makeLabel, clockText } from './panel.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const DEBUG = params.get('debug') === '1';
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const fmt = (n) => Math.round(n).toLocaleString('en-US');

// Standalone headsets and phones are weak: keep less of the room in memory and draw less of it.
const WEAK = /OculusBrowser|Quest|Pico|VisionOS|Android|Mobile/i.test(navigator.userAgent);
const caps = {
  load: Number(params.get('load')) || (WEAK ? 700000 : 4000000),
  budget: Number(params.get('budget')) || (WEAK ? 150000 : 1500000),
  // In a headset each splat is drawn twice and frames must come 72 times a second or more. On the
  // card this was measured on (README, "Weak headsets") half a million take about 13 ms.
  xrBudget: Number(params.get('xrbudget')) || (params.get('budget') ? Infinity : WEAK ? 150000 : 500000),
  preferCompact: params.get('compact') !== '0',
};

const app = {
  scene: null, room: null, layers: [], displays: [], audio: null, captions: new Captions(null), clock: new Clock(0, 0),
  seatIndex: 0, seat: null,
  yaw: 0, pitch: 0, offset: new THREE.Vector3(), fov: 60,       // head on an ordinary screen, relative to the seat
  keys: new Set(),
  captionsOn: true, marks: params.get('marks') || 'fade', showSeats: false, labelsOn: true, labelsUntil: 0,
  auto: params.get('auto') !== '0', autoAt: 0, manualAt: -1e9,
  frameMs: 16, frames: 0, holdSince: 0,
  xrNeedsSeat: false, fade: 0, fadeJob: null, started: false, loaded: false, panelDue: false, thinned: false,
  errors: [], afterFrame: [],
};

// --- the 3D view ---------------------------------------------------------------

const canvas = $('view');
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, stencil: false, powerPreference: 'high-performance' });
} catch (e) {
  fatal('This browser cannot draw 3D (WebGL 2 is needed).');
  throw e;
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x0a0d12, 1);
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType('local');

// The size of the picture drawn for the headset, as a share of what the headset asks for: the
// cheapest way to gain speed. From the address (?xrscale=), else what was chosen on this device
// before. A headset takes it only when a VR session starts.
function setXrScale(value, keep) {
  const s = clamp(Number(value) || 1, 0.3, 2);
  app.xrScale = s;
  if (!renderer.xr.isPresenting) renderer.xr.setFramebufferScaleFactor(s);
  const box = $('xrscale');
  let option = [...box.options].find((o) => Number(o.value) === s);
  if (!option) {
    option = new Option(`${Math.round(s * 100)}%`, String(s));
    box.add(option);
  }
  box.value = option.value;
  if (keep) {
    try { localStorage.setItem('k3d.xrscale', String(s)); } catch (e) { /* storage is off: the choice lasts for this visit */ }
  }
}
let xrScaleKept = null;
try { xrScaleKept = localStorage.getItem('k3d.xrscale'); } catch (e) { /* storage is off */ }
setXrScale(params.get('xrscale') || xrScaleKept || 1, false);
$('xrscale').addEventListener('change', (e) => {
  setXrScale(e.target.value, true);
  if (renderer.xr.isPresenting) toast('The new picture size is used the next time you enter VR.', 6);
});

const world = new THREE.Scene();
const rig = new THREE.Group();            // where the seat is; the head moves inside it
const camera = new THREE.PerspectiveCamera(app.fov, 1, 0.05, 400);
rig.add(camera);
world.add(rig);

// Where nothing was recorded, a dim grid shows instead of a made-up wall. Where the room has something
// to show there is no grid, even if it is so soft that one could see through it: RoomCover measures
// that from each seat, or the lines would run across tables and walls.
const cover = new RoomCover(128);
const dome = new THREE.Mesh(new THREE.SphereGeometry(150, 48, 24), new THREE.ShaderMaterial({
  side: THREE.BackSide, depthTest: false, depthWrite: false,
  uniforms: {
    upperOnly: { value: 0 },                   // 1: no lines below the horizon (the floor has its own grid)
    covered: { value: 0 },                     // 1: cover holds how much of each direction the room fills
    cover: { value: cover.texture },
    half_pixel: { value: 0.5 / cover.size },
  },
  vertexShader: 'varying vec3 vDir; void main() { vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: `varying vec3 vDir;
    uniform float upperOnly;
    uniform float covered;
    uniform sampler2D cover;
    uniform float half_pixel;
    float roomShare(vec3 d) {                     // the faces and their order are those of COVER_FACES in splats.js
      vec3 a = abs(d);
      vec3 p;                                     // right, up, forward
      float face;
      if (a.x >= a.y && a.x >= a.z) { face = d.x > 0.0 ? 0.0 : 1.0; p = vec3(d.x > 0.0 ? d.z : -d.z, d.y, a.x); }
      else if (a.z >= a.y) { face = d.z > 0.0 ? 2.0 : 3.0; p = vec3(d.z > 0.0 ? -d.x : d.x, d.y, a.z); }
      else { face = d.y > 0.0 ? 4.0 : 5.0; p = vec3(d.y > 0.0 ? -d.x : d.x, -d.z, a.y); }
      vec2 uv = clamp(0.5 + 0.5 * p.xy / p.z, half_pixel, 1.0 - half_pixel);
      return texture2D(cover, (uv + vec2(mod(face, 3.0), floor(face / 3.0))) / vec2(3.0, 2.0)).a;
    }
    void main() {
      vec3 d = normalize(vDir);
      float lat = asin(clamp(d.y, -1.0, 1.0));
      float lon = atan(d.z, d.x);
      float cell = radians(10.0);
      vec2 g = abs(fract(vec2(lon, lat) / cell - 0.5) - 0.5) * cell;
      float w = 0.0035;
      float line = 1.0 - smoothstep(w, 2.5 * w, min(g.x * cos(lat), g.y));
      line *= mix(1.0, smoothstep(-0.03, 0.03, d.y), upperOnly);
      if (covered > 0.5) line *= 1.0 - smoothstep(0.3, 0.75, roomShare(d));
      gl_FragColor = vec4(mix(vec3(0.035, 0.045, 0.06), vec3(0.11, 0.15, 0.2), line), 1.0);
    }`,
}));
dome.renderOrder = -100;
dome.frustumCulled = false;
world.add(dome);

// A scene without a room model gets the same grid on the floor (one line a metre), so that the
// speaker stands on something and a visitor in a headset has ground under the seat.
const floorGrid = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.ShaderMaterial({
  transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
  vertexShader: 'varying vec2 vAt; void main() { vAt = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: `varying vec2 vAt;
    void main() {
      vec2 g = abs(fract(vAt - 0.5) - 0.5);                  // metres to the nearest line
      float d = min(g.x, g.y);
      float soft = max(fwidth(d), 0.0005);
      float line = 1.0 - smoothstep(0.012, 0.012 + 1.5 * soft, d);
      float far = 1.0 - smoothstep(3.0, 16.0, length(vAt));
      gl_FragColor = vec4(0.16, 0.22, 0.3, line * far);
    }`,
}));
floorGrid.rotation.x = -Math.PI / 2;
floorGrid.renderOrder = -90;
floorGrid.frustumCulled = false;
floorGrid.visible = false;
world.add(floorGrid);

// Darkens the view: between seats, and when the head leaves the part of the room the seat covers.
const shade = new THREE.Mesh(new THREE.SphereGeometry(0.5, 16, 12),
  new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.BackSide, transparent: true, opacity: 0, depthTest: false, depthWrite: false }));
shade.renderOrder = 940;
shade.visible = false;
shade.frustumCulled = false;
camera.add(shade);

const markers = new THREE.Group();        // the other seats
world.add(markers);
const labels = new THREE.Group();         // notes standing in the room
world.add(labels);
const captionStrip = new CaptionStrip();
world.add(captionStrip.mesh);

const head = new THREE.Vector3();         // the visitor's head, viewer coordinates
const headDir = new THREE.Vector3();
const tmpV = new THREE.Vector3();
const tmpQ = new THREE.Quaternion();
const tmpM = new THREE.Matrix4();

function resize() {
  if (renderer.xr.isPresenting) return;
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
  measureBars();
}

// The two bars wrap on a narrow screen: tell the style sheet how tall they are now.
function measureBars() {
  const style = document.documentElement.style;
  style.setProperty('--top-h', `${$('top').offsetHeight}px`);
  style.setProperty('--bottom-h', `${$('bottom').offsetHeight}px`);
}
window.addEventListener('resize', resize);
resize();

// --- messages ----------------------------------------------------------------------

function fatal(text) {
  const box = $('start');
  box.hidden = false;
  box.querySelector('.card').classList.add('error');
  $('start-title').textContent = 'The viewer cannot show this';
  $('start-status').textContent = text;
  $('progress').hidden = true;
  $('start-btn').hidden = true;
  app.errors.push(text);
}

let toastTimer = 0;
function toast(text, seconds = 4) {
  const t = $('toast');
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, seconds * 1000);
}

// --- loading -----------------------------------------------------------------------

async function main() {
  let url = params.get('scene');
  if (!url) {
    let list = [];
    try {
      list = (await (await fetch('scenes.json')).json()).scenes || [];
    } catch (e) {
      list = [];
    }
    if (list.length === 1) {
      url = list[0].url;
    } else {
      $('progress').hidden = true;
      $('start-status').textContent = list.length ? 'Choose an event:' : 'No scene was found in the folders being served. Add ?scene=<address of a scene file> to the address.';
      const box = $('scenes');
      for (const s of list) {
        const a = document.createElement('a');
        a.href = `?scene=${encodeURIComponent(s.url)}`;
        a.textContent = s.title;
        box.appendChild(a);
        if (s.note) {
          const n = document.createElement('span');
          n.textContent = s.note;
          box.appendChild(n);
        }
      }
      return;
    }
  }
  await open(url);
}

async function open(url) {
  const status = (text) => { $('start-status').textContent = text; };
  status('Reading the scene…');
  const sc = await loadScene(url);
  app.scene = sc;
  document.title = `${sc.title} · k3d viewer`;
  $('start-title').textContent = sc.title;
  $('title').textContent = sc.title;

  // the room
  const room = new SplatRoom(Math.min(sc.layers.length, 3));
  room.group.matrix.copy(sc.toWorld);
  room.group.updateMatrixWorld(true);
  world.add(room.group);
  app.room = room;
  if (sc.room.ply || sc.room.compact) {
    status('Loading the room…');
    await room.load(sc.room, caps, (f) => { $('progress').value = f; });
    status('Preparing the room…');
    await new Promise((r) => setTimeout(r, 0));
  }
  floorGrid.visible = !(sc.room.ply || sc.room.compact);
  dome.material.uniforms.upperOnly.value = floorGrid.visible ? 1 : 0;
  floorGrid.position.set(0, 0, 0).applyMatrix4(sc.toWorld);      // the floor: height 0 of the room's own frame
  room.setSeenMode(SEEN_MODES.includes(app.marks) ? app.marks : 'fade');
  room.setBudget(Math.min(room.loaded, sc.room.budget > 0 && !params.get('budget') ? Math.min(sc.room.budget, caps.budget) : caps.budget));

  // displays; the splats of the real display are taken out where the slide image goes
  const inv = sc.toWorld.clone().invert();
  const zones = [];
  for (const def of sc.displays) {
    const d = new Display(def);
    app.displays.push(d);
    world.add(d.mesh);
    if (def.slides.length && def.clear > 0) {
      const [tl, , br, bl] = def.corners.map((c) => c.clone().applyMatrix4(inv));
      const u = br.clone().sub(bl), v = tl.clone().sub(bl);
      const wide = def.frameWidth / sc.metresPerUnit;        // the frame round the picture is cleared as well
      const du = u.clone().setLength(wide), dv = v.clone().setLength(wide);
      zones.push({ origin: bl.sub(du).sub(dv), u: u.addScaledVector(du, 2), v: v.addScaledVector(dv, 2), depth: def.clear / sc.metresPerUnit });
    }
  }
  room.clearZones(zones);

  // people, as recorded
  for (const def of sc.layers) {
    const l = new VideoLayer(def);
    app.layers.push(l);
    world.add(l.mesh);
    const tag = makeLabel(`${def.label}: recorded video, shown flat`, 0.55, { size: 40 });
    tag.userData.layer = l;
    labels.add(tag);
    l.tag = tag;
    l.video.addEventListener('error', () => warn(`The video of "${def.label}" could not be played by this browser.`));
    l.video.addEventListener('loadedmetadata', () => extendEnd(l.duration));
  }

  // sound
  app.audio = new AudioStage(sc.audio, app.layers, DEBUG);
  if (app.audio.error) warn(app.audio.error);
  for (const f of app.audio.files.values()) {
    f.el.addEventListener('error', () => warn('A sound file could not be played by this browser.'));
    f.el.addEventListener('loadedmetadata', () => extendEnd(f.el.duration * f.slave.rate + f.slave.offset));
  }

  // captions
  app.captions = new Captions(sc.captions);
  if (sc.captions) await app.captions.load(sc.captions);
  if (app.captions.error) warn(app.captions.error);

  app.clock = new Clock(sc.time.start, sc.time.end);
  const t0 = Number(params.get('t'));
  app.clock.seek(Number.isFinite(t0) && params.get('t') !== null ? t0 : sc.time.openAt);

  // seats
  const select = $('seat');
  sc.seats.forEach((s, i) => {
    const o = document.createElement('option');
    o.value = String(i);
    o.textContent = `${i + 1}. ${s.label}`;
    select.appendChild(o);
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.1, 20, 12),
      new THREE.MeshBasicMaterial({ color: 0x6cb6ff, transparent: true, opacity: 0.6, depthTest: false }));
    m.position.copy(s.eye);
    m.renderOrder = 800;
    m.userData.seat = i;
    const name = makeLabel(s.label, 0.5, { size: 48 });
    name.position.set(0, 0.24, 0);
    name.material.depthTest = false;
    m.add(name);
    markers.add(m);
  });
  const wanted = sc.seats.findIndex((s) => s.id === params.get('seat'));
  setSeat(wanted >= 0 ? wanted : 0, true);

  // ready
  $('progress').hidden = true;
  status(sc.note || 'Ready.');
  const ul = $('start-notes');
  for (const line of notes()) {
    const li = document.createElement('li');
    li.textContent = line;
    ul.appendChild(li);
  }
  $('start-btn').hidden = false;
  $('start-btn').focus();
  setupVrButton();
  refreshHud(true);
  app.loaded = true;
  if (params.get('autostart') === '1') start();
}

function warn(text) {
  if (!app.errors.includes(text)) app.errors.push(text);
  if (app.scene && !app.scene.warnings.includes(text)) app.scene.warnings.push(text);
  if (app.started) toast(text, 8);
}

function extendEnd(t) {
  if (app.scene && app.scene.time.open && Number.isFinite(t) && t > app.clock.end) app.clock.end = t;
}

// What the visitor is looking at, in plain words. Shown at the start, on request, and in the headset.
function notes() {
  const sc = app.scene, room = app.room, out = [];
  if (room && room.loaded) {
    let s = room.points
      ? 'The room is a cloud of measured points from the recordings, not yet a full model.'
      : 'The room is rebuilt from the recordings.';
    if (sc.room.camerasTotal) s += ` ${fmt(sc.room.camerasTotal)} camera positions went into it.`;
    if (room.hasSeen) {
      const how = { fade: 'faded', mark: 'marked in pink', hide: 'left out', off: 'shown like the rest (marking is off)' }[room.seenMode];
      s += ` Parts seen from fewer than ${sc.room.faintBelow} camera positions are ${how}: ${Math.round(room.faintShare * 100)}% of the model.`;
    } else {
      s += ' The file does not say how well each part was seen, so nothing is faded.';
    }
    s += ' The dark grid is where nothing was recorded.';
    if (app.thinned && room.shown < room.loaded) s += ' Frames came slowly on this device, so only part of the model is drawn.';
    out.push(s);
    if (governor.useless) out.push('Frames come slowly on this device, and drawing less of the room did not help. A smaller "VR picture" would.');
  } else {
    out.push('This scene has no model of the room. The grid around you and on the floor is not a recording: it only shows where the floor is.');
  }
  for (const l of app.layers) {
    let s = `${l.def.label}: the recorded video, cut out and shown flat. It has no depth and nothing in it is made up.`;
    const a = app.seat ? l.angleFromCamera(app.seat.eye) : NaN;
    if (Number.isFinite(a)) {
      s += ` From this seat you see it ${Math.round(a)}° away from where the camera stood`;
      s += a > 35 ? ', so it will look flat and turned.' : '.';
    }
    if (l.def.note) s += ` ${l.def.note}`;
    out.push(s);
  }
  for (const d of app.displays) {
    if (!d.def.slides.length) continue;
    // where it stands is for the scene's own note to say: the page cannot tell a measured place from a made-up one
    out.push(`${d.def.label}: the slide images, changed at the times found in the recordings.${d.def.note ? ` ${d.def.note}` : ''}`);
  }
  if (app.audio && app.audio.stems.length) {
    const placed = app.audio.stems.filter((s) => s.panner).map((s) => s.def.label);
    const flat = app.audio.stems.filter((s) => !s.panner).map((s) => s.def.label);
    let s = 'Sound: ';
    if (placed.length) s += `${placed.join(', ')} placed in the room`;
    if (flat.length) s += `${placed.length ? '; ' : ''}${flat.join(', ')} not placed`;
    out.push(`${s}.`);
  }
  if (app.captions.available) out.push(`Captions: ${sc.captions.note || 'as supplied with the scene.'}`);
  // what the tool that made the scene could not place, or only roughly
  for (const line of sc.leftOut) out.push(line.charAt(0).toUpperCase() + line.slice(1));
  for (const w of sc.warnings) out.push(w);
  return out;
}

// --- seats -------------------------------------------------------------------------

function setSeat(index, instant = false) {
  const seats = app.scene.seats;
  index = ((index % seats.length) + seats.length) % seats.length;
  const go = () => {
    app.seatIndex = index;
    app.seat = seats[index];
    app.yaw = 0;
    app.pitch = 0;
    app.offset.set(0, 0, 0);
    if (renderer.xr.isPresenting) app.xrNeedsSeat = true;
    else placeOnScreen();
    $('seat').value = String(index);
    markers.children.forEach((m) => { m.visible = m.userData.seat !== index; });
    app.labelsUntil = performance.now() / 1000 + 10;
    refreshHud(true);
    if (panel.visible) panelShow();
  };
  if (instant || !renderer.xr.isPresenting) go();
  else app.fadeJob = { phase: 'out', then: go };
}

function placeOnScreen() {
  const s = app.seat;
  rig.position.copy(s.eye);
  rig.rotation.set(0, s.yaw, 0);
  camera.position.copy(app.offset);
  camera.rotation.set(app.pitch, app.yaw, 0, 'YXZ');
  if (camera.fov !== app.fov) {
    camera.fov = app.fov;
    camera.updateProjectionMatrix();
  }
  rig.updateMatrixWorld(true);
}

// In the headset: turn and move the room so that the head, where it is now, is at the seat.
function seatFromHead(position, orientation) {
  const s = app.seat;
  tmpQ.set(orientation.x, orientation.y, orientation.z, orientation.w);
  tmpV.set(0, 0, -1).applyQuaternion(tmpQ);
  const headYaw = Math.atan2(-tmpV.x, -tmpV.z);
  const turn = s.yaw - headYaw;
  rig.rotation.set(0, turn, 0);
  tmpV.set(position.x, position.y, position.z).applyAxisAngle(new THREE.Vector3(0, 1, 0), turn);
  rig.position.copy(s.eye).sub(tmpV);
  rig.updateMatrixWorld(true);
}

// --- commands (screen buttons, keys and the headset panel all end here) ------------------

function togglePlay(on) {
  const c = app.clock;
  const want = on === undefined ? !c.playing : on;
  if (want) {
    if (c.t >= c.end - 0.05) c.seek(c.start);
    if (app.audio) app.audio.unlock();
    c.playing = true;
  } else {
    c.playing = false;
  }
  refreshHud(true);
}

function seekBy(seconds) {
  app.clock.seek(app.clock.t + seconds);
  refreshHud(true);
}

function cycleMarks() {
  const order = ['fade', 'mark', 'hide', 'off'];
  app.marks = order[(order.indexOf(app.marks) + 1) % order.length];
  app.room.setSeenMode(app.marks);
  refreshHud(true);
}

function setBudget(count, manual = true) {
  const room = app.room;
  const least = Math.min(room.loaded, 2000);
  room.setBudget(clamp(count, least, room.loaded));
  if (manual) app.manualAt = performance.now() / 1000;
  refreshHud(true);
}

function command(id, value) {
  switch (id) {
    case 'play': togglePlay(); break;
    case 'back10': seekBy(-10); break;
    case 'back30': seekBy(-30); break;
    case 'fwd10': seekBy(10); break;
    case 'fwd30': seekBy(30); break;
    case 'seek': app.clock.seek(app.clock.start + clamp(value, 0, 1) * (app.clock.end - app.clock.start)); break;
    case 'seatPrev': setSeat(app.seatIndex - 1); break;
    case 'seatNext': setSeat(app.seatIndex + 1); break;
    case 'recentre': app.xrNeedsSeat = true; break;
    case 'captions': app.captionsOn = !app.captionsOn; break;
    case 'marks': cycleMarks(); break;
    case 'thinner': setBudget(app.room.shown * 0.7); break;
    case 'fuller': setBudget(app.room.shown / 0.7); break;
    case 'exit': { const s = renderer.xr.getSession(); if (s) s.end(); break; }
    default: break;
  }
  refreshHud(true);
}

function uiState() {
  const c = app.clock, room = app.room;
  return {
    title: app.scene ? app.scene.title : '', t: c.t, start: c.start, end: c.end, playing: c.playing, holding: c.holding,
    seatLabel: app.seat ? app.seat.label : '', captions: app.captionsOn, captionsAvailable: app.captions.available,
    marks: app.marks, hasSeen: room ? room.hasSeen : false, shown: room ? room.shown : 0,
    volume: app.audio ? app.audio.volume : 1,
    notes: app.scene ? notes().join('\n') : '',
  };
}

const panel = new VRPanel({ state: uiState, command });
world.add(panel.mesh);

function panelShow() {
  headDir.set(0, 0, -1).transformDirection(camera.matrixWorld);
  panel.show(head, Math.atan2(-headDir.x, -headDir.z));
}

function panelToggle() {
  if (panel.visible) panel.hide();
  else panelShow();
}

// --- the page's own controls ----------------------------------------------------------

let hudAt = 0;
function refreshHud(force = false) {
  const now = performance.now();
  if (!force && now - hudAt < 200) return;
  hudAt = now;
  const c = app.clock, room = app.room;
  if (!app.scene) return;
  $('play').textContent = c.playing ? 'Pause' : 'Play';
  $('play').classList.toggle('on', c.playing);
  $('time').textContent = `${clockText(c.t - c.start)} / ${clockText(c.end - c.start)}${c.holding ? ' (loading)' : ''}`;
  if (!seekDragging) $('seek').value = String(c.end > c.start ? Math.round(10000 * (c.t - c.start) / (c.end - c.start)) : 0);
  $('cc').textContent = app.captions.available ? 'Captions' : 'No captions';
  $('cc').disabled = !app.captions.available;
  $('cc').classList.toggle('on', app.captionsOn && app.captions.available);
  $('marks').textContent = room && room.hasSeen ? `Unseen: ${app.marks}` : 'Unseen: no data';
  $('marks').disabled = !(room && room.hasSeen);
  if (room && room.loaded) {
    $('thin').value = String(Math.round(100 * room.shown / room.loaded));
    $('thinval').textContent = `${fmt(room.shown)} of ${fmt(room.whole)}`;
  }
  if (app.seat) {
    let note = app.seat.note;
    const l = app.layers[0];
    const a = l ? l.angleFromCamera(app.seat.eye) : NaN;
    if (Number.isFinite(a)) note = `${note ? `${note} · ` : ''}${Math.round(a)}° from the camera that filmed ${l.def.label.toLowerCase()}`;
    $('seatnote').textContent = note;
  }
  if (force) measureBars();
  if (!$('about').hidden) fillAbout();
}

function fillAbout() {
  const ul = $('about-list');
  ul.textContent = '';
  for (const line of notes()) {
    const li = document.createElement('li');
    li.textContent = line;
    ul.appendChild(li);
  }
}

function start() {
  if (app.started) return;
  app.started = true;
  $('start').hidden = true;
  $('top').hidden = false;
  $('bottom').hidden = false;
  if (DEBUG) $('stats').hidden = false;
  if (app.audio) {
    app.audio.unlock();
    // some browsers only let a sound file play later if it was first started by a click
    for (const f of app.audio.files.values()) {
      const p = f.el.play();
      if (p && p.catch) p.catch(() => {});
    }
  }
  for (const l of app.layers) {
    const p = l.video.play();
    if (p && p.catch) p.catch(() => {});
  }
  app.labelsUntil = performance.now() / 1000 + 10;
  canvas.focus();
  if (params.get('play') === '1') togglePlay(true);
}

$('start-btn').addEventListener('click', start);
$('play').addEventListener('click', () => togglePlay());
$('cc').addEventListener('click', () => command('captions'));
$('marks').addEventListener('click', cycleMarks);
$('seat').addEventListener('change', (e) => { setSeat(Number(e.target.value)); canvas.focus(); });
$('about-btn').addEventListener('click', () => { $('help').hidden = true; $('about').hidden = !$('about').hidden; fillAbout(); });
$('about-close').addEventListener('click', () => { $('about').hidden = true; });
$('help-btn').addEventListener('click', () => { $('about').hidden = true; $('help').hidden = !$('help').hidden; });
$('help-close').addEventListener('click', () => { $('help').hidden = true; });
$('thin').addEventListener('input', (e) => setBudget(app.room.loaded * Number(e.target.value) / 100));
$('vol').addEventListener('input', (e) => { if (app.audio) app.audio.setVolume(Number(e.target.value) / 100, false); });

let seekDragging = false;
$('seek').addEventListener('pointerdown', () => { seekDragging = true; });
$('seek').addEventListener('input', (e) => command('seek', Number(e.target.value) / 10000));
$('seek').addEventListener('change', () => { seekDragging = false; });
window.addEventListener('pointerup', () => { seekDragging = false; });

// mouse and touch: look around
let drag = null;
canvas.addEventListener('pointerdown', (e) => {
  drag = { x: e.clientX, y: e.clientY, moved: 0, id: e.pointerId };
  canvas.setPointerCapture(e.pointerId);
  canvas.classList.add('dragging');
});
canvas.addEventListener('pointermove', (e) => {
  if (!drag || drag.id !== e.pointerId) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX;
  drag.y = e.clientY;
  drag.moved += Math.abs(dx) + Math.abs(dy);
  const k = THREE.MathUtils.degToRad(app.fov) / Math.max(1, window.innerHeight);
  app.yaw += dx * k;
  app.pitch = clamp(app.pitch + dy * k, -1.45, 1.45);
});
const endDrag = (e) => {
  if (!drag) return;
  canvas.classList.remove('dragging');
  if (drag.moved < 5 && markers.visible) {
    // a click: on another seat?
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((e.clientX / window.innerWidth) * 2 - 1, 1 - (e.clientY / window.innerHeight) * 2), camera);
    const found = ray.intersectObjects(markers.children.filter((m) => m.visible), false)[0];
    if (found) setSeat(found.object.userData.seat);
  }
  drag = null;
};
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', () => { drag = null; canvas.classList.remove('dragging'); });
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  app.fov = clamp(app.fov * Math.exp(e.deltaY * 0.001), 20, 95);
}, { passive: false });

window.addEventListener('keydown', (e) => {
  if (!app.started) {
    if (e.key === 'Enter' && app.loaded) start();
    return;
  }
  if (e.target instanceof HTMLSelectElement || (e.target instanceof HTMLInputElement && e.key.startsWith('Arrow'))) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  let used = true;
  if ('wasdrf'.includes(k) && k.length === 1) app.keys.add(k);
  else if (k === ' ') togglePlay();
  else if (k === 'ArrowLeft') seekBy(e.shiftKey ? -30 : -5);
  else if (k === 'ArrowRight') seekBy(e.shiftKey ? 30 : 5);
  else if (k === 'Home') { app.offset.set(0, 0, 0); app.yaw = 0; app.pitch = 0; app.fov = 60; }
  else if (k.length === 1 && k >= '1' && k <= '9') { if (Number(k) <= app.scene.seats.length) setSeat(Number(k) - 1); }
  else if (k === 'c') command('captions');
  else if (k === 'm') cycleMarks();
  else if (k === '[') command('thinner');
  else if (k === ']') command('fuller');
  else if (k === 't') app.showSeats = !app.showSeats;
  else if (k === 'l') app.labelsOn = !app.labelsOn;
  else if (k === 'v') enterVR();
  else if (k === 'Escape') { $('about').hidden = true; $('help').hidden = true; }
  else used = false;
  if (used) e.preventDefault();
});
window.addEventListener('keyup', (e) => app.keys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key));
window.addEventListener('blur', () => app.keys.clear());
document.addEventListener('visibilitychange', () => { if (document.hidden && !renderer.xr.isPresenting) togglePlay(false); });

// --- the headset -------------------------------------------------------------------------

const pointers = [0, 1].map((i) => {
  const c = renderer.xr.getController(i);
  rig.add(c);
  const p = new Pointer(c);
  world.add(p.dot);
  c.addEventListener('squeezestart', panelToggle);
  return p;
});
const governor = new Governor();
const padState = new Map();      // what each controller's buttons were last frame

function setupVrButton() {
  const b = $('vr');
  if (!window.isSecureContext) {
    b.textContent = 'VR needs https';
    return;
  }
  if (!navigator.xr) return;
  navigator.xr.isSessionSupported('immersive-vr').then((ok) => {
    if (!ok) return;
    b.disabled = false;
    b.textContent = 'Enter VR';
    $('xrscale-label').hidden = false;
  }).catch(() => {});
}
$('vr').addEventListener('click', enterVR);

async function enterVR() {
  if (!navigator.xr || renderer.xr.isPresenting) return;
  try {
    const session = await navigator.xr.requestSession('immersive-vr',
      { optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking', 'layers'] });
    if (!app.started) start();
    const before = app.room.shown, entered = performance.now() / 1000;
    if (before > caps.xrBudget) setBudget(caps.xrBudget, false);
    governor.fresh();
    session.addEventListener('end', () => {
      // back to the number before, unless the visitor has chosen one since
      if (app.manualAt < entered && app.room.shown < before) setBudget(before, false);
      governor.fresh();
      panel.hide();
      app.fade = 0;
      app.fadeJob = null;
      padState.clear();
      for (const p of pointers) p.show(0);
      setTimeout(() => {
        renderer.xr.setFramebufferScaleFactor(app.xrScale);      // a size chosen during the session
        resize();
        placeOnScreen();
      }, 0);
    });
    session.addEventListener('visibilitychange', () => { if (session.visibilityState === 'hidden') togglePlay(false); });
    await renderer.xr.setSession(session);
    app.xrNeedsSeat = true;
    app.panelDue = true;
  } catch (e) {
    toast(`VR could not start: ${e.message}`, 8);
  }
}

function xrInput(now) {
  const session = renderer.xr.getSession();
  let hover = '';
  for (const p of pointers) {
    if (!p.connected) {
      p.pressed = false;
      continue;
    }
    const ray = p.aim();
    const hit = panel.hit(ray);
    let seatHit = null;
    if (!hit && markers.visible) seatHit = ray.intersectObjects(markers.children.filter((m) => m.visible), false)[0] || null;
    if (hit) {
      p.show(hit.distance, hit.point);
      if (hit.id) hover = hit.id;
    } else if (seatHit) {
      p.show(seatHit.distance, seatHit.point);
    } else {
      p.show(0);
    }
    if (p.pressed) {
      p.pressed = false;
      if (hit) panel.press(hit);
      else if (seatHit) setSeat(seatHit.object.userData.seat);
      else panelToggle();
    }
  }
  if (panel.hover !== hover) {
    panel.hover = hover;
    panel.draw(true);
  }
  if (!session) return;
  for (const src of session.inputSources) {
    const pad = src.gamepad;
    if (!pad) continue;
    const was = padState.get(src) || { stick: 0, stickAt: 0, a: false, b: false, click: false };
    const x = pad.axes.length >= 4 ? pad.axes[2] : (pad.axes[0] || 0);
    const stick = x > 0.6 ? 1 : x < -0.6 ? -1 : 0;
    if (stick !== 0 && (stick !== was.stick || now - was.stickAt > 0.45)) {
      seekBy(10 * stick);
      was.stickAt = now;
    }
    was.stick = stick;
    const down = (i) => !!(pad.buttons[i] && pad.buttons[i].pressed);
    if (down(4) && !was.a) togglePlay();
    if (down(5) && !was.b) panelToggle();
    if (down(3) && !was.click) app.xrNeedsSeat = true;
    was.a = down(4);
    was.b = down(5);
    was.click = down(3);
    padState.set(src, was);
  }
}

// --- every frame -------------------------------------------------------------------------

let last = 0;
function frame(timeMs, xrFrame) {
  const now = timeMs / 1000;
  // Real time, however slowly the frames come; a gap of seconds means the page was away.
  const gap = last ? Math.max(0, now - last) : 0;
  const dt = gap > 2 ? 0 : gap;
  if (last && gap < 2) app.frameMs += (gap * 1000 - app.frameMs) * (gap > 0.1 ? 0.3 : 0.05);
  last = now;
  app.frames++;
  if (!app.scene || !app.seat) {
    renderer.render(world, camera);
    return;
  }
  const xr = renderer.xr.isPresenting;

  // the head
  if (xr) {
    const ref = renderer.xr.getReferenceSpace();
    const pose = xrFrame && ref ? xrFrame.getViewerPose(ref) : null;
    if (pose) {
      const p = pose.transform.position, o = pose.transform.orientation;
      if (app.xrNeedsSeat) {
        seatFromHead(p, o);
        app.xrNeedsSeat = false;
      }
      head.set(p.x, p.y, p.z).applyMatrix4(rig.matrixWorld);
      if (app.panelDue) {
        app.panelDue = false;
        tmpQ.set(o.x, o.y, o.z, o.w).premultiply(rig.quaternion);
        headDir.set(0, 0, -1).applyQuaternion(tmpQ);
        panel.show(head, Math.atan2(-headDir.x, -headDir.z));
      }
    }
    xrInput(now);
  } else {
    if (app.keys.size) {
      const v = 0.7 * dt;
      const f = (app.keys.has('w') ? 1 : 0) - (app.keys.has('s') ? 1 : 0);
      const r = (app.keys.has('d') ? 1 : 0) - (app.keys.has('a') ? 1 : 0);
      const u = (app.keys.has('r') ? 1 : 0) - (app.keys.has('f') ? 1 : 0);
      app.offset.x += (r * Math.cos(app.yaw) - f * Math.sin(app.yaw)) * v;
      app.offset.z += (-r * Math.sin(app.yaw) - f * Math.cos(app.yaw)) * v;
      app.offset.y += u * v;
      if (app.offset.length() > app.seat.reach) app.offset.setLength(app.seat.reach);
    }
    placeOnScreen();
    camera.updateMatrixWorld(true);
    head.setFromMatrixPosition(camera.matrixWorld);
  }
  dome.position.copy(head);

  // time, and the files that follow it
  const c = app.clock;
  const slaves = app.layers.map((l) => l.slave).concat(app.audio ? app.audio.slaves : []);
  if (c.playing) {
    const late = slaves.filter((s) => s.stalled && !(s.ignoreUntil > now));
    if (late.length && !c.holding) {
      c.holding = true;
      app.holdSince = now;
    } else if (c.holding && !late.length) {
      c.holding = false;
    } else if (c.holding && now - app.holdSince > 5) {
      for (const s of late) s.ignoreUntil = now + 20;      // go on without it for a while
      c.holding = false;
    }
  } else {
    c.holding = false;
  }
  const was = c.playing;
  // The first sound file leads. At the start of play, and after a jump in time, the clock
  // does not run before that file is really moving (it can take a while on a slow machine),
  // or everything would have to jump to catch up. Four seconds at most: a browser that will
  // not play sound must not stop the show. A sound file that only begins in the middle of
  // the scene does not stop the clock when its time comes.
  const lead = app.audio ? app.audio.master0 : null;
  const going = c.playing && !c.holding;
  if (!going || (lead && lead.catching)) app.leadArmed = true;
  if (lead && (lead.running || (going && !lead.inRange))) app.leadArmed = false;
  let waiting = false;
  if (going && app.leadArmed && lead && lead.inRange && !lead.failed) {
    if (!app.leadWait) app.leadWait = now;
    waiting = now - app.leadWait < 4;
    if (!waiting) app.leadArmed = false;
  } else {
    app.leadWait = 0;
  }
  c.advance(waiting ? 0 : dt);
  // Then the clock follows it, gently when frames come fast and at once when they come
  // slowly (or after the page was away and the sound played on).
  if (c.playing && !c.holding && lead && lead.running) {
    const err = lead.eventTime() - c.t;
    if (Math.abs(err) < 0.25 + gap) c.seek(c.t + err * Math.min(1, gap * 3));
    if (c.t >= c.end) c.playing = false;
  }
  const run = c.playing && !c.holding;
  for (const s of slaves) s.sync(c.t, run, gap, waiting);
  if (was && !c.playing) refreshHud(true);

  // people and displays
  for (const l of app.layers) {
    l.update(c.t, app.seat.eye, head);
    if (l.mesh.visible && l.video.readyState >= 2) {
      // Take the video picture now, at the moment the clock was read, not whenever drawing
      // gets to it. The browser hands out the picture it fetched at the last request, so when
      // frames come slowly that picture is old: ask a second time, at drawing, for a fresh one.
      // (Not while the file has no picture to give: the last one stays on show.)
      renderer.initTexture(l.texture);
      if (c.playing && app.frameMs > 40) l.texture.needsUpdate = true;
    }
  }
  for (const d of app.displays) d.update(c.t);
  const order = app.layers.map((l) => ({ l, d: l.foot.distanceToSquared(head) })).sort((a, b) => b.d - a.d);
  const planes = [];
  order.forEach((o, rank) => {
    o.l.mesh.renderOrder = 11 + 2 * Math.min(rank, app.room.groups - 1);
    const normal = o.l.normal.clone();
    if (tmpV.copy(head).sub(o.l.foot).dot(normal) < 0) normal.negate();
    if (rank < app.room.groups - 1) planes.push({ point: o.l.foot, normal });
  });
  app.room.setPlanes(planes);
  app.room.update({ matrixWorld: tmpM.makeTranslation(head.x, head.y, head.z) });

  // labels, seat markers, captions
  const showLabels = app.labelsOn && (now < app.labelsUntil || !c.playing || panel.visible || !$('about').hidden);
  for (const tag of labels.children) {
    const l = tag.userData.layer;
    tag.visible = showLabels && l.mesh.visible;
    if (tag.visible) {
      tag.position.copy(l.foot).addScaledVector(l.normal, 0.03);
      tag.position.y -= 0.1;
      tag.rotation.set(0, Math.atan2(l.normal.x, l.normal.z), 0);
    }
  }
  markers.visible = xr ? panel.visible : app.showSeats;
  if (markers.visible) for (const m of markers.children) m.children[0].lookAt(head);
  const text = app.captionsOn ? app.captions.at(c.t) : '';
  if ($('caption').textContent !== text) $('caption').textContent = text;
  if (xr) {
    captionStrip.set(text);
    captionStrip.mesh.visible = !!text;
    if (text) {
      const s = app.seat;
      captionStrip.mesh.position.copy(s.eye).addScaledVector(s.facing, 2.2);
      captionStrip.mesh.position.y -= 0.75;
      captionStrip.mesh.rotation.set(-0.25, s.yaw, 0, 'YXZ');
    }
    panel.draw();
  } else {
    captionStrip.mesh.visible = false;
  }

  // the shade: between seats, and when the head has left the seat's surroundings
  let dark = 0;
  if (xr) dark = clamp((head.distanceTo(app.seat.eye) - app.seat.reach) / Math.max(0.2, 0.6 * app.seat.reach), 0, 0.8);
  if (app.fadeJob) {
    const job = app.fadeJob;
    app.fade = clamp(app.fade + (job.phase === 'out' ? dt / 0.12 : -dt / 0.3), 0, 1);
    if (job.phase === 'out' && app.fade >= 1) {
      job.then();
      job.phase = 'in';
    } else if (job.phase === 'in' && app.fade <= 0) {
      app.fadeJob = null;
    }
  }
  dark = Math.max(dark, app.fade);
  shade.visible = dark > 0.003;
  shade.material.opacity = dark;

  if (app.audio) app.audio.update(c.t, camera);

  // where the grid goes: measured again when the seat or the way weak parts are shown changes
  const coverKey = `${app.seatIndex} ${app.room.seenMode}`;
  if (app.room.sorts > 0 && !app.room.points && app.coverKey !== coverKey) {
    app.coverKey = coverKey;
    cover.draw(renderer, app.room, app.seat.eye);
    dome.material.uniforms.covered.value = 1;
  }

  renderer.render(world, camera);

  if (app.afterFrame.length) {
    const list = app.afterFrame;
    app.afterFrame = [];
    for (const f of list) f();
  }
  autoThin(now, xr);
  refreshHud();
  if (DEBUG && app.frames % 15 === 0) showStats();
}

// If the frames come too slowly, draw less of the room (see governor.js).
function autoThin(now, xr) {
  const room = app.room;
  if (!app.auto || !room.loaded || room.points || now - app.autoAt < 1.5 || now - app.manualAt < 8) return;
  app.autoAt = now;
  let target = 1000 / 30;
  if (xr) {
    const s = renderer.xr.getSession();
    target = 1000 / ((s && s.frameRate) || 72);
  }
  const todo = governor.step(app.frameMs, target, room.shown, Math.min(room.loaded, 40000));
  if (todo && todo.faintest) room.uniforms.faintest.value = todo.faintest;
  if (todo && todo.budget) {
    setBudget(todo.budget, false);
    app.thinned = !governor.useless;
  }
}

function showStats() {
  const room = app.room, c = app.clock;
  const lines = [
    `${(1000 / app.frameMs).toFixed(0)} frames/s   ${fmt(room.shown)} of ${fmt(room.loaded)} loaded, ${fmt(room.whole)} in file   order ${room.sortMs.toFixed(0)} ms`,
    `t ${c.t.toFixed(2)}${c.holding ? ' holding' : ''}`,
  ];
  for (const l of app.layers) lines.push(`${l.id}: ${(l.slave.drift * 1000).toFixed(0)} ms, jumps ${l.slave.jumps}`);
  if (app.audio) app.audio.slaves.forEach((s, i) => lines.push(`sound ${i}: ${(s.drift * 1000).toFixed(0)} ms, jumps ${s.jumps}`));
  $('stats').textContent = lines.join('\n');
}

// --- for tests and for the curious: window.k3d -------------------------------------------

function pixel(v) {
  const p = v.clone().project(camera);
  return [(p.x + 1) / 2 * canvas.width, (1 - p.y) / 2 * canvas.height];
}

function describe(withPicture = false) {
  const c = app.clock, room = app.room;
  const out = {
    t: c.t, start: c.start, end: c.end, playing: c.playing, holding: c.holding,
    frameAt: last,               // the page's own time (seconds) of the frame in which t was set
    seat: app.seat ? app.seat.id : null, xr: renderer.xr.isPresenting, xrScale: app.xrScale,
    width: canvas.width, height: canvas.height,
    head: [head.x, head.y, head.z],
    looking: headDir.set(0, 0, -1).transformDirection(camera.matrixWorld).toArray(),
    seatEye: app.seat ? app.seat.eye.toArray() : null,
    seatFacing: app.seat ? app.seat.facing.toArray() : null,
    dark: shade.visible ? shade.material.opacity : 0,
    panel: { visible: panel.visible, hover: panel.hover },
    seatsShown: markers.visible,
    framesPerSecond: 1000 / app.frameMs,
    splats: room ? { whole: room.whole, loaded: room.loaded, shown: room.shown, sorts: room.sorts, sortMs: room.sortMs,
      hasSeen: room.hasSeen, seenName: room.seenName, faintShare: room.faintShare, hidden: room.hidden, mode: room.seenMode, points: room.points } : null,
    layers: {}, displays: {}, sound: null,
    caption: app.captionsOn ? app.captions.at(c.t) : '',
    errors: app.errors.slice(),
  };
  for (const l of app.layers) {
    out.layers[l.id] = {
      visible: l.mesh.visible, corners: l.corners().map(pixel),
      fileTime: l.video.currentTime, frameTime: l.frameTime, frames: l.frames,
      eventTimeOfFrame: l.frameTime * l.slave.rate + l.slave.offset,
      drift: l.slave.drift, jumps: l.slave.jumps, ready: l.video.readyState, seeking: l.video.seeking,
      angleFromCamera: app.seat ? l.angleFromCamera(app.seat.eye) : null,
    };
  }
  for (const d of app.displays) {
    out.displays[d.id] = { corners: d.corners().map(pixel), index: d.index, image: d.shownUrl, pending: d.pending };
  }
  if (app.audio && app.audio.ctx) {
    out.sound = {
      state: app.audio.ctx.state,
      files: app.audio.slaves.map((s) => ({ fileTime: s.el.currentTime, eventTime: s.eventTime(), drift: s.drift, jumps: s.jumps,
        paused: s.el.paused, ready: s.el.readyState, failed: s.failed })),
      levels: app.audio.levels(),
    };
  }
  if (withPicture) out.png = canvas.toDataURL('image/png');
  return out;
}

function nextFrame() {
  return new Promise((resolve) => { app.afterFrame.push(resolve); });
}

// Waits until what is on screen matches the clock: room ordered, slide loaded, video frame shown.
async function settle(timeoutMs = 15000) {
  const until = performance.now() + timeoutMs;
  for (;;) {
    await nextFrame();
    await app.room.settled();
    const c = app.clock;
    let ok = true;
    for (const d of app.displays) if (d.def.slides.length && (d.pending > 0 || d.index !== d.indexAt(c.t))) ok = false;
    for (const l of app.layers) {
      const s = l.slave;
      if (!s.inRange || s.failed) continue;
      if (l.video.readyState < 2 || l.video.seeking) ok = false;
      else if (!c.playing && Math.abs(l.video.currentTime - s.fileTime(c.t)) > 0.002) ok = false;
      else if (!c.playing && 'requestVideoFrameCallback' in l.video && !(Math.abs(l.frameTime - s.fileTime(c.t)) < 0.2)) ok = false;
    }
    if (ok) break;
    if (performance.now() > until) return false;
  }
  await nextFrame();
  await nextFrame();
  return true;
}

window.k3d = {
  app,
  ready: null,
  state: () => describe(false),
  // The picture and the state of one and the same frame.
  snapshot: () => new Promise((resolve) => { app.afterFrame.push(() => resolve(describe(true))); }),
  settle,
  start,
  play: () => togglePlay(true),
  pause: () => togglePlay(false),
  seek: (t) => { app.clock.seek(t); },
  setSeat: (id) => {
    const i = typeof id === 'number' ? id : app.scene.seats.findIndex((s) => s.id === id);
    if (i < 0) throw new Error(`no such seat: ${id}`);
    setSeat(i, true);
  },
  look: (yawDegrees, pitchDegrees = 0) => {
    app.yaw = THREE.MathUtils.degToRad(yawDegrees);
    app.pitch = THREE.MathUtils.degToRad(pitchDegrees);
  },
  lean: (x, y, z) => { app.offset.set(x, y, z); },
  setBudget: (n) => { setBudget(n); return app.room.shown; },
  setMarks: (m) => { app.marks = m; app.room.setSeenMode(m); refreshHud(true); },
  command,
  notes,                 // what the visitor is told they are looking at
  // how much of the view the room fills in a direction: degrees to the left of the seat's own, and up
  cover: (yawDegrees, pitchDegrees = 0) => {
    const e = new THREE.Euler(THREE.MathUtils.degToRad(pitchDegrees), app.seat.yaw + THREE.MathUtils.degToRad(yawDegrees), 0, 'YXZ');
    return cover.share(renderer, new THREE.Vector3(0, 0, -1).applyEuler(e));
  },
  enterVR,
  nextFrame,
  parts: { THREE, renderer, camera, rig, panel, pointers, markers },
};

renderer.setAnimationLoop(frame);
window.k3d.ready = main().then(() => true, (e) => {
  fatal(e && e.message ? e.message : String(e));
  return false;
});
