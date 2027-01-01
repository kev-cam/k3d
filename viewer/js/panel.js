// SPDX-License-Identifier: GPL-3.0-or-later
// Controls inside the headset: a flat panel drawn on a canvas, pointed at with a
// controller or a pinching hand. Also the caption strip and small text labels.
// (On an ordinary screen the page's own buttons are used instead.)

import * as THREE from '../vendor/three/three.module.js';

const W = 1024, H = 640;
const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

export function clockText(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  const two = (n) => String(n).padStart(2, '0');
  return h > 0 ? `${h}:${two(m)}:${two(r)}` : `${m}:${two(r)}`;
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}

function wrap(g, text, width) {
  const out = [];
  for (const para of String(text).split('\n')) {
    let line = '';
    for (const word of para.split(/\s+/)) {
      const next = line ? `${line} ${word}` : word;
      if (g.measureText(next).width > width && line) {
        out.push(line);
        line = word;
      } else {
        line = next;
      }
    }
    out.push(line);
  }
  return out;
}

// A flat piece of text in the room (a label on the floor, a note by a seat).
export function makeLabel(text, metresWide, opts = {}) {
  const canvas = document.createElement('canvas');
  const g0 = canvas.getContext('2d');
  const size = opts.size || 44;
  g0.font = `${size}px ${FONT}`;
  const lines = wrap(g0, text, opts.wrap || 900);
  const w = Math.ceil(Math.max(...lines.map((l) => g0.measureText(l).width)) + 48);
  const h = Math.ceil(lines.length * size * 1.3 + 32);
  canvas.width = w;
  canvas.height = h;
  const g = canvas.getContext('2d');
  g.fillStyle = opts.back || 'rgba(12, 16, 22, 0.78)';
  roundRect(g, 0, 0, w, h, 18);
  g.fill();
  g.font = `${size}px ${FONT}`;
  g.fillStyle = opts.color || '#e8edf3';
  g.textBaseline = 'top';
  lines.forEach((l, i) => g.fillText(l, 24, 16 + i * size * 1.3));
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(metresWide, metresWide * h / w), mat);
  mesh.renderOrder = 900;
  return mesh;
}

export class CaptionStrip {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 1280;
    this.canvas.height = 200;
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({ map: this.texture, transparent: true, depthTest: false, depthWrite: false, toneMapped: false });
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 0.25), mat);
    this.mesh.renderOrder = 950;
    this.mesh.visible = false;
    this.text = null;
  }

  set(text) {
    if (text === this.text) return;
    this.text = text;
    const g = this.canvas.getContext('2d');
    g.clearRect(0, 0, 1280, 200);
    if (!text) return void (this.texture.needsUpdate = true);
    g.font = `46px ${FONT}`;
    const lines = wrap(g, text, 1200).slice(-3);
    const h = lines.length * 58 + 24;
    g.fillStyle = 'rgba(0, 0, 0, 0.62)';
    roundRect(g, 10, 200 - h - 6, 1260, h, 16);
    g.fill();
    g.fillStyle = '#ffffff';
    g.textAlign = 'center';
    g.textBaseline = 'top';
    lines.forEach((l, i) => g.fillText(l, 640, 200 - h + 6 + i * 58));
    this.texture.needsUpdate = true;
  }
}

// ui: {state(): {...}, command(id, value)} supplied by the page.
export class VRPanel {
  constructor(ui) {
    this.ui = ui;
    this.canvas = document.createElement('canvas');
    this.canvas.width = W;
    this.canvas.height = H;
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 4;
    const mat = new THREE.MeshBasicMaterial({ map: this.texture, transparent: true, depthTest: false, depthWrite: false, toneMapped: false });
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(0.8, 0.8 * H / W), mat);
    this.mesh.renderOrder = 960;
    this.mesh.visible = false;
    this.buttons = [];
    this.hover = '';
    this._key = '';
  }

  get visible() {
    return this.mesh.visible;
  }

  // Put the panel in front of the head, a little below the line of sight, facing the head.
  show(headPosition, headYaw) {
    const dir = new THREE.Vector3(-Math.sin(headYaw), 0, -Math.cos(headYaw));
    this.mesh.position.copy(headPosition).addScaledVector(dir, 0.85);
    this.mesh.position.y -= 0.38;
    this.mesh.rotation.set(-0.5, headYaw, 0, 'YXZ');
    this.mesh.visible = true;
    this.draw(true);
  }

  hide() {
    this.mesh.visible = false;
    this.hover = '';
  }

  // Which button a ray hits: {id, u, point, distance} or null.
  hit(raycaster) {
    if (!this.mesh.visible) return null;
    const found = raycaster.intersectObject(this.mesh, false)[0];
    if (!found || !found.uv) return null;
    const x = found.uv.x * W, y = (1 - found.uv.y) * H;
    for (const b of this.buttons) {
      if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) {
        return { id: b.id, u: (x - b.x) / b.w, point: found.point, distance: found.distance };
      }
    }
    return { id: '', u: 0, point: found.point, distance: found.distance };
  }

  press(hit) {
    if (!hit || !hit.id) return;
    this.ui.command(hit.id, hit.u);
    this.draw(true);
  }

  draw(force = false) {
    if (!this.mesh.visible) return;
    const s = this.ui.state();
    const key = [Math.floor(s.t), s.playing, s.seatLabel, s.captions, s.marks, s.shown, this.hover, s.volume, s.holding].join('|');
    if (!force && key === this._key) return;
    this._key = key;
    const g = this.canvas.getContext('2d');
    this.buttons = [];
    g.clearRect(0, 0, W, H);
    g.fillStyle = 'rgba(14, 18, 25, 0.92)';
    roundRect(g, 0, 0, W, H, 28);
    g.fill();

    g.fillStyle = '#e8edf3';
    g.textBaseline = 'middle';
    g.textAlign = 'left';
    g.font = `600 34px ${FONT}`;
    g.fillText(s.title.length > 44 ? `${s.title.slice(0, 43)}…` : s.title, 36, 44);
    g.textAlign = 'right';
    g.font = `30px ${FONT}`;
    g.fillText(`${clockText(s.t - s.start)} / ${clockText(s.end - s.start)}${s.holding ? '  loading' : ''}`, W - 36, 44);

    // seek bar
    const bx = 36, by = 84, bw = W - 72, bh = 44;
    const f = s.end > s.start ? (s.t - s.start) / (s.end - s.start) : 0;
    g.fillStyle = '#2a3442';
    roundRect(g, bx, by + 12, bw, 20, 10);
    g.fill();
    g.fillStyle = '#6cb6ff';
    roundRect(g, bx, by + 12, Math.max(20, bw * f), 20, 10);
    g.fill();
    this.buttons.push({ id: 'seek', x: bx, y: by, w: bw, h: bh });

    const button = (id, label, x, y, w, h, on = false) => {
      g.fillStyle = this.hover === id ? '#3b82c4' : on ? '#27507a' : '#222b38';
      roundRect(g, x, y, w, h, 16);
      g.fill();
      g.fillStyle = '#e8edf3';
      g.textAlign = 'center';
      g.font = `32px ${FONT}`;
      g.fillText(label, x + w / 2, y + h / 2 + 2);
      this.buttons.push({ id, x, y, w, h });
    };
    const row = (y, h, items) => {
      const gap = 14;
      const total = items.reduce((a, it) => a + (it.span || 1), 0);
      const unit = (W - 72 - gap * (items.length - 1)) / total;
      let x = 36;
      for (const it of items) {
        const w = unit * (it.span || 1);
        if (it.id) button(it.id, it.label, x, y, w, h, it.on);
        else {
          g.fillStyle = '#aab4c0';
          g.textAlign = 'center';
          g.font = `28px ${FONT}`;
          g.fillText(it.label, x + w / 2, y + h / 2 + 2);
        }
        x += w + gap;
      }
    };
    row(148, 92, [
      { id: 'back30', label: '−30 s' }, { id: 'back10', label: '−10 s' },
      { id: 'play', label: s.playing ? 'Pause' : 'Play', span: 1.4, on: s.playing },
      { id: 'fwd10', label: '+10 s' }, { id: 'fwd30', label: '+30 s' },
    ]);
    row(258, 84, [
      { id: 'seatPrev', label: '◀ Seat' }, { label: s.seatLabel, span: 2 }, { id: 'seatNext', label: 'Seat ▶' },
      { id: 'recentre', label: 'Sit here' },
    ]);
    row(360, 84, [
      { id: 'captions', label: s.captionsAvailable ? (s.captions ? 'Captions on' : 'Captions off') : 'No captions', on: s.captions && s.captionsAvailable, span: 1.5 },
      { id: 'marks', label: s.hasSeen ? `Unseen: ${s.marks}` : 'Unseen: no data', span: 1.5 },
      { id: 'thinner', label: 'Room −' }, { id: 'fuller', label: 'Room +' },
      { id: 'exit', label: 'Leave' },
    ]);

    g.fillStyle = '#9aa5b2';
    g.textAlign = 'left';
    g.font = `23px ${FONT}`;
    const notes = wrap(g, s.notes, W - 72).slice(0, 6);
    notes.forEach((l, i) => g.fillText(l, 36, 474 + i * 28));
    this.texture.needsUpdate = true;
  }
}

// A thin line from a controller, and a dot where it meets something.
export class Pointer {
  constructor(controller) {
    this.controller = controller;
    const geo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -1)]);
    this.line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: 0x9fd0ff, transparent: true, opacity: 0.8, depthTest: false }));
    this.line.renderOrder = 970;
    this.line.visible = false;
    this.line.frustumCulled = false;
    controller.add(this.line);
    this.dot = new THREE.Mesh(new THREE.SphereGeometry(0.008, 12, 8),
      new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true }));
    this.dot.renderOrder = 971;
    this.dot.visible = false;
    this.pressed = false;       // a press arrived since the last frame
    this.connected = false;
    controller.addEventListener('selectstart', () => { this.pressed = true; });
    controller.addEventListener('connected', () => { this.connected = true; });
    controller.addEventListener('disconnected', () => { this.connected = false; this.line.visible = false; this.dot.visible = false; });
    this.raycaster = new THREE.Raycaster();
    this._m = new THREE.Matrix4();
  }

  aim() {
    this.controller.updateMatrixWorld(true);
    this._m.identity().extractRotation(this.controller.matrixWorld);
    this.raycaster.ray.origin.setFromMatrixPosition(this.controller.matrixWorld);
    this.raycaster.ray.direction.set(0, 0, -1).applyMatrix4(this._m);
    return this.raycaster;
  }

  show(distance, point) {
    this.line.visible = distance > 0;
    this.dot.visible = distance > 0;
    if (distance > 0) {
      this.line.scale.set(1, 1, distance);
      this.dot.position.copy(point);
    }
  }
}
