// SPDX-License-Identifier: GPL-3.0-or-later
// Time and everything that follows it: the recorded person layers (video),
// the wall displays (slides), the placed sound, and captions.
//
// One clock holds event time. Sound and video files each have their own
// `t_event = rate * t_file + offset`, the same form the sync tool writes.
// The first sound file leads: the clock is eased towards it, so sound is never
// stretched to keep up. Every other file is kept in step with the clock by
// small speed changes, or by a jump when it is far out.

import * as THREE from '../vendor/three/three.module.js';

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export class Clock {
  constructor(start, end) {
    this.start = start;
    this.end = end;
    this.t = start;
    this.playing = false;
    this.holding = false;       // waiting for a file to catch up after a seek
  }

  seek(t) {
    this.t = clamp(t, this.start, this.end);
  }

  advance(dt) {
    if (!this.playing || this.holding) return;
    this.t += dt;
    if (this.t >= this.end) {
      this.t = this.end;
      this.playing = false;
    }
  }
}

// One <video> or <audio> element kept in step with the clock.
export class Slave {
  constructor(el, offset, rate, isAudio) {
    this.el = el;
    this.offset = offset;
    this.rate = rate || 1;
    this.isAudio = isAudio;
    this.inRange = false;
    this.drift = 0;             // seconds the file is ahead of the clock (while playing)
    this.failed = false;
    this.correcting = false;
    this.jumps = 0;
    this._starting = false;
    this._lastSet = NaN;
    this.leads = false;         // the clock waits for this file and then follows it
    this._from = NaN;           // the file's time when it was last told to play from somewhere
    this._catching = 0;         // when a jump to catch up began (0: none under way)
    this._caught = 0;           // when the file said that jump was done
    this._aimed = false;        // true from a jump until the file is found in step again
    this._jumpCost = 0.03;      // seconds the last such jump took
    el.addEventListener('error', () => { this.failed = true; });
    // The file itself says when a jump is done. Looking only once a frame would count a whole
    // slow frame as the jump's cost, and the next jump would then aim that much too far ahead.
    el.addEventListener('seeked', () => { if (this._catching && !this._caught) this._caught = performance.now(); });
  }

  fileTime(t) {
    return (t - this.offset) / this.rate;
  }

  eventTime() {
    return this.el.currentTime * this.rate + this.offset;
  }

  // True when the show should wait for this file (it is loading, or finding its place after
  // the visitor moved the time). A file that only jumps to catch up does not stop the show.
  get stalled() {
    if (!this.inRange || this.failed || this._catching) return false;
    return this.el.readyState < 3 || this.el.seeking;
  }

  // True while the file is jumping to another place to catch up with the clock.
  get catching() {
    return this._catching > 0;
  }

  // True once the file is really moving. (A browser says "not paused" the moment it is told
  // to play; the sound may start a good deal later on a slow machine.)
  get running() {
    const el = this.el;
    return this.inRange && !this.failed && !el.paused && !el.seeking && el.readyState >= 3
      && Math.abs(el.currentTime - this._from) > 0.004;
  }

  _set(want) {
    this._lastSet = want;
    try { this.el.currentTime = want; } catch (e) { /* not loaded yet */ }
  }

  // dt: seconds since the last call (how often the speed can be set again).
  // waiting: the clock stands until the leading sound file moves; files already started are
  // left alone meanwhile (they would only run away from a clock that stands, and jump back).
  sync(t, playing, dt = 0.016, waiting = false) {
    const el = this.el;
    if (this.failed) return;
    const want = this.fileTime(t);
    const length = Number.isFinite(el.duration) ? el.duration : Infinity;
    this.inRange = want >= 0 && want < length - 0.01;
    if (!this.inRange) {
      if (!el.paused) el.pause();
      this._lastSet = NaN;
      this._catching = 0;
      this.drift = 0;
      return;
    }
    if (!playing) {
      // Standing still: show exactly the moment the clock is at.
      this._catching = 0;
      this._aimed = false;
      if (!el.paused) {
        el.pause();
        // it has moved on since it was last put in place, unless it never got going
        if (!(Math.abs(el.currentTime - this._lastSet) < 1e-4)) this._lastSet = NaN;
      }
      if (this._lastSet !== want && el.readyState >= 1) this._set(want);
      this.drift = 0;
      this.correcting = false;
      return;
    }
    if (el.paused) {
      if (this._starting) return;
      if (Math.abs(el.currentTime - want) > 0.03) this._set(want);
      this._from = el.currentTime;
      this._starting = true;
      el.playbackRate = 1;
      const p = el.play();
      if (p && p.then) p.then(() => { this._starting = false; }, () => { this._starting = false; });
      else this._starting = false;
      return;
    }
    if (el.seeking) return;
    if (this._catching) {
      // how long the jump took: next time aim that much further ahead
      this._jumpCost = clamp(((this._caught || performance.now()) - this._catching) / 1000, 0.03, 1.5);
      this._catching = 0;
    }
    const drift = el.currentTime - want;
    const far = this.isAudio ? 0.3 : 0.6;
    if (waiting && Math.abs(drift) <= far) {
      this.drift = 0;
      return;
    }
    this.drift = drift;
    if (Math.abs(drift) > far) {
      // Ahead straight after a jump: that jump aimed too far ahead. Aim at the clock itself this
      // time, or the file would overshoot at every frame when frames come slowly.
      if (this._aimed && drift > 0) this._jumpCost = 0.03;
      this._aimed = true;
      this.jumps++;
      this._catching = performance.now();
      this._caught = 0;
      // the clock waits for the leading file, so that one need not aim ahead
      this._set(want + (this.leads ? 0 : this._jumpCost));
      this._from = el.currentTime;
      this._lastSet = NaN;
      el.playbackRate = 1;
      this.correcting = false;
      return;
    }
    this._aimed = false;
    const dead = this.isAudio ? 0.045 : 0.03;
    if (this.correcting) {
      if (Math.abs(drift) < 0.008) this.correcting = false;
    } else if (Math.abs(drift) > dead) {
      this.correcting = true;
    }
    // Sound is nudged gently so the pitch does not waver. A silent video can be hurried
    // or slowed a lot; it starts late on a slow machine and must catch up quickly.
    const most = this.isAudio ? 0.025 : 0.5;
    const gain = this.isAudio ? 1.5 : Math.min(4, 0.5 / Math.max(dt, 0.004));
    const rate = this.correcting ? 1 - clamp(drift * gain, -most, most) : 1;
    if (el.playbackRate !== rate) el.playbackRate = rate;
  }
}

// ---------------------------------------------------------------------------
// A person as recorded: a video with a matte, standing flat in the room.

const LAYER_VERTEX = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const LAYER_FRAGMENT = /* glsl */ `
uniform sampler2D map;
uniform int matte;       // 0 none, 1 right half, 2 bottom half, 3 the video's own alpha
uniform vec2 inset;      // half a texel, to keep the two halves apart
uniform float opacity;
varying vec2 vUv;
void main() {
  vec4 c;
  float a = 1.0;
  if (matte == 1) {
    float u = clamp(vUv.x * 0.5, inset.x, 0.5 - inset.x);
    c = texture2D(map, vec2(u, vUv.y));
    a = texture2D(map, vec2(u + 0.5, vUv.y)).g;
  } else if (matte == 2) {
    float v = clamp(vUv.y * 0.5, inset.y, 0.5 - inset.y);
    c = texture2D(map, vec2(vUv.x, v + 0.5));
    a = texture2D(map, vec2(vUv.x, v)).g;
  } else {
    c = texture2D(map, vUv);
    if (matte == 3) a = c.a;
  }
  if (matte == 1 || matte == 2) a = clamp((a - 0.075) / 0.85, 0.0, 1.0);   // video levels: 16..235
  a *= opacity;
  if (a < 0.004) discard;
  gl_FragColor = vec4(c.rgb * a, a);
}
`;

export class VideoLayer {
  constructor(def) {
    this.def = def;
    this.id = def.id;
    const video = document.createElement('video');
    video.muted = true;               // sound comes from the stems, never from this file
    video.playsInline = true;
    video.setAttribute('playsinline', '');
    video.preload = 'auto';
    video.loop = false;
    video.src = def.video;
    this.video = video;
    this.slave = new Slave(video, def.offset, def.rate, false);
    this.frameTime = NaN;             // file time of the picture now on show
    this.frames = 0;
    if (video.requestVideoFrameCallback) {
      const tick = (now, meta) => {
        this.frameTime = meta.mediaTime;
        this.frames++;
        video.requestVideoFrameCallback(tick);
      };
      video.requestVideoFrameCallback(tick);
    }
    const tex = new THREE.VideoTexture(video);
    tex.colorSpace = THREE.NoColorSpace;      // show the recorded values as they are
    tex.minFilter = tex.magFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    this.texture = tex;
    const matte = { none: 0, right: 1, bottom: 2, alpha: 3 }[def.matte];
    this.material = new THREE.ShaderMaterial({
      uniforms: { map: { value: tex }, matte: { value: matte }, inset: { value: new THREE.Vector2(0.001, 0.001) }, opacity: { value: 1 } },
      vertexShader: LAYER_VERTEX,
      fragmentShader: LAYER_FRAGMENT,
      transparent: true,
      depthTest: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
    });
    const geo = new THREE.PlaneGeometry(1, 1);
    geo.translate(0, 0.5, 0);                 // stands on its bottom edge
    this.mesh = new THREE.Mesh(geo, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
    this.aspect = def.aspect || 0.5;
    this.foot = new THREE.Vector3();
    this.height = 1;
    this.across = 0.5;           // where in the picture the person is, 0 left to 1 right: it turns about that line
    this.normal = new THREE.Vector3(0, 0, 1);
    video.addEventListener('loadedmetadata', () => {
      let w = video.videoWidth, h = video.videoHeight;
      this.material.uniforms.inset.value.set(0.5 / w, 0.5 / h);
      if (def.matte === 'right') w /= 2;
      if (def.matte === 'bottom') h /= 2;
      if (!def.aspect && w && h) this.aspect = w / h;
    });
  }

  get duration() {
    return Number.isFinite(this.video.duration) ? this.video.duration * this.slave.rate + this.slave.offset : NaN;
  }

  place(t) {
    const tr = this.def.track;
    const across = (k) => (k.across === undefined ? 0.5 : k.across);
    if (tr.length === 1 || t <= tr[0].t) {
      this.foot.copy(tr[0].foot);
      this.height = tr[0].height;
      this.across = across(tr[0]);
    } else if (t >= tr[tr.length - 1].t) {
      this.foot.copy(tr[tr.length - 1].foot);
      this.height = tr[tr.length - 1].height;
      this.across = across(tr[tr.length - 1]);
    } else {
      let lo = 0, hi = tr.length - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (tr[mid].t <= t) lo = mid; else hi = mid;
      }
      const a = tr[lo], b = tr[hi];
      const f = (t - a.t) / Math.max(1e-9, b.t - a.t);
      this.foot.lerpVectors(a.foot, b.foot, f);
      this.height = a.height + (b.height - a.height) * f;
      this.across = across(a) + (across(b) - across(a)) * f;
    }
  }

  // seatEye: where the chosen seat's eyes are; head: where the visitor's head is now.
  update(t, seatEye, head) {
    this.place(t);
    const d = this.def;
    let toward;
    if (d.turn === 'fixed' && d.facing) toward = d.facing.clone();
    else if (d.turn === 'camera' && d.recordedFrom) toward = d.recordedFrom.clone().sub(this.foot);
    else if (d.turn === 'head') toward = head.clone().sub(this.foot);
    else toward = seatEye.clone().sub(this.foot);
    toward.y = 0;
    if (toward.lengthSq() < 1e-8) toward.set(0, 0, 1);
    toward.normalize();
    this.normal.copy(toward);
    const aside = (0.5 - this.across) * this.height * this.aspect;      // the picture's middle, seen from the person
    this.mesh.position.set(this.foot.x + toward.z * aside, this.foot.y, this.foot.z - toward.x * aside);
    this.mesh.rotation.set(0, Math.atan2(toward.x, toward.z), 0);
    this.mesh.scale.set(this.height * this.aspect, this.height, 1);
    const s = this.slave;
    if (!s.inRange) this.hasPicture = false;
    else if (this.video.readyState >= 2) this.hasPicture = true;
    // While the file jumps to catch up, or runs short of data for a moment, the last picture
    // stays rather than the person vanishing.
    this.mesh.visible = s.inRange && !s.failed && (this.video.readyState >= 2 || this.hasPicture);
  }

  // Corners in viewer coordinates: top left, top right, bottom right, bottom left (as the visitor sees it).
  corners() {
    this.mesh.updateMatrixWorld(true);
    return [[-0.5, 1], [0.5, 1], [0.5, 0], [-0.5, 0]].map(([x, y]) => new THREE.Vector3(x, y, 0).applyMatrix4(this.mesh.matrixWorld));
  }

  // Degrees between where the visitor looks at the person from and where the camera stood.
  angleFromCamera(eye) {
    if (!this.def.recordedFrom) return NaN;
    const a = eye.clone().sub(this.foot); a.y = 0;
    const b = this.def.recordedFrom.clone().sub(this.foot); b.y = 0;
    if (a.lengthSq() < 1e-9 || b.lengthSq() < 1e-9) return NaN;
    return THREE.MathUtils.radToDeg(a.angleTo(b));
  }
}

// ---------------------------------------------------------------------------
// A wall display: the slide that was showing at each moment, as a flat image.

export class Display {
  constructor(def) {
    this.def = def;
    this.id = def.id;
    const c = def.corners;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      c[3].x, c[3].y, c[3].z, c[2].x, c[2].y, c[2].z, c[1].x, c[1].y, c[1].z, c[0].x, c[0].y, c[0].z,
    ]), 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), 2));
    geo.setIndex([0, 1, 2, 0, 2, 3]);
    this.material = new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.DoubleSide, toneMapped: false });
    this.mesh = new THREE.Mesh(geo, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 1;
    if (def.frameWidth > 0) this.mesh.add(this._frame(c, def.frameWidth));
    this.index = -2;             // slide now showing (-1: before the first)
    this.shownUrl = null;        // image now on the display
    this.pending = 0;            // images still loading for the current slide
    this.cache = new Map();      // url -> {texture, used}
    this.loader = new THREE.TextureLoader();
    this.mesh.visible = def.slides.length > 0;
  }

  // The dark frame round the picture: a flat ring, `wide` metres wide. c: top left, top right, bottom right, bottom left.
  _frame(c, wide) {
    const at = [];
    for (let i = 0; i < 4; i++) at.push(c[i].x, c[i].y, c[i].z);
    for (let i = 0; i < 4; i++) {
      const p = c[i].clone();
      p.addScaledVector(p.clone().sub(c[(i + 1) % 4]).normalize(), wide);
      p.addScaledVector(c[i].clone().sub(c[(i + 3) % 4]).normalize(), wide);
      at.push(p.x, p.y, p.z);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(at), 3));
    const index = [];
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4;
      index.push(i, j, j + 4, i, j + 4, i + 4);
    }
    geo.setIndex(index);
    const ring = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0x08080a, side: THREE.DoubleSide, toneMapped: false }));
    ring.frustumCulled = false;
    ring.renderOrder = 1;
    return ring;
  }

  indexAt(t) {
    const s = this.def.slides;
    let lo = -1, hi = s.length;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (s[mid].t <= t) lo = mid; else hi = mid;
    }
    return lo;
  }

  _texture(url, then) {
    let e = this.cache.get(url);
    if (!e) {
      e = { texture: null, waiting: [], failed: false };
      this.cache.set(url, e);
      this.loader.load(url, (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = 4;
        e.texture = tex;
        for (const f of e.waiting) f(tex);
        e.waiting = [];
      }, undefined, () => {
        e.failed = true;
        for (const f of e.waiting) f(null);
        e.waiting = [];
      });
    }
    e.used = performance.now();
    if (then) {
      if (e.texture || e.failed) then(e.texture);
      else e.waiting.push(then);
    }
  }

  update(t) {
    const s = this.def.slides;
    if (!s.length) return;
    const i = this.indexAt(t);
    if (i === this.index) return;
    this.index = i;
    const url = i >= 0 ? s[i].image : null;
    if (!url) {
      this.material.map = null;
      this.material.color.set(0x000000);
      this.material.needsUpdate = true;
      this.shownUrl = null;
    } else {
      this.pending++;
      this._texture(url, (tex) => {
        this.pending--;
        if (this.index !== i) return;          // moved on while loading
        this.material.map = tex;
        this.material.color.set(tex ? 0xffffff : 0x202020);
        this.material.needsUpdate = true;
        this.shownUrl = tex ? url : null;
      });
    }
    // have the next slide ready, and forget old ones
    if (i + 1 < s.length && s[i + 1].image) this._texture(s[i + 1].image, null);
    if (this.cache.size > 6) {
      const old = [...this.cache.entries()].filter(([u, e]) => u !== url && e.texture && e.texture !== this.material.map)
        .sort((a, b) => a[1].used - b[1].used);
      while (this.cache.size > 6 && old.length) {
        const [u, e] = old.shift();
        e.texture.dispose();
        this.cache.delete(u);
      }
    }
  }

  corners() {
    return this.def.corners.map((c) => c.clone());
  }
}

// ---------------------------------------------------------------------------
// Sound placed in the room.

export class AudioStage {
  constructor(audioDef, layers, debug) {
    this.def = audioDef;
    this.layers = layers;
    this.debug = debug;
    this.ctx = null;
    this.stems = [];
    this.slaves = [];
    this.files = new Map();       // src -> {el, slave, node, splitter}
    this.volume = 1;
    this.muted = false;
    this.error = '';
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!audioDef.stems.length) return;
    if (!AC) {
      this.error = 'This browser has no Web Audio; the sound is not placed.';
      return;
    }
    this.ctx = new AC({ latencyHint: 'playback' });
    this.master = this.ctx.createGain();
    this.master.gain.value = audioDef.gain;
    this.master.connect(this.ctx.destination);
    for (const s of audioDef.stems) {
      let file = this.files.get(s.src);
      if (!file) {
        const el = document.createElement('audio');
        el.preload = 'auto';
        el.src = s.src;
        if ('preservesPitch' in el) el.preservesPitch = false;
        const slave = new Slave(el, s.offset, s.rate, true);
        const node = this.ctx.createMediaElementSource(el);
        file = { el, slave, node, splitter: null };
        this.files.set(s.src, file);
        this.slaves.push(slave);
      }
      let source = file.node;
      let output = 0;
      if (s.channel !== null) {
        if (!file.splitter) {
          file.splitter = this.ctx.createChannelSplitter(8);
          file.node.connect(file.splitter);
        }
        source = file.splitter;
        output = s.channel;
      }
      const gain = this.ctx.createGain();
      gain.gain.value = s.gain;
      const stem = { def: s, gain, panner: null, pos: new THREE.Vector3(), levels: null, file };
      const placed = s.pos !== null || s.follow;
      if (placed) {
        gain.channelCount = 1;                       // one point in the room: one channel
        gain.channelCountMode = 'explicit';
        gain.channelInterpretation = 'speakers';
        const p = this.ctx.createPanner();
        p.panningModel = 'HRTF';
        p.distanceModel = 'inverse';
        p.refDistance = s.refDistance;
        p.rolloffFactor = s.rolloff;
        p.maxDistance = 10000;
        stem.panner = p;
        if (s.pos) stem.pos.copy(s.pos);
        source.connect(gain, output);
        gain.connect(p);
        p.connect(this.master);
      } else {
        source.connect(gain, output);
        gain.connect(this.master);
      }
      if (debug) {
        const tap = this.ctx.createGain();       // as the output would hear it: two channels
        tap.channelCount = 2;
        tap.channelCountMode = 'explicit';
        tap.channelInterpretation = 'speakers';
        (stem.panner || gain).connect(tap);
        const split = this.ctx.createChannelSplitter(2);
        tap.connect(split);
        const left = this.ctx.createAnalyser(), right = this.ctx.createAnalyser();
        left.fftSize = right.fftSize = 2048;
        split.connect(left, 0);
        split.connect(right, 1);
        stem.levels = { left, right, buf: new Float32Array(2048) };
      }
      this.stems.push(stem);
    }
    if (this.slaves.length) this.slaves[0].leads = true;
  }

  get master0() {
    return this.slaves.length ? this.slaves[0] : null;
  }

  // Must be called from a click or key press: browsers keep sound off until then.
  unlock() {
    if (this.ctx && this.ctx.state !== 'running') return this.ctx.resume().catch(() => {});
    return Promise.resolve();
  }

  setVolume(v, muted) {
    this.volume = v;
    this.muted = muted;
    if (this.master) this.master.gain.value = muted ? 0 : this.def.gain * v;
  }

  update(t, camera) {
    if (!this.ctx) return;
    const L = this.ctx.listener;
    const e = camera.matrixWorld.elements;
    const px = e[12], py = e[13], pz = e[14];
    const fx = -e[8], fy = -e[9], fz = -e[10];
    const ux = e[4], uy = e[5], uz = e[6];
    if (L.positionX) {
      L.positionX.value = px; L.positionY.value = py; L.positionZ.value = pz;
      L.forwardX.value = fx; L.forwardY.value = fy; L.forwardZ.value = fz;
      L.upX.value = ux; L.upY.value = uy; L.upZ.value = uz;
    } else {
      L.setPosition(px, py, pz);
      L.setOrientation(fx, fy, fz, ux, uy, uz);
    }
    for (const s of this.stems) {
      if (!s.panner) continue;
      if (s.def.follow) {
        const layer = this.layers.find((l) => l.id === s.def.follow);
        if (layer) s.pos.set(layer.foot.x, layer.foot.y + layer.height * 0.88, layer.foot.z);
      }
      const p = s.panner;
      if (p.positionX) {
        p.positionX.value = s.pos.x; p.positionY.value = s.pos.y; p.positionZ.value = s.pos.z;
      } else {
        p.setPosition(s.pos.x, s.pos.y, s.pos.z);
      }
    }
  }

  // Loudness now reaching each ear from each stem (only with debug on).
  levels() {
    const out = {};
    const rms = (an, buf) => {
      an.getFloatTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
      return Math.sqrt(sum / buf.length);
    };
    for (const s of this.stems) {
      if (s.levels) out[s.def.id] = { left: rms(s.levels.left, s.levels.buf), right: rms(s.levels.right, s.levels.buf) };
    }
    return out;
  }
}

// ---------------------------------------------------------------------------
// Captions: a WebVTT file, or cues in the scene file.

function vttTime(s) {
  const m = /^(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})$/.exec(s.trim());
  if (!m) return NaN;
  return (Number(m[1] || 0) * 3600) + Number(m[2]) * 60 + Number(m[3]) + Number(m[4].padEnd(3, '0')) / 1000;
}

export function parseVtt(text) {
  const cues = [];
  const blocks = text.replace(/\r/g, '').split(/\n{2,}/);
  for (const block of blocks) {
    const lines = block.split('\n');
    const at = lines.findIndex((l) => l.includes('-->'));
    if (at < 0) continue;
    const [a, rest] = lines[at].split('-->');
    const start = vttTime(a), end = vttTime((rest || '').trim().split(/\s+/)[0] || '');
    if (!Number.isFinite(start) || !Number.isFinite(end)) continue;
    const body = lines.slice(at + 1).join('\n').replace(/<[^>]*>/g, '').trim();
    if (body) cues.push({ start, end, text: body });
  }
  return cues;
}

export class Captions {
  constructor(def) {
    this.offset = def ? def.offset : 0;
    this.cues = def && def.cues ? def.cues.slice() : [];
    this.cues.sort((a, b) => a.start - b.start);
    this.error = '';
  }

  async load(def) {
    if (!def || !def.src) return;
    try {
      const res = await fetch(def.src);
      if (!res.ok) throw new Error(`status ${res.status}`);
      this.cues = parseVtt(await res.text());
      this.cues.sort((a, b) => a.start - b.start);
    } catch (e) {
      this.error = `captions could not be read: ${e.message}`;
    }
  }

  get available() {
    return this.cues.length > 0;
  }

  at(t) {
    const x = t - this.offset;
    const c = this.cues;
    let lo = -1, hi = c.length;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (c[mid].start <= x) lo = mid; else hi = mid;
    }
    // cues may overlap a little: look at the last two that have started
    for (let i = lo; i >= 0 && i >= lo - 2; i--) if (x < c[i].end) return c[i].text;
    return '';
  }
}
