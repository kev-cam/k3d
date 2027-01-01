// SPDX-License-Identifier: GPL-3.0-or-later
// The room as Gaussian splats: readers for the two file formats, and the drawing.
//
// Formats:
//   .ply    the standard 3D Gaussian splat file (binary little endian; x y z,
//           f_dc_0..2, opacity, scale_0..2, rot_0..3; higher colour terms ignored).
//           A per-splat count of camera positions is read when present.
//           A plain coloured point cloud (x y z red green blue) is also accepted
//           and shown as small round dots.
//   .splat  the common compact layout, 32 bytes a splat: position 3 x float32,
//           scale 3 x float32, colour RGBA 4 x uint8, rotation 4 x uint8 (w x y z).
//           Ordered most important first, so the start of the file is a thinned
//           room. The camera count is a side file, one byte a splat, same order.

import * as THREE from '../vendor/three/three.module.js';

const TEX_W = 2048;
const SH_C0 = 0.28209479177387814;
const SEEN_NAMES = ['seen', 'support', 'n_seen', 'n_views', 'num_views', 'views', 'view_count', 'n_cams', 'n_cameras', 'coverage'];
const PLY_SIZES = {
  char: 1, int8: 1, uchar: 1, uint8: 1, short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8,
};

export async function fetchBytes(url, onProgress, maxBytes) {
  const headers = {};
  if (maxBytes) headers.Range = `bytes=0-${maxBytes - 1}`;
  const res = await fetch(url, { headers });
  if (!res.ok) throw new Error(`cannot load ${url} (status ${res.status})`);
  const size = Number(res.headers.get('Content-Length')) || 0;
  let whole = size;
  const cr = res.headers.get('Content-Range');
  if (res.status === 206 && cr) {
    const m = /\/(\d+)\s*$/.exec(cr);
    if (m) whole = Number(m[1]);
  }
  if (!res.body || !size) {
    const buffer = await res.arrayBuffer();
    return { buffer, whole: whole || buffer.byteLength };
  }
  let out = new Uint8Array(size);
  let got = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > out.length) {
      const bigger = new Uint8Array(Math.max(out.length * 2, got + value.length));
      bigger.set(out.subarray(0, got));
      out = bigger;
    }
    out.set(value, got);
    got += value.length;
    if (onProgress) onProgress(Math.min(1, got / size));
  }
  return { buffer: got === out.length ? out.buffer : out.buffer.slice(0, got), whole: Math.max(whole, got) };
}

function plyReader(view, type, offset, stride) {
  switch (type) {
    case 'float': case 'float32': return (i) => view.getFloat32(i * stride + offset, true);
    case 'double': case 'float64': return (i) => view.getFloat64(i * stride + offset, true);
    case 'uchar': case 'uint8': return (i) => view.getUint8(i * stride + offset);
    case 'char': case 'int8': return (i) => view.getInt8(i * stride + offset);
    case 'ushort': case 'uint16': return (i) => view.getUint16(i * stride + offset, true);
    case 'short': case 'int16': return (i) => view.getInt16(i * stride + offset, true);
    case 'uint': case 'uint32': return (i) => view.getUint32(i * stride + offset, true);
    case 'int': case 'int32': return (i) => view.getInt32(i * stride + offset, true);
    default: throw new Error(`PLY: unknown property type ${type}`);
  }
}

// Returns {n, pos, scale, rot, rgba, seen, ordered, points}. Scales are lengths,
// rot is a unit quaternion (w x y z), rgba is 0..255 with alpha = opacity.
export function parsePly(buffer, seenProperty = '', pointSize = 0.01, limit = 0) {
  const bytes = new Uint8Array(buffer);
  const marker = [101, 110, 100, 95, 104, 101, 97, 100, 101, 114];   // "end_header"
  let end = -1;
  const scan = Math.min(bytes.length, 65536);
  for (let i = 0; i + marker.length < scan && end < 0; i++) {
    let hit = true;
    for (let j = 0; j < marker.length; j++) if (bytes[i + j] !== marker[j]) { hit = false; break; }
    if (hit) {
      end = i + marker.length;
      while (end < bytes.length && bytes[end] !== 10) end++;
      end++;
    }
  }
  if (end < 0) throw new Error('not a PLY file (no header)');
  const lines = new TextDecoder('ascii').decode(bytes.subarray(0, end)).split(/\r?\n/);
  if (lines[0].trim() !== 'ply') throw new Error('not a PLY file');
  let format = '';
  let n = 0;
  let element = '';
  let first = true;
  const props = [];
  for (const line of lines) {
    const w = line.trim().split(/\s+/);
    if (w[0] === 'format') format = w[1];
    else if (w[0] === 'element') {
      element = w[1];
      if (element === 'vertex') {
        if (!first) throw new Error('PLY: the vertex element must come first');
        n = parseInt(w[2], 10);
      }
      first = false;
    } else if (w[0] === 'property' && element === 'vertex') {
      if (w[1] === 'list') throw new Error('PLY: list properties are not supported');
      if (!(w[1] in PLY_SIZES)) throw new Error(`PLY: unknown property type ${w[1]}`);
      props.push({ type: w[1], name: w[2] });
    }
  }
  if (format !== 'binary_little_endian') throw new Error(`PLY: only binary little endian files are read (this one is ${format || 'unknown'})`);
  let stride = 0;
  const at = {};
  for (const p of props) {
    at[p.name] = { type: p.type, offset: stride };
    stride += PLY_SIZES[p.type];
  }
  if (!(n >= 0) || end + n * stride > buffer.byteLength) throw new Error('PLY: the file is shorter than its header says');
  const view = new DataView(buffer, end);
  const get = (name) => (at[name] ? plyReader(view, at[name].type, at[name].offset, stride) : null);
  const need = (name) => {
    const g = get(name);
    if (!g) throw new Error(`PLY: property ${name} is missing`);
    return g;
  };

  const gx = need('x'), gy = need('y'), gz = need('z');
  const isSplat = !!(at.scale_0 && at.rot_0 && at.opacity);
  let seenName = seenProperty && at[seenProperty] ? seenProperty : '';
  if (!seenName && !seenProperty) seenName = SEEN_NAMES.find((s) => at[s]) || '';
  const gseen = seenName ? get(seenName) : null;

  const pos = new Float32Array(n * 3);
  const scale = new Float32Array(n * 3);
  const rot = new Float32Array(n * 4);
  const rgba = new Uint8Array(n * 4);
  const seen = gseen ? new Float32Array(n) : null;
  const weight = new Float32Array(n);
  const clamp255 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);

  if (isSplat) {
    const s0 = need('scale_0'), s1 = need('scale_1'), s2 = need('scale_2');
    const r0 = need('rot_0'), r1 = need('rot_1'), r2 = need('rot_2'), r3 = need('rot_3');
    const c0 = need('f_dc_0'), c1 = need('f_dc_1'), c2 = need('f_dc_2');
    const op = need('opacity');
    for (let i = 0; i < n; i++) {
      pos[3 * i] = gx(i); pos[3 * i + 1] = gy(i); pos[3 * i + 2] = gz(i);
      const a = Math.exp(s0(i)), b = Math.exp(s1(i)), c = Math.exp(s2(i));
      scale[3 * i] = a; scale[3 * i + 1] = b; scale[3 * i + 2] = c;
      let w = r0(i), x = r1(i), y = r2(i), z = r3(i);
      const len = Math.hypot(w, x, y, z) || 1;
      rot[4 * i] = w / len; rot[4 * i + 1] = x / len; rot[4 * i + 2] = y / len; rot[4 * i + 3] = z / len;
      const alpha = 1 / (1 + Math.exp(-op(i)));
      rgba[4 * i] = clamp255((0.5 + SH_C0 * c0(i)) * 255 + 0.5);
      rgba[4 * i + 1] = clamp255((0.5 + SH_C0 * c1(i)) * 255 + 0.5);
      rgba[4 * i + 2] = clamp255((0.5 + SH_C0 * c2(i)) * 255 + 0.5);
      rgba[4 * i + 3] = clamp255(alpha * 255 + 0.5);
      weight[i] = alpha * (a * b + b * c + a * c);
      if (seen) seen[i] = gseen(i);
    }
  } else {
    const cr = get('red'), cg = get('green'), cb = get('blue');
    const ca = get('alpha');
    for (let i = 0; i < n; i++) {
      pos[3 * i] = gx(i); pos[3 * i + 1] = gy(i); pos[3 * i + 2] = gz(i);
      scale[3 * i] = scale[3 * i + 1] = scale[3 * i + 2] = pointSize;
      rot[4 * i] = 1;
      rgba[4 * i] = cr ? cr(i) : 200; rgba[4 * i + 1] = cg ? cg(i) : 200; rgba[4 * i + 2] = cb ? cb(i) : 200;
      rgba[4 * i + 3] = ca ? ca(i) : 255;
      weight[i] = 1;
      if (seen) seen[i] = gseen(i);
    }
  }

  // The order in which splats are kept when the room is thinned: a draw in which opaque and
  // large splats are the likeliest to come early, so that a thinned room keeps what covers
  // most and still has some of everything. (A strict "largest first" order drops whole
  // surfaces made of small splats.) splatpack.py makes the same order.
  // (The points of a point cloud all weigh the same: for them it is a plain shuffle.)
  let data = { n, pos, scale, rot, rgba, seen, points: !isSplat, seenName };
  if (n > 1) {
    const order = new Uint32Array(n);
    const key = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      order[i] = i;
      key[i] = -Math.log(hash01(i)) / Math.max(weight[i], 1e-12);
    }
    order.sort((a, b) => key[a] - key[b]);
    data = reorder(data, order, limit > 0 ? Math.min(limit, n) : n);
  }
  data.whole = n;
  return data;
}

// A fixed pseudo-random number in (0, 1) for each index (the same in splatpack.py).
function hash01(i) {
  let x = (i + 1) | 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  x ^= x >>> 16;
  return ((x >>> 0) + 0.5) / 4294967296;
}

function reorder(d, order, m) {
  const pos = new Float32Array(m * 3), scale = new Float32Array(m * 3), rot = new Float32Array(m * 4);
  const rgba = new Uint8Array(m * 4), seen = d.seen ? new Float32Array(m) : null;
  for (let i = 0; i < m; i++) {
    const j = order[i];
    pos[3 * i] = d.pos[3 * j]; pos[3 * i + 1] = d.pos[3 * j + 1]; pos[3 * i + 2] = d.pos[3 * j + 2];
    scale[3 * i] = d.scale[3 * j]; scale[3 * i + 1] = d.scale[3 * j + 1]; scale[3 * i + 2] = d.scale[3 * j + 2];
    rot[4 * i] = d.rot[4 * j]; rot[4 * i + 1] = d.rot[4 * j + 1]; rot[4 * i + 2] = d.rot[4 * j + 2]; rot[4 * i + 3] = d.rot[4 * j + 3];
    rgba[4 * i] = d.rgba[4 * j]; rgba[4 * i + 1] = d.rgba[4 * j + 1]; rgba[4 * i + 2] = d.rgba[4 * j + 2]; rgba[4 * i + 3] = d.rgba[4 * j + 3];
    if (seen) seen[i] = d.seen[j];
  }
  return { n: m, pos, scale, rot, rgba, seen, points: d.points, seenName: d.seenName };
}

export function parseCompact(buffer, seenBytes = null, whole = 0) {
  const n = Math.floor(buffer.byteLength / 32);
  const f = new Float32Array(buffer, 0, n * 8);
  const u = new Uint8Array(buffer, 0, n * 32);
  const pos = new Float32Array(n * 3), scale = new Float32Array(n * 3), rot = new Float32Array(n * 4);
  const rgba = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    pos[3 * i] = f[8 * i]; pos[3 * i + 1] = f[8 * i + 1]; pos[3 * i + 2] = f[8 * i + 2];
    scale[3 * i] = f[8 * i + 3]; scale[3 * i + 1] = f[8 * i + 4]; scale[3 * i + 2] = f[8 * i + 5];
    const o = 32 * i + 24;
    rgba[4 * i] = u[o]; rgba[4 * i + 1] = u[o + 1]; rgba[4 * i + 2] = u[o + 2]; rgba[4 * i + 3] = u[o + 3];
    const w = (u[o + 4] - 128) / 128, x = (u[o + 5] - 128) / 128, y = (u[o + 6] - 128) / 128, z = (u[o + 7] - 128) / 128;
    const len = Math.hypot(w, x, y, z) || 1;
    rot[4 * i] = w / len; rot[4 * i + 1] = x / len; rot[4 * i + 2] = y / len; rot[4 * i + 3] = z / len;
  }
  let seen = null;
  if (seenBytes && seenBytes.byteLength >= n) {
    const s = new Uint8Array(seenBytes);
    seen = new Float32Array(n);
    for (let i = 0; i < n; i++) seen[i] = s[i];
  }
  return { n, pos, scale, rot, rgba, seen, points: false, seenName: seen ? 'side file' : '', whole: Math.max(whole, n) };
}

const VERTEX = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;

uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform sampler2D tCenter;     // x y z, and how well the splat was seen (0..1)
uniform sampler2D tCovA;       // covariance xx xy xz yy
uniform sampler2D tCovB;       // covariance yz zz
uniform sampler2D tColor;
uniform int texWidth;
uniform vec2 viewport;         // pixels of the eye being drawn
uniform vec2 focal;            // pixels
uniform int seenMode;          // 0 as it is, 1 fade, 2 mark, 3 hide
uniform vec3 markColor;
uniform float maxPixels;
uniform float faintest;        // opacity below which a splat is not drawn
uniform float thin;            // 0 when the whole room is drawn; see SplatRoom._setThin

in vec3 position;              // corner of the quad, -2..2
in uint splatIndex;

out vec4 vColor;
out vec2 vPos;

void main() {
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);      // outside the view unless set below
  int idx = int(splatIndex);
  ivec2 uv = ivec2(idx % texWidth, idx / texWidth);
  vec4 color = texelFetch(tColor, uv, 0);
  if (color.a < 0.004) return;
  vec4 cw = texelFetch(tCenter, uv, 0);
  float seen = cw.w;
  if (seenMode == 3 && seen <= 0.0) return;

  vec4 cam = modelViewMatrix * vec4(cw.xyz, 1.0);
  if (cam.z > -0.03) return;
  vec4 clip = projectionMatrix * cam;
  float lim = 1.3 * clip.w;
  if (clip.x < -lim || clip.x > lim || clip.y < -lim || clip.y > lim) return;

  vec4 ca = texelFetch(tCovA, uv, 0);
  vec4 cb = texelFetch(tCovB, uv, 0);
  mat3 cov = mat3(ca.x, ca.y, ca.z, ca.y, ca.w, cb.x, ca.z, cb.x, cb.y);
  if (thin > 0.0) {
    // a thinned room: this splat stands in for neighbours that are not drawn
    float kept = 1.0 - exp(-thin * cb.z);
    cov *= min(6.0, 1.0 / max(kept, 0.01));
  }
  mat3 W = mat3(modelViewMatrix);
  mat3 M = W * cov * transpose(W);             // covariance in view space

  float iz = -1.0 / cam.z;
  vec2 tanLim = 0.65 * viewport / focal;
  float tx = clamp(cam.x * iz, -tanLim.x, tanLim.x);
  float ty = clamp(cam.y * iz, -tanLim.y, tanLim.y);
  vec3 j0 = vec3(focal.x * iz, 0.0, focal.x * tx * iz);
  vec3 j1 = vec3(0.0, focal.y * iz, focal.y * ty * iz);
  vec3 m0 = M * j0;
  vec3 m1 = M * j1;
  float a = dot(j0, m0) + 0.3;
  float b = dot(j0, m1);
  float d = dot(j1, m1) + 0.3;

  float mid = 0.5 * (a + d);
  float rad = length(vec2(0.5 * (a - d), b));
  float l1 = mid + rad;
  float l2 = max(mid - rad, 0.1);
  vec2 v1 = abs(b) < 1e-6 ? (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(b, l1 - a));
  vec2 v2 = vec2(-v1.y, v1.x);

  if (seenMode == 1) {
    float grey = dot(color.rgb, vec3(0.299, 0.587, 0.114));
    color.rgb = mix(vec3(grey) * 0.85, color.rgb, seen);
    color.a *= mix(0.3, 1.0, seen);
  } else if (seenMode == 2) {
    color.rgb = mix(markColor, color.rgb, 0.2 + 0.8 * seen);
  } else if (seenMode == 3) {
    color.a *= seen;
  }
  vColor = color;

  // The quad need not reach further than the splat can be seen: a faint splat drops below
  // "faintest" closer to its middle. Real rooms are full of faint splats, and every pixel costs.
  float reach = log(color.a / faintest);                        // where color.a * exp(-r2) is that faint
  if (reach <= 0.0) return;
  vPos = position.xy * 0.5 * sqrt(min(4.0, reach));
  vec2 offset = vPos.x * min(sqrt(2.0 * l1), maxPixels) * v1
              + vPos.y * min(sqrt(2.0 * l2), maxPixels) * v2;
  vec2 ndc = clip.xy / clip.w + offset * 2.0 / viewport;
  gl_Position = vec4(ndc * clip.w, clip.z, clip.w);
}
`;

const FRAGMENT = /* glsl */ `
precision highp float;
in vec4 vColor;
in vec2 vPos;
out vec4 fragColor;
void main() {
  float r2 = dot(vPos, vPos);
  if (r2 > 4.0) discard;
  float alpha = exp(-r2) * vColor.a;
  fragColor = vec4(vColor.rgb * alpha, alpha);
}
`;

export const SEEN_MODES = ['off', 'fade', 'mark', 'hide'];

// The six directions of RoomCover: forward and up (right is forward x up). The dome's shader in main.js knows them too.
const COVER_FACES = [
  [[1, 0, 0], [0, 1, 0]], [[-1, 0, 0], [0, 1, 0]], [[0, 0, 1], [0, 1, 0]],
  [[0, 0, -1], [0, 1, 0]], [[0, 1, 0], [0, 0, -1]], [[0, -1, 0], [0, 0, -1]],
];

// How much of what one sees from a point is the room, in every direction: six small square
// pictures side by side (3 x 2) whose alpha is the share of the view the splats cover there.
export class RoomCover {
  constructor(size = 128) {
    this.size = size;
    this.target = new THREE.WebGLRenderTarget(3 * size, 2 * size,
      { type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, generateMipmaps: false });
    this.target.scissorTest = true;
    this.camera = new THREE.PerspectiveCamera(90, 1, 0.05, 1000);
    this.texture = this.target.texture;
  }

  draw(renderer, room, eye) {
    const n = this.size, c = this.camera;
    const was = { target: renderer.getRenderTarget(), xr: renderer.xr.enabled, alpha: renderer.getClearAlpha(), colour: renderer.getClearColor(new THREE.Color()) };
    renderer.xr.enabled = false;
    renderer.setClearColor(0x000000, 0);
    COVER_FACES.forEach(([f, u], i) => {
      this.target.viewport.set((i % 3) * n, Math.floor(i / 3) * n, n, n);
      this.target.scissor.copy(this.target.viewport);
      renderer.setRenderTarget(this.target);
      c.position.copy(eye);
      c.up.fromArray(u);
      c.lookAt(eye.x + f[0], eye.y + f[1], eye.z + f[2]);
      c.updateMatrixWorld(true);
      renderer.render(room.group, c);
    });
    renderer.setRenderTarget(was.target);
    renderer.setClearColor(was.colour, was.alpha);
    renderer.xr.enabled = was.xr;
  }

  // The share of the view the room fills in one direction (viewer coordinates), 0 to 1. Slow; for the test.
  share(renderer, dir) {
    const d = dir.clone().normalize();
    let best = 0, most = -1;
    COVER_FACES.forEach(([f], i) => {
      const along = d.x * f[0] + d.y * f[1] + d.z * f[2];
      if (along > most) { most = along; best = i; }
    });
    const f = new THREE.Vector3(...COVER_FACES[best][0]), u = new THREE.Vector3(...COVER_FACES[best][1]);
    const r = f.clone().cross(u);
    const at = (k) => Math.min(this.size - 1, Math.floor((0.5 + 0.5 * k / most) * this.size));
    const out = new Float32Array(4);
    const half = new Uint16Array(4);
    renderer.readRenderTargetPixels(this.target, (best % 3) * this.size + at(d.dot(r)), Math.floor(best / 3) * this.size + at(d.dot(u)), 1, 1, half);
    for (let i = 0; i < 4; i++) out[i] = THREE.DataUtils.fromHalfFloat(half[i]);
    return out[3];
  }
}

export class SplatRoom {
  // layers: how many flat layers stand in the room (the splats are drawn in layers + 1 groups).
  constructor(layers = 0) {
    this.group = new THREE.Group();
    this.group.matrixAutoUpdate = false;
    this.groups = layers + 1;
    this.meshes = [];
    this.whole = 0;          // splats in the file
    this.loaded = 0;         // splats in memory
    this.shown = 0;          // splats being drawn (the budget)
    this.hasSeen = false;
    this.seenName = '';
    this.faintShare = 0;     // share of loaded splats that the cameras hardly saw
    this.hidden = 0;         // splats removed where a display goes
    this.points = false;
    this.sorts = 0;          // finished sorts
    this.sortMs = 0;
    this.resortDistance = 0.02;   // metres the head may move before the order is made again
    this._planes = new Float32Array(0);
    this._dirty = false;
    this._busy = false;
    this._sortedEye = new THREE.Vector3(1e9, 0, 0);
    this._sortedCount = -1;
    this._requestId = 0;
    this._spare = null;
    this._eye = new THREE.Vector3();
    this._inv = new THREE.Matrix4();
    this._vp = new THREE.Vector4();
    this._waiters = [];
    this.uniforms = {
      tCenter: { value: null }, tCovA: { value: null }, tCovB: { value: null }, tColor: { value: null },
      texWidth: { value: TEX_W },
      viewport: { value: new THREE.Vector2(1, 1) },
      focal: { value: new THREE.Vector2(1, 1) },
      seenMode: { value: 1 },
      markColor: { value: new THREE.Color(1.0, 0.1, 0.75) },
      maxPixels: { value: 1024 },
      faintest: { value: 1 / 400 },
      thin: { value: 0 },
    };
    this.material = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      uniforms: this.uniforms,
      transparent: true,
      depthTest: true,
      depthWrite: false,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
      side: THREE.DoubleSide,
    });
    this.worker = null;
  }

  // room: the `room` part of a read scene. caps: {load: most splats to keep in memory}.
  async load(room, caps, onProgress) {
    let data;
    const wantCompact = room.compact && (caps.preferCompact || !room.ply);
    if (wantCompact) {
      const { buffer, whole } = await fetchBytes(room.compact, onProgress, caps.load * 32);
      const count = Math.min(Math.floor(buffer.byteLength / 32), caps.load);
      let seenBytes = null;
      if (room.compactSeen) {
        try {
          seenBytes = (await fetchBytes(room.compactSeen, null, count)).buffer;
        } catch (e) {
          seenBytes = null;
        }
      }
      data = parseCompact(buffer.byteLength > count * 32 ? buffer.slice(0, count * 32) : buffer, seenBytes, Math.floor(whole / 32));
    } else if (room.ply) {
      const { buffer } = await fetchBytes(room.ply, onProgress);
      data = parsePly(buffer, room.seenProperty, room.pointSize, caps.load);
    } else {
      return;
    }
    this.setData(data, room);
  }

  setData(data, room = {}) {
    const n = data.n;
    this.whole = data.whole || n;
    this.loaded = n;
    this.points = !!data.points;
    this.hasSeen = !!data.seen;
    this.seenName = data.seenName || '';
    const h = Math.max(1, Math.ceil(n / TEX_W));
    const center = new Float32Array(TEX_W * h * 4);
    const covA = new Float32Array(TEX_W * h * 4);
    const covB = new Float32Array(TEX_W * h * 4);
    const color = new Uint8Array(TEX_W * h * 4);
    const weight = new Float32Array(n);
    this._weight = weight;
    const faint = room.faintBelow === undefined ? 2 : room.faintBelow;
    const solid = Math.max(room.solidFrom === undefined ? 2 : room.solidFrom, faint);
    let faintCount = 0;
    for (let i = 0; i < n; i++) {
      const w = data.rot[4 * i], x = data.rot[4 * i + 1], y = data.rot[4 * i + 2], z = data.rot[4 * i + 3];
      const sx = data.scale[3 * i], sy = data.scale[3 * i + 1], sz = data.scale[3 * i + 2];
      // rotation matrix times the scales
      const m00 = (1 - 2 * (y * y + z * z)) * sx, m01 = 2 * (x * y - w * z) * sy, m02 = 2 * (x * z + w * y) * sz;
      const m10 = 2 * (x * y + w * z) * sx, m11 = (1 - 2 * (x * x + z * z)) * sy, m12 = 2 * (y * z - w * x) * sz;
      const m20 = 2 * (x * z - w * y) * sx, m21 = 2 * (y * z + w * x) * sy, m22 = (1 - 2 * (x * x + y * y)) * sz;
      const o = 4 * i;
      covA[o] = m00 * m00 + m01 * m01 + m02 * m02;
      covA[o + 1] = m00 * m10 + m01 * m11 + m02 * m12;
      covA[o + 2] = m00 * m20 + m01 * m21 + m02 * m22;
      covA[o + 3] = m10 * m10 + m11 * m11 + m12 * m12;
      covB[o] = m10 * m20 + m11 * m21 + m12 * m22;
      covB[o + 1] = m20 * m20 + m21 * m21 + m22 * m22;
      // what the thinning order went by: opacity times size
      weight[i] = covB[o + 2] = data.rgba[o + 3] / 255 * (sx * sy + sy * sz + sx * sz);
      center[o] = data.pos[3 * i]; center[o + 1] = data.pos[3 * i + 1]; center[o + 2] = data.pos[3 * i + 2];
      let conf = 1;
      if (data.seen) {
        conf = Math.min(1, Math.max(0, (data.seen[i] - faint + 1) / (solid - faint + 1)));
        if (data.seen[i] < faint) faintCount++;
      }
      center[o + 3] = conf;
      color[o] = data.rgba[o]; color[o + 1] = data.rgba[o + 1]; color[o + 2] = data.rgba[o + 2]; color[o + 3] = data.rgba[o + 3];
    }
    this.faintShare = n ? faintCount / n : 0;
    this._color = color;
    this._center = center;

    const tex = (array, type, internal) => {
      const t = new THREE.DataTexture(array, TEX_W, h, THREE.RGBAFormat, type);
      t.internalFormat = internal;
      t.magFilter = t.minFilter = THREE.NearestFilter;
      t.generateMipmaps = false;
      t.colorSpace = THREE.NoColorSpace;
      t.needsUpdate = true;
      return t;
    };
    this.uniforms.tCenter.value = tex(center, THREE.FloatType, 'RGBA32F');
    this.uniforms.tCovA.value = tex(covA, THREE.FloatType, 'RGBA32F');
    this.uniforms.tCovB.value = tex(covB, THREE.FloatType, 'RGBA32F');
    this.uniforms.tColor.value = tex(color, THREE.UnsignedByteType, 'RGBA8');

    const corners = new THREE.BufferAttribute(new Float32Array([-2, -2, 0, 2, -2, 0, 2, 2, 0, -2, 2, 0]), 3);
    for (let g = 0; g < this.groups; g++) {
      const geo = new THREE.InstancedBufferGeometry();
      geo.setAttribute('position', corners);
      geo.setIndex([0, 1, 2, 0, 2, 3]);
      const index = new THREE.InstancedBufferAttribute(new Uint32Array(Math.max(1, n)), 1);
      index.setUsage(THREE.DynamicDrawUsage);
      geo.setAttribute('splatIndex', index);
      geo.instanceCount = 0;
      const mesh = new THREE.Mesh(geo, this.material);
      mesh.frustumCulled = false;
      mesh.renderOrder = 10 + 2 * g;
      mesh.onBeforeRender = (renderer, scene, camera) => {
        renderer.getCurrentViewport(this._vp);
        const pe = camera.projectionMatrix.elements;
        this.uniforms.viewport.value.set(this._vp.z, this._vp.w);
        this.uniforms.focal.value.set(pe[0] * this._vp.z * 0.5, pe[5] * this._vp.w * 0.5);
        this.material.uniformsNeedUpdate = true;
      };
      this.meshes.push(mesh);
      this.group.add(mesh);
    }

    this.worker = new Worker(new URL('./sortworker.js', import.meta.url));
    this.worker.onmessage = (e) => this._sorted(e.data);
    const centers = new Float32Array(data.pos);     // the worker gets its own copy
    this.worker.postMessage({ type: 'init', centers, count: n }, [centers.buffer]);
    this.shown = n;
    this._dirty = true;
    this._setThin();
  }

  // When only part of the room is drawn, each splat drawn stands in for neighbours that are
  // not, and is drawn larger: by as much as its own chance of being kept was small. The order
  // of the splats is a draw in which that chance is 1 - exp(-thin * weight); `thin` is found
  // here from the splats drawn, so that together they stand for the whole file.
  _setThin() {
    const m = this.shown, whole = this.whole, w = this._weight;
    let thin = 0;
    if (w && m > 0 && m < whole) {
      const step = Math.max(1, Math.floor(m / 20000));
      const standFor = (t) => {
        let sum = 0, k = 0;
        for (let i = 0; i < m; i += step) {
          if (!(w[i] > 0)) continue;
          sum += 1 / Math.max(1e-6, 1 - Math.exp(-t * w[i]));
          k++;
        }
        return k ? sum * m / k : 0;
      };
      let lo = 1e-12, hi = 1e15;
      for (let i = 0; i < 70; i++) {
        const mid = Math.sqrt(lo * hi);
        if (standFor(mid) > whole) lo = mid; else hi = mid;
      }
      thin = Math.sqrt(lo * hi);
    }
    this.uniforms.thin.value = thin;
  }

  // Hide the splats inside flat boxes (where a display image is drawn instead).
  // Each zone: {origin, u, v, depth} in room coordinates: a rectangle origin + a*u + b*v, a and b in 0..1,
  // and everything within `depth` of its plane.
  clearZones(zones) {
    if (!this._color || !zones.length) return;
    const c = this._center, col = this._color;
    let hidden = 0;
    for (const z of zones) {
      const ul = z.u.lengthSq(), vl = z.v.lengthSq();
      const nrm = new THREE.Vector3().crossVectors(z.u, z.v).normalize();
      for (let i = 0; i < this.loaded; i++) {
        const o = 4 * i;
        if (col[o + 3] === 0) continue;
        const px = c[o] - z.origin.x, py = c[o + 1] - z.origin.y, pz = c[o + 2] - z.origin.z;
        if (Math.abs(px * nrm.x + py * nrm.y + pz * nrm.z) > z.depth) continue;
        const a = (px * z.u.x + py * z.u.y + pz * z.u.z) / ul;
        if (a < 0 || a > 1) continue;
        const b = (px * z.v.x + py * z.v.y + pz * z.v.z) / vl;
        if (b < 0 || b > 1) continue;
        col[o + 3] = 0;
        hidden++;
      }
    }
    this.hidden += hidden;
    this.uniforms.tColor.value.needsUpdate = true;
  }

  setBudget(count) {
    const s = Math.max(0, Math.min(this.loaded, Math.round(count)));
    if (s !== this.shown) {
      this.shown = s;
      this._dirty = true;
      this._setThin();
    }
    return this.shown;
  }

  setSeenMode(mode) {
    const i = SEEN_MODES.indexOf(mode);
    if (i < 0) return;
    this.uniforms.seenMode.value = this.hasSeen ? i : 0;
    this.seenMode = mode;
  }

  // planes: [{point: Vector3, normal: Vector3}] in viewer coordinates, far to near; the normal points at the visitor.
  setPlanes(planes) {
    const k = Math.min(planes.length, this.groups - 1);
    const next = new Float32Array(4 * k);
    this._inv.copy(this.group.matrixWorld).invert();
    const n = new THREE.Vector3(), p = new THREE.Vector3();
    const m3 = new THREE.Matrix3().setFromMatrix4(this.group.matrixWorld).transpose();
    for (let i = 0; i < k; i++) {
      p.copy(planes[i].point).applyMatrix4(this._inv);
      n.copy(planes[i].normal).applyMatrix3(m3).normalize();
      next[4 * i] = n.x; next[4 * i + 1] = n.y; next[4 * i + 2] = n.z; next[4 * i + 3] = -n.dot(p);
    }
    let same = next.length === this._planes.length;
    for (let i = 0; same && i < next.length; i++) if (Math.abs(next[i] - this._planes[i]) > 1e-4) same = false;
    if (!same) {
      this._planes = next;
      this._dirty = true;
    }
  }

  // Call once a frame with the visitor's camera (the head, not one eye).
  update(camera) {
    if (!this.worker || this._busy) return;
    this._inv.copy(this.group.matrixWorld).invert();
    this._eye.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(this._inv);
    const scale = this.group.matrixWorld.getMaxScaleOnAxis() || 1;
    const moved = this._eye.distanceTo(this._sortedEye) * scale > this.resortDistance;
    if (!this._dirty && !moved) return;
    this._dirty = false;
    this._busy = true;
    this._sortedEye.copy(this._eye);
    this._sentAt = performance.now();
    const msg = { type: 'sort', id: ++this._requestId, count: this.shown, eye: [this._eye.x, this._eye.y, this._eye.z],
      planes: this._planes, buffer: this._spare };
    const transfer = this._spare ? [this._spare.buffer] : [];
    this._spare = null;
    this.worker.postMessage(msg, transfer);
  }

  _sorted(m) {
    if (m.type !== 'sorted') return;
    let start = 0;
    for (let g = 0; g < this.groups; g++) {
      const count = m.groups[g] || 0;
      const geo = this.meshes[g].geometry;
      const attr = geo.getAttribute('splatIndex');
      if (count > 0) {
        attr.array.set(m.order.subarray(start, start + count));
        attr.clearUpdateRanges();
        attr.addUpdateRange(0, count);
        attr.needsUpdate = true;
      }
      geo.instanceCount = count;
      start += count;
    }
    this._spare = m.order;
    this._busy = false;
    this._sortedCount = m.count;
    this.sorts++;
    this.sortMs = performance.now() - this._sentAt;
    if (!this._dirty) {
      const w = this._waiters;
      this._waiters = [];
      for (const f of w) f();
    }
  }

  // Resolves when the drawing order matches the latest request.
  settled() {
    if (!this.worker || (!this._busy && !this._dirty && this.sorts > 0)) return Promise.resolve();
    return new Promise((resolve) => this._waiters.push(resolve));
  }

  dispose() {
    if (this.worker) this.worker.terminate();
    for (const k of ['tCenter', 'tCovA', 'tCovB', 'tColor']) if (this.uniforms[k].value) this.uniforms[k].value.dispose();
    for (const m of this.meshes) m.geometry.dispose();
    this.material.dispose();
  }
}
