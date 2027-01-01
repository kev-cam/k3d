// SPDX-License-Identifier: GPL-3.0-or-later
// Worker: orders the splats far to near from the eye, so they can be blended.
//
// Distance from the eye is used, not depth along the view direction: the order
// then stays right while the head only turns, which is most of what a seated
// visitor does.
//
// Flat layers (a recorded person) stand inside the room. Splats are put in
// groups by which side of each layer's plane they are on, so a layer can be
// drawn after what is behind it and before what is in front of it.
//
// Messages in:
//   {type: 'init', centers: Float32Array(3 * n), count: n}
//   {type: 'sort', id, count, eye: [x, y, z], planes: Float32Array(4 * k), buffer?: Uint32Array}
//     planes: for each layer, far to near, [nx, ny, nz, d]; a point p is in front when n.p + d > 0.
// Message out:
//   {type: 'sorted', id, order: Uint32Array, count, groups: [n0, n1, ...]}
//     order holds group 0 (behind every layer) first, each group far to near.

let centers = null;
let total = 0;
let keys = null;
let dist = null;
let counts = null;

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    centers = m.centers;
    total = m.count;
    keys = new Uint32Array(total);
    dist = new Float32Array(total);
    return;
  }
  if (m.type !== 'sort' || centers === null) return;

  const n = Math.min(m.count, total);
  const ex = m.eye[0], ey = m.eye[1], ez = m.eye[2];
  const planes = m.planes;
  const k = planes.length >> 2;
  const order = m.buffer && m.buffer.length >= n ? m.buffer : new Uint32Array(total);

  let dmin = Infinity, dmax = -Infinity;
  for (let i = 0, j = 0; i < n; i++, j += 3) {
    const dx = centers[j] - ex, dy = centers[j + 1] - ey, dz = centers[j + 2] - ez;
    const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
    dist[i] = d;
    if (d < dmin) dmin = d;
    if (d > dmax) dmax = d;
  }
  const scale = n > 0 && dmax > dmin ? 65535 / (dmax - dmin) : 0;

  const bins = (k + 1) << 16;
  if (counts === null || counts.length !== bins) counts = new Uint32Array(bins);
  else counts.fill(0);

  for (let i = 0, j = 0; i < n; i++, j += 3) {
    const q = 65535 - (((dist[i] - dmin) * scale) | 0);       // far first
    let g = 0;
    if (k > 0) {
      const x = centers[j], y = centers[j + 1], z = centers[j + 2];
      for (let p = k - 1; p >= 0; p--) {
        const o = p << 2;
        if (planes[o] * x + planes[o + 1] * y + planes[o + 2] * z + planes[o + 3] > 0) { g = p + 1; break; }
      }
    }
    const key = (g << 16) | q;
    keys[i] = key;
    counts[key]++;
  }

  const groups = new Array(k + 1).fill(0);
  let sum = 0;
  for (let g = 0; g <= k; g++) {
    const base = g << 16;
    const before = sum;
    for (let q = 0; q < 65536; q++) {
      const c = counts[base + q];
      counts[base + q] = sum;
      sum += c;
    }
    groups[g] = sum - before;
  }
  for (let i = 0; i < n; i++) order[counts[keys[i]]++] = i;

  self.postMessage({ type: 'sorted', id: m.id, order, count: n, groups }, [order.buffer]);
};
