// SPDX-License-Identifier: GPL-3.0-or-later
// Read a scene file and turn it into what the viewer works with.
//
// The file gives everything in room coordinates (see viewer/README.md). Here it is
// checked and converted once to viewer coordinates: metres, Y up, right-handed.
// Only the splats stay in room coordinates; they are drawn through `toWorld`.

import * as THREE from '../vendor/three/three.module.js';

export class SceneError extends Error {}

function fail(where, what) {
  throw new SceneError(`scene file: ${where} ${what}`);
}

function num(v, where, fallback) {
  if (v === undefined || v === null) {
    if (fallback === undefined) fail(where, 'is missing');
    return fallback;
  }
  if (typeof v !== 'number' || !Number.isFinite(v)) fail(where, 'must be a number');
  return v;
}

function vec3(v, where) {
  if (!Array.isArray(v) || v.length !== 3 || v.some((x) => typeof x !== 'number' || !Number.isFinite(x))) {
    fail(where, 'must be three numbers [x, y, z]');
  }
  return new THREE.Vector3(v[0], v[1], v[2]);
}

function str(v, where, fallback) {
  if (v === undefined || v === null) {
    if (fallback === undefined) fail(where, 'is missing');
    return fallback;
  }
  if (typeof v !== 'string') fail(where, 'must be text');
  return v;
}

function frameMatrix(frame) {
  const m = new THREE.Matrix4();
  if (frame.matrix !== undefined) {
    const flat = Array.isArray(frame.matrix) ? frame.matrix.flat() : null;
    if (!flat || flat.length !== 16 || flat.some((x) => typeof x !== 'number')) {
      fail('frame.matrix', 'must be a 4 x 4 matrix (rows)');
    }
    m.set(...flat);
    return m;
  }
  const up = frame.up === undefined ? new THREE.Vector3(0, 1, 0) : vec3(frame.up, 'frame.up');
  if (up.length() < 1e-9) fail('frame.up', 'must not be zero');
  up.normalize();
  const q = new THREE.Quaternion().setFromUnitVectors(up, new THREE.Vector3(0, 1, 0));
  const s = num(frame.metres_per_unit, 'frame.metres_per_unit', 1);
  if (!(s > 0)) fail('frame.metres_per_unit', 'must be above zero');
  return m.compose(new THREE.Vector3(), q, new THREE.Vector3(s, s, s));
}

// Where a flat picture stands, from the camera that took it (all in room coordinates).
// The camera model is the usual one: a room point X is seen at pixel
// focal * (x/z, y/z) + centre, with (x, y, z) = rotation (X - position); the camera
// looks along +z, x is right, y is down. `crop` is the window of the camera picture that
// the video holds, `distance` how far along the camera's axis the person stood. `at` is one entry
// of the view's `path`: the person's own pixel column `x` and distance at a moment. The point
// returned is then below the person, not below the middle of the window: the picture turns about
// it, so that the person stays in place whichever seat it faces. `across`: where in the window
// that point is, 0 left to 1 right.
function fromView(v, where, at = null) {
  const position = vec3(v.position, `${where}.position`);
  const r = Array.isArray(v.rotation) ? v.rotation.flat() : null;
  if (!r || r.length !== 9 || r.some((x) => typeof x !== 'number' || !Number.isFinite(x))) {
    fail(`${where}.rotation`, 'must be a 3 x 3 matrix (rows), room to camera');
  }
  const focal = num(v.focal, `${where}.focal`);
  const distance = at && at.distance !== undefined ? num(at.distance, `${where}.path[].distance`) : num(v.distance, `${where}.distance`);
  if (!(focal > 0) || !(distance > 0)) fail(where, 'needs focal and distance above zero');
  const size = Array.isArray(v.size) && v.size.length === 2 ? v.size : null;
  const crop = Array.isArray(v.crop) && v.crop.length === 4 ? v.crop : (size ? [0, 0, size[0], size[1]] : null);
  if (!crop || crop.some((x) => typeof x !== 'number') || !(crop[2] > 0) || !(crop[3] > 0)) {
    fail(`${where}.crop`, 'must be [x, y, width, height] in pixels of the camera picture (or give size)');
  }
  const centre = Array.isArray(v.centre) && v.centre.length === 2 ? v.centre : (size ? [size[0] / 2, size[1] / 2] : null);
  if (!centre) fail(`${where}.centre`, 'is missing (or give size, and the middle of the picture is used)');
  // a point of the window's lower edge, in camera coordinates, then back to the room (transpose of rotation)
  const column = at && at.x !== undefined ? num(at.x, `${where}.path[].x`) : crop[0] + crop[2] / 2;
  const cx = (column - centre[0]) / focal * distance;
  const cy = (crop[1] + crop[3] - centre[1]) / focal * distance;
  const cz = distance;
  const foot = new THREE.Vector3(
    r[0] * cx + r[3] * cy + r[6] * cz,
    r[1] * cx + r[4] * cy + r[7] * cz,
    r[2] * cx + r[5] * cy + r[8] * cz,
  ).add(position);
  return { position, foot, height: crop[3] / focal * distance, aspect: crop[2] / crop[3], across: (column - crop[0]) / crop[2] };
}

// Heading of a horizontal direction, as a rotation about Y (three.js cameras look along -Z).
export function yawOf(dir) {
  return Math.atan2(-dir.x, -dir.z);
}

export async function loadScene(url) {
  const res = await fetch(url, { cache: 'no-cache' });
  if (!res.ok) throw new SceneError(`cannot read the scene file ${url} (status ${res.status})`);
  let doc;
  try {
    doc = await res.json();
  } catch (e) {
    throw new SceneError(`the scene file ${url} is not valid JSON: ${e.message}`);
  }
  return readScene(doc, new URL(url, location.href).href);
}

export function readScene(doc, baseUrl) {
  if (typeof doc !== 'object' || doc === null || doc.k3d_scene === undefined) {
    throw new SceneError('this file is not a k3d scene (no "k3d_scene" key)');
  }
  if (doc.k3d_scene !== 1) throw new SceneError(`scene format ${doc.k3d_scene} is not known to this viewer (it reads format 1)`);
  const warnings = [];
  const link = (path, where) => new URL(str(path, where), baseUrl).href;

  const toWorld = frameMatrix(doc.frame || {});
  const scale = new THREE.Vector3().setFromMatrixScale(toWorld).x;
  const point = (v, where) => vec3(v, where).applyMatrix4(toWorld);
  const direction = (v, where) => vec3(v, where).transformDirection(toWorld);   // unit length
  const length = (v, where, fallback) => num(v, where, fallback === undefined ? undefined : fallback / scale) * scale;

  const out = {
    title: str(doc.title, 'title', 'Untitled event'),
    note: str(doc.note, 'note', ''),
    toWorld,
    metresPerUnit: scale,
    warnings,
  };

  // --- room ---------------------------------------------------------------
  const room = doc.room || {};
  out.room = {
    ply: room.splats ? link(room.splats, 'room.splats') : null,
    compact: room.compact ? link(room.compact, 'room.compact') : null,
    compactSeen: room.compact_seen ? link(room.compact_seen, 'room.compact_seen') : null,
    seenProperty: str(room.seen_property, 'room.seen_property', ''),
    faintBelow: num(room.seen_faint_below, 'room.seen_faint_below', 2),
    solidFrom: num(room.seen_solid_from, 'room.seen_solid_from', 2),
    budget: num(room.budget, 'room.budget', 0),
    pointSize: num(room.point_size, 'room.point_size', 0.01),
    camerasTotal: num(room.camera_positions, 'room.camera_positions', 0),
    source: str(room.source, 'room.source', ''),
  };
  if (!out.room.ply && !out.room.compact) warnings.push('The scene has no room model; only the layers are shown.');

  // --- seats --------------------------------------------------------------
  out.seats = [];
  (doc.seats || []).forEach((s, i) => {
    const where = `seats[${i}]`;
    const eye = point(s.eye, `${where}.eye`);
    let dir;
    if (s.look_at !== undefined) dir = point(s.look_at, `${where}.look_at`).sub(eye);
    else dir = direction(s.facing, `${where}.facing`);
    dir.y = 0;
    if (dir.length() < 1e-6) fail(`${where}.facing`, 'must not point straight up or down');
    dir.normalize();
    out.seats.push({
      id: str(s.id, `${where}.id`, `seat${i + 1}`),
      label: str(s.label, `${where}.label`, `Seat ${i + 1}`),
      note: str(s.note, `${where}.note`, ''),
      eye,
      yaw: yawOf(dir),
      facing: dir,
      reach: length(s.reach, `${where}.reach`, 0.8),
    });
  });
  if (out.seats.length === 0) {
    warnings.push('The scene lists no seats; one was placed at the origin.');
    out.seats.push({ id: 'origin', label: 'Origin', note: '', eye: new THREE.Vector3(0, 1.2, 0), yaw: 0,
      facing: new THREE.Vector3(0, 0, -1), reach: 0.8 });
  }

  // --- time ---------------------------------------------------------------
  const time = doc.time || {};
  out.time = { start: num(time.start, 'time.start', 0), end: num(time.end, 'time.end', 0) };
  out.leftOut = (Array.isArray(doc.left_out) ? doc.left_out : []).filter((x) => typeof x === 'string').map((x) => x.slice(0, 600)).slice(0, 12);
  out.time.openAt = num(time.open_at, 'time.open_at', out.time.start);      // where the clock stands when the page opens

  // --- video layers (people, as recorded, flat) ----------------------------
  out.layers = [];
  (doc.layers || []).forEach((l, i) => {
    const where = `layers[${i}]`;
    let track;
    let seen = null;
    if (l.view !== undefined && l.foot === undefined && !Array.isArray(l.track)) {
      seen = fromView(l.view, `${where}.view`);
      const path = Array.isArray(l.view.path) ? l.view.path : [];
      track = (path.length ? path : [null]).map((k, j) => {
        const s = k ? fromView(l.view, `${where}.view`, k) : seen;
        const foot = s === seen ? s.foot.clone() : s.foot;
        return { t: k ? num(k.t, `${where}.view.path[${j}].t`) : 0, foot: foot.applyMatrix4(toWorld), height: s.height * scale, across: s.across };
      });
      track.sort((a, b) => a.t - b.t);
    } else if (Array.isArray(l.track) && l.track.length) {
      track = l.track.map((k, j) => ({
        t: num(k.t, `${where}.track[${j}].t`),
        foot: point(k.foot, `${where}.track[${j}].foot`),
        height: length(k.height === undefined ? l.height : k.height, `${where}.track[${j}].height`),
      }));
      track.sort((a, b) => a.t - b.t);
    } else {
      track = [{ t: 0, foot: point(l.foot, `${where}.foot`), height: length(l.height, `${where}.height`) }];
    }
    const matte = str(l.matte, `${where}.matte`, 'right');
    if (!['right', 'bottom', 'alpha', 'none'].includes(matte)) fail(`${where}.matte`, 'must be "right", "bottom", "alpha" or "none"');
    const turn = str(l.turn, `${where}.turn`, 'seat');
    if (!['seat', 'head', 'camera', 'fixed'].includes(turn)) fail(`${where}.turn`, 'must be "seat", "head", "camera" or "fixed"');
    out.layers.push({
      id: str(l.id, `${where}.id`, `layer${i + 1}`),
      label: str(l.label, `${where}.label`, 'Person'),
      note: str(l.note, `${where}.note`, ''),
      video: link(l.video, `${where}.video`),
      matte,
      offset: num(l.offset, `${where}.offset`, 0),
      rate: num(l.rate, `${where}.rate`, 1),
      aspect: num(l.aspect, `${where}.aspect`, seen ? seen.aspect : 0),
      track,
      turn,
      facing: l.facing !== undefined ? direction(l.facing, `${where}.facing`) : null,
      recordedFrom: l.recorded_from !== undefined ? point(l.recorded_from, `${where}.recorded_from`)
        : (seen ? seen.position.applyMatrix4(toWorld) : null),
    });
  });

  // --- wall displays --------------------------------------------------------
  out.displays = [];
  const displays = doc.displays || (doc.display ? [doc.display] : []);
  displays.forEach((d, i) => {
    const where = `displays[${i}]`;
    if (!Array.isArray(d.corners) || d.corners.length !== 4) fail(`${where}.corners`, 'must be four points: top left, top right, bottom right, bottom left');
    const corners = d.corners.map((c, j) => point(c, `${where}.corners[${j}]`));
    const slides = (d.slides || []).map((s, j) => ({
      t: num(s.t, `${where}.slides[${j}].t`),
      image: s.image ? link(s.image, `${where}.slides[${j}].image`) : null,
      label: str(s.label, `${where}.slides[${j}].label`, ''),
    }));
    slides.sort((a, b) => a.t - b.t);
    out.displays.push({
      id: str(d.id, `${where}.id`, `display${i + 1}`),
      label: str(d.label, `${where}.label`, 'Display'),
      corners,
      slides,
      clear: length(d.clear, `${where}.clear`, 0.06),
      frameWidth: length(d.frame_width, `${where}.frame_width`, 0),
      note: str(d.note, `${where}.note`, ''),
    });
  });

  // --- sound ----------------------------------------------------------------
  const audio = doc.audio || {};
  out.audio = { gain: num(audio.gain, 'audio.gain', 1), stems: [] };
  (audio.stems || []).forEach((s, i) => {
    const where = `audio.stems[${i}]`;
    out.audio.stems.push({
      id: str(s.id, `${where}.id`, `stem${i + 1}`),
      label: str(s.label, `${where}.label`, `Sound ${i + 1}`),
      src: link(s.src, `${where}.src`),
      channel: s.channel === undefined || s.channel === null ? null : num(s.channel, `${where}.channel`),
      pos: s.pos ? point(s.pos, `${where}.pos`) : null,
      follow: str(s.follow, `${where}.follow`, ''),
      gain: num(s.gain, `${where}.gain`, 1),
      offset: num(s.offset, `${where}.offset`, 0),
      rate: num(s.rate, `${where}.rate`, 1),
      refDistance: length(s.ref_distance, `${where}.ref_distance`, 2),
      rolloff: num(s.rolloff, `${where}.rolloff`, 1),
      note: str(s.note, `${where}.note`, ''),
    });
  });
  for (const s of out.audio.stems) {
    if (s.follow && !out.layers.some((l) => l.id === s.follow)) fail(`audio stem "${s.id}".follow`, `names a layer that does not exist: ${s.follow}`);
  }

  // --- captions ---------------------------------------------------------------
  const cap = doc.captions || null;
  out.captions = null;
  if (cap) {
    out.captions = {
      src: cap.src ? link(cap.src, 'captions.src') : null,
      offset: num(cap.offset, 'captions.offset', 0),
      cues: Array.isArray(cap.cues) ? cap.cues.map((c, j) => ({
        start: num(c.start, `captions.cues[${j}].start`),
        end: num(c.end, `captions.cues[${j}].end`),
        text: str(c.text, `captions.cues[${j}].text`),
      })) : null,
      note: str(cap.note, 'captions.note', ''),
    };
  }

  // The end of the event, if the file does not say: the last thing that happens.
  if (!(out.time.end > out.time.start)) {
    let end = out.time.start;
    for (const d of out.displays) for (const s of d.slides) end = Math.max(end, s.t + 5);
    for (const l of out.layers) for (const k of l.track) end = Math.max(end, k.t);
    out.time.end = end;
    out.time.open = true;      // may be extended when the media report their lengths
  }
  return out;
}
