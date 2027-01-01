// SPDX-License-Identifier: GPL-3.0-or-later
// What to leave out when frames come too slowly. It never adds anything: the visitor does that.
//
// Two things cost time in a room of splats: how many there are, and how many pixels they cover.
// Which one matters depends on the machine and on the size of the picture. A thinned room covers
// as many pixels as a full one (each splat kept stands in for its neighbours and is drawn larger),
// so where pixels are what costs, thinning only makes the room worse. So: first leave out the
// faint rims of the splats, which saves pixels and hardly shows; then thin, and look whether
// that made frames quicker; if not, take it back and leave the number alone.

// opacity below which a splat is not drawn, step by step
export const FAINTEST = [1 / 400, 1 / 200, 1 / 100];

export class Governor {
  constructor() {
    this.faint = 0;
    this.trial = null;          // how it was before the thinning that is being tried
    this.useless = false;       // thinning was tried and did not help
  }

  // Another picture size or another way of drawing (a headset): what was found out no longer holds.
  fresh() {
    this.trial = null;
    this.useless = false;
  }

  // frameMs: what a frame takes now; targetMs: what it should take; shown: splats drawn now;
  // least: never fewer than this. Returns the one thing to change now, or null:
  // { faintest } or { budget }.
  step(frameMs, targetMs, shown, least) {
    const t = this.trial;
    if (t && shown <= 0.66 * t.shown) {
      this.trial = null;
      if (frameMs > 0.9 * t.frameMs) {
        this.useless = true;
        return { budget: t.shown };
      }
    }
    if (frameMs <= 1.35 * targetMs) {
      this.trial = null;
      return null;
    }
    if (this.faint < FAINTEST.length - 1) {
      this.faint++;
      return { faintest: FAINTEST[this.faint] };
    }
    if (this.useless || shown <= least) return null;
    if (!this.trial) this.trial = { shown, frameMs };
    return { budget: Math.max(least, Math.round(shown * 0.8)) };
  }
}
