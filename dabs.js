// JS port of zoeRam1/husshuss dabs.py: recognise dabs and half dabs from MediaPipe Pose landmarks.
// Points are in camera pixels (not mirrored). Distances are in shoulder widths.
// "Left"/"Right" are the person's own sides.

const NOSE = 0;
const SHOULDER = { Left: 11, Right: 12 };
const ELBOW = { Left: 13, Right: 14 };
const WRIST = { Left: 15, Right: 16 };
const OTHER = { Left: "Right", Right: "Left" };
const ARM_POINTS = [11, 12, 13, 14, 15, 16];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const norm = (a) => Math.hypot(a[0], a[1]);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function angleAt(a, b, c) {
  const u = sub(a, b), v = sub(c, b);
  const l = norm(u) * norm(v);
  return l === 0 ? 0 : (Math.acos(clamp(dot(u, v) / l, -1, 1)) * 180) / Math.PI;
}

function distToSegment(p, a, b) {
  const ab = sub(b, a);
  const t = clamp(dot(sub(p, a), ab) / Math.max(dot(ab, ab), 1e-9), 0, 1);
  return norm(sub(p, [a[0] + t * ab[0], a[1] + t * ab[1]]));
}

function findBody(pts, vis) {
  if (vis && Math.min(...ARM_POINTS.map((i) => vis[i])) < 0.5) return null;
  const ls = pts[SHOULDER.Left], rs = pts[SHOULDER.Right];
  const width = norm(sub(ls, rs));
  if (width === 0) return null;
  const middle = [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2];
  const left = [(ls[0] - rs[0]) / width, (ls[1] - rs[1]) / width];
  let up = [left[1], -left[0]];
  const noseSeen = !vis || vis[NOSE] >= 0.3;
  if (noseSeen) {
    if (dot(sub(pts[NOSE], middle), up) < 0) up = [-up[0], -up[1]];
  } else if (up[1] > 0) up = [-up[0], -up[1]];
  return { middle, width, left, up };
}

// Returns the straight arm's side ("Left"/"Right") if this is a dab, else null.
export function dabPose(pts, vis) {
  const body = findBody(pts, vis);
  if (!body) return null;
  const noseSeen = !vis || vis[NOSE] >= 0.3;
  const head = noseSeen ? pts[NOSE]
    : [body.middle[0] + 0.55 * body.width * body.up[0], body.middle[1] + 0.55 * body.width * body.up[1]];
  for (const side of ["Left", "Right"]) {
    const outward = side === "Left" ? body.left : [-body.left[0], -body.left[1]];
    let sh = pts[SHOULDER[side]], el = pts[ELBOW[side]], wr = pts[WRIST[side]];
    const reach = sub(wr, sh);
    const raised = (Math.atan2(dot(reach, body.up), dot(reach, outward)) * 180) / Math.PI;
    const straight = angleAt(sh, el, wr) >= 140 && norm(reach) >= 0.9 * body.width && raised >= 5 && raised <= 85;

    const bent = OTHER[side];
    sh = pts[SHOULDER[bent]]; el = pts[ELBOW[bent]]; wr = pts[WRIST[bent]];
    const folded = angleAt(sh, el, wr) <= 100
      && dot(sub(el, body.middle), body.up) >= -0.25 * body.width
      && dot(sub(wr, body.middle), body.up) >= 0
      && dot(sub(wr, body.middle), outward) >= -0.25 * body.width
      && distToSegment(head, el, wr) <= 0.6 * body.width;
    if (straight && folded) return side;
  }
  return null;
}

// speeds of f(sample) measured across two frames
function speeds(samples, f) {
  const out = [];
  for (let i = 1; i < samples.length; i++) {
    const a = samples[Math.max(0, i - 2)], b = samples[i];
    if (b.time > a.time) {
      const va = f(a), vb = f(b), dt = b.time - a.time;
      out.push(Array.isArray(va[0]) ? vb.map((v, k) => v.map((x, j) => (x - va[k][j]) / dt)) : vb.map((v, k) => (v - va[k]) / dt));
    }
  }
  return out;
}
const maxWristSpeed = (v) => Math.max(norm(v[0]), norm(v[1]));

export class DabDetector {
  constructor(minSpeed = 3.0, halfMinSpeed = 2.0) {
    this.minSpeed = minSpeed;
    this.halfMinSpeed = halfMinSpeed;
    this.historySeconds = 0.45;
    this.confirmFrames = 2;
    this.releaseSeconds = 0.25;
    this.maxGap = 0.25;
    this.sweepSeconds = 0.35;
    this.swipeTravel = 0.35;
    this.halfDelay = 0.12;
    this.halfCooldown = 0.3;
    this.afterDab = 0.6;
    this.history = [];
    this.speed = 0;
    this.poseSide = null;
    this.poseFrames = 0;
    this.dabCounted = false;
    this.lastDabSeen = -1e9;
    this.lastEvent = -1e9;
    this.waitingHalf = null;
    this.sweepCounted = null;
    this.sweepStart = -1e9;
  }

  // pts: array of [x,y] pixels or null; vis: visibility array; now: seconds. Returns event or null.
  update(pts, vis, now) {
    const body = pts ? findBody(pts, vis) : null;
    if (!body) {
      this.history = []; this.speed = 0; this.poseSide = null; this.poseFrames = 0;
      if (now - this.lastDabSeen > this.releaseSeconds) this.dabCounted = false;
      return this.releaseHalf(now);
    }
    this.remember(pts, body, now);
    const recent = speeds(this.history.slice(-3), (s) => s.wrists);
    this.speed = recent.length ? maxWristSpeed(recent[recent.length - 1]) : 0;
    if (this.sweepCounted && recent.length) this.checkSweepFinished(now);

    const side = dabPose(pts, vis);
    this.poseFrames = side !== null && side === this.poseSide ? this.poseFrames + 1 : side !== null ? 1 : 0;
    this.poseSide = side;
    if (side !== null) this.lastDabSeen = now;
    else if (now - this.lastDabSeen > this.releaseSeconds) this.dabCounted = false;

    if (side !== null && !this.dabCounted && this.poseFrames >= this.confirmFrames) return this.countDab(side, now);

    const sweep = this.findSweep(now);
    if (sweep && side === null && !this.dabCounted && !this.waitingHalf && now - this.lastEvent >= this.halfCooldown) {
      this.waitingHalf = { kind: "half", side: sweep[0], speed: sweep[1], time: now };
      this.sweepCounted = sweep[0];
      this.lastEvent = now;
    }
    return this.releaseHalf(now);
  }

  remember(pts, body, now) {
    const w = [WRIST.Left, WRIST.Right].map((i) => [(pts[i][0] - body.middle[0]) / body.width, (pts[i][1] - body.middle[1]) / body.width]);
    if (this.history.length && now - this.history[this.history.length - 1].time > this.maxGap) this.history = [];
    this.history.push({ time: now, wrists: w, sideways: w.map((p) => dot(p, body.left)) });
    this.history = this.history.filter((s) => now - s.time <= this.historySeconds);
  }

  countDab(side, now) {
    this.dabCounted = true;
    this.waitingHalf = null;
    this.sweepCounted = null; this.sweepStart = now;
    this.lastEvent = now;
    let peak = 0;
    for (const v of speeds(this.history, (s) => s.wrists)) peak = Math.max(peak, maxWristSpeed(v));
    return { kind: peak >= this.minSpeed ? "dab" : "slow", side, speed: peak, time: now };
  }

  findSweep(now) {
    const start = Math.max(this.sweepStart, this.lastDabSeen + this.afterDab);
    const samples = this.history.filter((s) => now - s.time <= this.sweepSeconds && s.time >= start);
    if (samples.length < 3) return null;
    let found = null;
    for (const [side, sign] of [["Left", 1], ["Right", -1]]) {
      const pos = samples.map((s) => s.sideways.map((x) => x * sign));
      const back = [0, 1].map((k) => pos.reduce((bi, p, i) => (p[k] < pos[bi][k] ? i : bi), 0));
      const last = pos[pos.length - 1];
      const distance = Math.min(last[0] - pos[back[0]][0], last[1] - pos[back[1]][1]);
      const moving = speeds(samples.slice(Math.min(...back)), (s) => s.sideways).map((v) => v.map((x) => x * sign));
      const speed = moving.length ? Math.min(Math.max(...moving.map((v) => v[0])), Math.max(...moving.map((v) => v[1]))) : 0;
      if (distance >= this.swipeTravel && speed >= this.halfMinSpeed && side !== this.sweepCounted) found = [side, speed];
    }
    return found;
  }

  checkSweepFinished(now) {
    const sign = this.sweepCounted === "Left" ? 1 : -1;
    const v = speeds(this.history.slice(-3), (s) => s.sideways).pop().map((x) => x * sign);
    if (Math.max(...v) < 0.5 * this.halfMinSpeed) { this.sweepCounted = null; this.sweepStart = now; }
  }

  releaseHalf(now) {
    if (this.waitingHalf && now - this.waitingHalf.time >= this.halfDelay) {
      const e = this.waitingHalf; this.waitingHalf = null; e.time = now; return e;
    }
    return null;
  }
}
