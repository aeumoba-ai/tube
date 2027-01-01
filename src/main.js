import { FilesetResolver, FaceLandmarker } from '@mediapipe/tasks-vision';

const params = new URLSearchParams(location.search);
const obs = params.get('obs') === '1';
const flip = params.get('mirror') === '0' ? 1 : -1;

if (obs) document.body.classList.add('obs');

const canvas = document.getElementById('stage');
const ctx = canvas.getContext('2d');
const video = document.getElementById('cam');
const statusEl = document.getElementById('status');
const startBtn = document.getElementById('start');
const status = (t) => { statusEl.textContent = t; };

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const smoothstep = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const follow = (cur, goal, tau, dt) => cur + (goal - cur) * (1 - Math.exp(-dt / tau));
const softClamp = (v, lim) => lim * Math.tanh(v / lim); // saturating curve: no hard snap at range edges
const dead = (v, e) => (Math.abs(v) < e ? 0 : v); // deadband: kills idle micro-drift
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const med3 = (buf, v) => { buf.push(v); if (buf.length > 3) buf.shift(); return [...buf].sort((a, b) => a - b)[buf.length >> 1]; };

// One-Euro filter (Casiez 2012): adaptive low-pass. Heavy averaging at rest (rock
// steady), rising cutoff during fast motion (no lag). The standard for rig tracking.
class OneEuro {
  constructor(minCutoff, beta = 0, dCutoff = 1) { this.fc = minCutoff; this.beta = beta; this.dfc = dCutoff; this.prev = null; this.prevT = 0; this.dx = 0; }
  static alpha(cutoff, dt) { return 1 / (1 + 1 / (2 * Math.PI * cutoff * dt)); }
  filter(x, t) {
    if (this.prev === null) { this.prev = x; this.prevT = t; return x; }
    const dt = clamp(t - this.prevT, 1e-3, 0.1);
    const dx = (x - this.prev) / dt;
    this.dx += (dx - this.dx) * OneEuro.alpha(this.dfc, dt);
    const a = OneEuro.alpha(this.fc + this.beta * Math.abs(this.dx), dt);
    const y = a * x + (1 - a) * this.prev;
    this.prev = y; this.prevT = t;
    return y;
  }
}

const controls = { tx: 0, ty: 0, yaw: 0, pitch: 0, roll: 0, gazeX: 0, gazeY: 0, blink: 0, mouth: 0 };
const target = { ...controls };
const manual = { ...controls };
let manualActive = false;

const sliderDefs = [
  ['tx', 'Geser X', -1, 1, 0.01], ['ty', 'Geser Y', -1, 1, 0.01],
  ['yaw', 'Yaw', -1, 1, 0.01], ['pitch', 'Pitch', -1, 1, 0.01],
  ['roll', 'Roll', -1, 1, 0.01], ['gazeX', 'Bola mata X', -1, 1, 0.01],
  ['gazeY', 'Bola mata Y', -1, 1, 0.01], ['blink', 'Kedip', 0, 1, 0.01],
  ['mouth', 'Mulut', 0, 1, 0.01],
];
for (const [key, label, min, max, step] of sliderDefs) {
  const row = document.createElement('label');
  row.className = 'row';
  const txt = document.createElement('span'); txt.textContent = label;
  const input = document.createElement('input');
  input.type = 'range'; input.min = min; input.max = max; input.step = step; input.value = 0;
  const val = document.createElement('span'); val.textContent = '0';
  input.addEventListener('input', () => {
    manualActive = true;
    manual[key] = +input.value;
    val.textContent = (+input.value).toFixed(1);
  });
  row.append(txt, input, val);
  document.getElementById('sliders').append(row);
}
addEventListener('keydown', (e) => {
  if (e.key.toLowerCase() === 'h' && !obs) document.getElementById('hud').hidden = !document.getElementById('hud').hidden;
});

const loadImage = (src) => new Promise((resolve, reject) => {
  const img = new Image();
  img.onload = () => resolve(img);
  img.onerror = () => reject(new Error(`Gagal memuat ${src}`));
  img.src = src;
});

// Feather cutout alpha so parts blend into the face instead of showing hard seams.
function feather(img, px) {
  const c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  g.globalCompositeOperation = 'destination-in';
  g.filter = `blur(${px}px)`;
  g.drawImage(img, 0, 0);
  return c;
}

// The head cutout carries beige collar corners that peek out when the head turns.
let layout, images;
try {
  layout = await (await fetch('./layout.json')).json();
  images = Object.fromEntries(await Promise.all(
    layout.order.map(async (k) => [
      k, await loadImage('./parts/' + k.split('/').pop()).then((img) => feather(img, k === '04_badan_dan_aksesoris/badan_jas_pink_kemeja.png' ? 1.5 : 2.5))
    ])
  ));
} catch (err) {
  status('Aset gagal dimuat: ' + err.message);
  throw err;
}

let landmarker = null;
async function initTracker() {
  const vision = await FilesetResolver.forVisionTasks('./wasm');
  const baseOptions = { modelAssetPath: './models/face_landmarker.task', delegate: 'GPU' };
  const opts = {
    baseOptions, runningMode: 'VIDEO', numFaces: 1,
    outputFaceBlendshapes: true, outputFacialTransformationMatrixes: false,
  };
  try { landmarker = await FaceLandmarker.createFromOptions(vision, opts); }
  catch { landmarker = await FaceLandmarker.createFromOptions(vision, { ...opts, baseOptions: { ...baseOptions, delegate: 'CPU' } }); }
}

// ---- Stage 1: feature extraction ------------------------------------------------
// Multi-landmark, translation-invariant ratios so head position, rotation and
// expression are decoupled: everything is normalized by face size and measured
// relative to rigid facial structure, never in absolute screen coordinates.
const LM = { forehead: 10, nose: 1, chin: 152, earL: 234, earR: 454, eyeOutL: 33, eyeInL: 133, eyeOutR: 263, eyeInR: 362, lidUpL: 159, lidDnL: 145, lidUpR: 386, lidDnR: 374, mouthUp: 13, mouthDn: 14 };
function faceFeatures(lm) {
  if (!lm || lm.length < 468) return null; // partial landmarks: hold instead of guessing
  const p = {};
  for (const [k, i] of Object.entries(LM)) { if (!lm[i]) return null; p[k] = lm[i]; }
  const avgIris = (i) => { let x = 0, y = 0; for (let j = i; j < i + 4; j++) { x += lm[j].x; y += lm[j].y; } return { x: x / 4, y: y / 4 }; };
  const eyeY = (p.eyeOutL.y + p.eyeOutR.y) / 2;
  const faceW = Math.max(0.001, 0.5 * (dist(p.earL, p.earR) + dist(p.eyeOutL, p.eyeOutR) * 1.45));
  const faceH = Math.max(0.001, dist(p.forehead, p.chin));
  // Rigid center: forehead + chin + ear midpoint. The nose is excluded on purpose —
  // it swings with yaw, which would fake translation.
  const center = {
    x: (p.forehead.x + p.chin.x + (p.earL.x + p.earR.x) / 2) / 3,
    y: (p.forehead.y + p.chin.y + (p.earL.y + p.earR.y) / 2) / 3,
  };
  // Yaw: nose offset from the eye line + cheek-distance asymmetry (scale-free,
  // survives zoom and leans). Pitch: nose drop below the eye line + its share of
  // face height. Roll: true angle of eye line averaged with ear line.
  const noseOff = (p.nose.x - (p.eyeOutL.x + p.eyeOutR.x) / 2) / faceW;
  const dL = dist(p.nose, p.earL), dR = dist(p.nose, p.earR);
  const no = noseOff * 1.6 + ((dL - dR) / (dL + dR)) * 1.1;
  const ny = ((p.nose.y - eyeY) / faceH) * 1.4 + ((p.nose.y - eyeY) / Math.max(0.001, p.chin.y - eyeY)) * 0.8;
  const roll = 0.5 * Math.atan2(p.eyeOutR.y - p.eyeOutL.y, p.eyeOutR.x - p.eyeOutL.x)
             + 0.5 * Math.atan2(p.earR.y - p.earL.y, p.earR.x - p.earL.x);
  // Eye aspect ratio: geometric blink cross-check (works even if blendshapes drop).
  const ear = ((dist(p.lidUpL, p.lidDnL) / Math.max(0.001, dist(p.eyeOutL, p.eyeInL)))
             + dist(p.lidUpR, p.lidDnR) / Math.max(0.001, dist(p.eyeOutR, p.eyeInR))) / 2;
  const mo = dist(p.mouthUp, p.mouthDn) / faceH; // geometric mouth opening
  const f = { cx: center.x, cy: center.y, faceW, no, ny, roll, ear, mo };
  if (lm.length >= 478 && p.eyeInL.x !== p.eyeOutL.x && p.eyeInR.x !== p.eyeOutR.x) {
    const irisL = avgIris(468), irisR = avgIris(473);
    f.gx = ((irisL.x - p.eyeOutL.x) / (p.eyeInL.x - p.eyeOutL.x) - (irisR.x - p.eyeOutR.x) / (p.eyeInR.x - p.eyeOutR.x)) / 2;
    f.gy = ((irisL.y - p.lidUpL.y) / (p.lidDnL.y - p.lidUpL.y) + (irisR.y - p.lidUpR.y) / (p.lidDnR.y - p.lidUpR.y)) / 2;
    f.quality = 1;
  } else {
    f.quality = 0.5; // gaze channels unavailable this frame: hold previous gaze
  }
  return f;
}

// ---- Stage 2: neutral calibration with stability gate + MAD outlier rejection ----
let neutral = null;
const calib = { samples: [], times: [], skip: 0 };
const CAL_KEYS = ['cx', 'cy', 'no', 'ny', 'roll', 'gx', 'gy', 'ear', 'mo', 'faceW'];
function trimmedMean(samples) {
  const out = {};
  for (const k of CAL_KEYS) {
    const v = samples.map((s) => s[k]).filter((x) => x !== undefined).sort((a, b) => a - b);
    if (!v.length) continue;
    const mid = v[v.length >> 1];
    const mad = Math.max(0.0005, v.map((x) => Math.abs(x - mid)).sort((a, b) => a - b)[v.length >> 1]);
    const keep = v.filter((x) => Math.abs(x - mid) <= Math.max(3 * mad, 0.01));
    out[k] = keep.reduce((a, b) => a + b, 0) / keep.length;
  }
  return out;
}
function settled() {
  const s = calib.samples;
  if (s.length < 12) return false;
  const a = s[s.length - 1], b = s[Math.max(0, s.length - 12)];
  return Math.abs(a.cx - b.cx) < 0.012 && Math.abs(a.cy - b.cy) < 0.012 && Math.abs(a.no - b.no) < 0.02;
}
function calibrate(f, now) {
  if (calib.skip++ < 3) return; // tracker warm-up frames are unstable
  calib.samples.push(f); calib.times.push(now);
  const span = (now - calib.times[0]) / 1000;
  // Time-based, not frame-count-based: settles in ~0.8 s on a real camera even if
  // inference runs slow, and never waits forever on a low-fps feed.
  if ((calib.samples.length >= 12 && span >= 0.8 && settled()) || span >= 4) {
    neutral = trimmedMean(calib.samples);
    calib.samples = []; calib.times = [];
  }
}
// Slow drift absorption: while the face barely moves, the neutral pose creeps
// toward it so lighting changes / posture shifts never accumulate as offset.
function driftNeutral(f, dt) {
  const k = 1 - Math.exp(-dt / 30);
  for (const c of CAL_KEYS) {
    if (f[c] === undefined || neutral[c] === undefined) continue;
    if (Math.abs(f[c] - neutral[c]) < 0.012) neutral[c] += (f[c] - neutral[c]) * k;
  }
}

// ---- Stage 3: per-frame tracking: median -> neutral -> soft mapping --------------
let faceSeen = false;
function track(now) {
  if (!landmarker || video.readyState < 2 || video.currentTime === track.lastTime) return;
  track.lastTime = video.currentTime;
  let res;
  try { res = landmarker.detectForVideo(video, performance.now()); } catch { return; }
  const f = res.faceLandmarks?.length ? faceFeatures(res.faceLandmarks[0]) : null;
  if (!f) {
    faceSeen = false;
    // Face gone: glide home to the calibrated pose instead of freezing mid-pose.
    if (now - track.lastSeen > 500 && !manualActive) for (const k of Object.keys(target)) target[k] = 0;
    return;
  }
  faceSeen = true;
  track.lastSeen = now;
  manualActive = false;
  track.conf += (f.quality - track.conf) * 0.1;
  for (const k of CAL_KEYS) if (f[k] !== undefined) f[k] = med3(track.buf[k], f[k]); // spike removal

  if (!neutral) calibrate(f, now);
  else if (Math.hypot(f.cx - neutral.cx, f.cy - neutral.cy) > 0.35) { calib.samples = []; calib.times = []; calib.skip = 0; calibrate(f, now); } // jumped: recalibrate
  else driftNeutral(f, (now - track.lastNow) / 1000);
  track.lastNow = now;
  const n = neutral;
  if (!n) return;

  const bs = Object.fromEntries(res.faceBlendshapes?.[0]?.categories.map((c) => [c.categoryName, c.score]) ?? []);
  target.tx = dead(softClamp(flip * (f.cx - n.cx) * 3.4, 1), 0.004);
  target.ty = dead(softClamp((f.cy - n.cy) * 3.4, 1), 0.004);
  target.yaw = softClamp(flip * (f.no - n.no) * 7.5, 1);
  target.pitch = softClamp((f.ny - n.ny) * 6.5, 1);
  target.roll = softClamp(flip * (f.roll - n.roll) * 2.4, 1);
  if (f.gx !== undefined && n.gx !== undefined) {
    target.gazeX = softClamp(flip * (f.gx - n.gx) * 3.5, 1);
    target.gazeY = softClamp((f.gy - n.gy) * 3.5, 1);
  }
  // Blink: blendshape primary, geometric EAR as backup; mouth: jawOpen primary,
  // lip-gap geometry as backup. Max() keeps whichever reacts first.
  const blinkBs = clamp(Math.max(bs.eyeBlinkLeft ?? 0, bs.eyeBlinkRight ?? 0) * 1.2, 0, 1);
  const blinkGeo = n.ear ? clamp((n.ear - f.ear) / (n.ear * 0.5), 0, 1) * 0.9 : 0;
  target.blink = clamp(Math.max(blinkBs, blinkGeo), 0, 1);
  const jawBs = clamp((bs.jawOpen ?? 0) * 2.2, 0, 1);
  const jawGeo = n.mo ? clamp((f.mo - n.mo) / Math.max(0.02, n.mo * 1.6), 0, 1) * 0.85 : 0;
  target.mouth = clamp(Math.max(jawBs, jawGeo), 0, 1);
  track.scaleRaw = clamp(f.faceW / n.faceW, 0.9, 1.1);
}
track.lastTime = -1;
track.lastSeen = -1e9;
track.lastNow = 0;
track.conf = 1;
track.scaleRaw = 1;
track.scaleSm = 1;
track.scaleF = new OneEuro(0.5, 0.05);
track.buf = Object.fromEntries(CAL_KEYS.map((k) => [k, []]));

async function startCamera() {
  if (landmarker) return;
  startBtn.disabled = true;
  status('Memuat model pelacakan wajah…');
  try { await initTracker(); } catch (err) { status('Model gagal dimuat: ' + err.message); startBtn.disabled = false; return; }
  status('Meminta izin kamera…');
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false,
    });
    await video.play();
    status(obs ? '' : 'Kamera aktif — lacak kepala, bola mata, kedip, mulut');
  } catch (err) {
    status('Kamera tidak bisa dibuka: ' + err.message);
    startBtn.disabled = false;
  }
}
startBtn.addEventListener('click', startCamera);
if (obs) startCamera(); else status('Klik "Aktifkan Kamera", atau pakai slider untuk uji rig');

function drawPart(name, dx = 0, dy = 0, alpha = 1) {
  if (alpha <= 0.01) return;
  const p = layout.parts[name], img = images[name];
  ctx.globalAlpha = alpha;
  ctx.drawImage(img, p.x + dx, p.y + dy, img.width * p.scale, img.height * p.scale);
}

let lastFrame = performance.now();
let nextIdleBlink = lastFrame + 2500;
let idleBlinkUntil = 0;
// Per-channel One-Euro tuning: head channels average harder at rest, gaze stays quick.
const filters = {
  tx: new OneEuro(0.6, 0.055), ty: new OneEuro(0.6, 0.055),
  yaw: new OneEuro(0.7, 0.07), pitch: new OneEuro(0.7, 0.07), roll: new OneEuro(0.7, 0.07),
  gazeX: new OneEuro(1.6, 0.22), gazeY: new OneEuro(1.6, 0.22), mouth: new OneEuro(2.0, 0.3),
};
function render(now) {
  const dt = clamp((now - lastFrame) / 1000, 0.001, 0.1);
  lastFrame = now;

  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = innerWidth, h = innerHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  track(now);
  // Subtle idle blink when no face is detected, so the rig still feels alive.
  if (landmarker && faceSeen) nextIdleBlink = now + 3000 + Math.random() * 3000;
  else if (landmarker && !faceSeen && now > nextIdleBlink) { idleBlinkUntil = now + 130; nextIdleBlink = now + 3000 + Math.random() * 3000; }
  if (!manualActive && now < idleBlinkUntil) target.blink = 1;

  const src = manualActive ? manual : target;
  // Stage 4: One-Euro smoothing per channel (blink keeps its snappy asymmetric follow).
  const tSec = now / 1000;
  for (const k of Object.keys(controls)) {
    if (k === 'blink') controls[k] = follow(controls[k], src[k], src[k] > controls[k] ? 0.025 : 0.07, dt);
    else controls[k] = filters[k].filter(src[k], tSec);
  }
  track.scaleSm = track.scaleF.filter(track.scaleRaw, tSec);
  if (manualActive) status('Mode manual (slider)');
  else if (landmarker && !obs) status(faceSeen ? `Kamera aktif — kualitas pelacakan ${Math.round(track.conf * 100)}%` : 'Wajah tidak terdeteksi');

  const { tx, ty, yaw, pitch, roll, gazeX, gazeY, blink, mouth } = controls;
  const breathe = Math.sin(now * 0.0022) * 1.4;
  const headX = tx * 62, headY = ty * 48 + breathe;
  const px = yaw * 4, py = pitch * 3; // tiny bounded parallax: features stay attached
  const [pivotX, pivotY] = [500, 815]; // neck base

  const fit = Math.min(w, h) / layout.size;
  ctx.translate((w - layout.size * fit) / 2, (h - layout.size * fit) / 2);
  ctx.scale(fit, fit);

  // One transform for the entire head group — nothing slides apart.
  ctx.save();
  ctx.translate(pivotX + headX, pivotY + headY);
  ctx.rotate(roll * 0.22);
  ctx.scale(track.scaleSm * (1 - Math.abs(yaw) * 0.025), track.scaleSm * (1 - Math.abs(pitch) * 0.015));
  ctx.translate(-pivotX, -pivotY);

  drawPart('04_badan_dan_aksesoris/pita_pink_besar.png', -px * 0.2, -py * 0.15);
  drawPart('03_hidung_mulut_telinga/telinga_kanan_foto.png');
  drawPart('01_kepala_dan_rambut/kepala_wajah_dasar.png');

  const m = smoothstep(0.12, 0.85, mouth);
  drawPart('03_hidung_mulut_telinga/mulut_terbuka.png', px * 0.4, py * 0.35, m);
  drawPart('03_hidung_mulut_telinga/bibir_tertutup.png', px * 0.4, py * 0.35, 1 - m);
  drawPart('03_hidung_mulut_telinga/kumis.png', px * 0.35, py * 0.3 + m * 1.5);

  const b = smoothstep(0.18, 0.82, blink);
  const ex = gazeX * 3 + px * 0.35, ey = gazeY * 2.5 + py * 0.35;
  drawPart('02_mata_dan_alis/mata_utuh_kiri.png', ex, ey, 1 - b);
  drawPart('02_mata_dan_alis/mata_utuh_kanan.png', ex, ey, 1 - b);
  drawPart('02_mata_dan_alis/mata_terpejam_kiri.png', px * 0.35, py * 0.35, b);
  drawPart('02_mata_dan_alis/mata_terpejam_kanan.png', px * 0.35, py * 0.35, b);

  drawPart('03_hidung_mulut_telinga/hidung.png', px, py * 0.75);
  drawPart('02_mata_dan_alis/alis_kiri.png', px * 0.25, py * 0.4 - gazeY * 0.8);
  drawPart('02_mata_dan_alis/alis_kanan.png', px * 0.25, py * 0.4 - gazeY * 0.8);
  drawPart('01_kepala_dan_rambut/wig_rambut_putih.png', -px * 0.15, -py * 0.1);
  drawPart('04_badan_dan_aksesoris/ikatan_tengah_pita.png', -px * 0.2, -py * 0.15);
  ctx.restore();

  // Jacket drawn last so its collar cleanly covers the neck cutout edge.
  drawPart('04_badan_dan_aksesoris/badan_jas_pink_kemeja.png', headX * 0.12, headY * 0.12 + breathe * 0.3);
  ctx.globalAlpha = 1;
  requestAnimationFrame(render);
}
if (params.get('debug') === '1') window.__rig = { target, controls, get neutral() { return neutral; }, get conf() { return track.conf; } };
requestAnimationFrame(render);
