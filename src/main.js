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
function fadeNeckCorners(img) {
  const c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  g.globalCompositeOperation = 'destination-in';
  const grad = g.createLinearGradient(0, img.height * 0.72, 0, img.height * 0.92);
  grad.addColorStop(0, 'rgba(0,0,0,1)');
  grad.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, img.width, img.height);
  return c;
}

let layout, images;
try {
  layout = await (await fetch('./layout.json')).json();
  images = Object.fromEntries(await Promise.all(
    layout.order.filter((k) => k !== '01_kepala_dan_rambut/leher_dan_dagu.png').map(async (k) => [
      k, await loadImage('./parts/' + k.split('/').pop()).then((img) => {
        const soft = feather(img, k === '04_badan_dan_aksesoris/badan_jas_pink_kemeja.png' ? 1.5 : 2.5);
        return k === '01_kepala_dan_rambut/kepala_wajah_dasar.png' ? fadeNeckCorners(soft) : soft;
      })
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

function faceFeatures(lm) {
  const pt = (i) => lm[Math.min(i, lm.length - 1)];
  const avg = (i) => {
    let x = 0, y = 0, n = 0;
    for (let j = i; j < Math.min(i + 5, lm.length); j++) { x += lm[j].x; y += lm[j].y; n++; }
    return { x: x / n, y: y / n };
  };
  const cx = (Math.min(...lm.map(p => p.x)) + Math.max(...lm.map(p => p.x))) / 2;
  const cy = (Math.min(...lm.map(p => p.y)) + Math.max(...lm.map(p => p.y))) / 2;
  const eyeY = (pt(33).y + pt(263).y) / 2;
  const faceW = Math.max(0.001, Math.hypot(pt(234).x - pt(454).x, pt(234).y - pt(454).y));
  const faceH = Math.max(0.001, Math.hypot(pt(10).x - pt(152).x, pt(10).y - pt(152).y));
  const irisL = lm.length > 472 ? avg(468) : { x: (pt(33).x + pt(133).x) / 2, y: (pt(159).y + pt(145).y) / 2 };
  const irisR = lm.length > 477 ? avg(473) : { x: (pt(263).x + pt(362).x) / 2, y: (pt(386).y + pt(374).y) / 2 };
  return {
    cx, cy, faceW,
    no: (pt(1).x - (pt(234).x + pt(454).x) / 2) / faceW,
    ny: (pt(1).y - eyeY) / faceH,
    dy: (pt(263).y - pt(33).y) / faceW,
    gx: ((irisL.x - pt(33).x) / (pt(133).x - pt(33).x) - (irisR.x - pt(263).x) / (pt(362).x - pt(263).x)) / 2,
    gy: ((irisL.y - pt(159).y) / (pt(145).y - pt(159).y) + (irisR.y - pt(386).y) / (pt(374).y - pt(386).y)) / 2,
  };
}

let neutral = null;
const calib = { sum: null, n: 0, skip: 0 };
function calibrate(f) {
  if (calib.skip++ < 5) return; // tracker needs a few frames to settle
  if (!calib.sum) calib.sum = { ...f };
  else for (const k of Object.keys(f)) calib.sum[k] += f[k];
  if (++calib.n >= 10) {
    neutral = Object.fromEntries(Object.keys(calib.sum).map(k => [k, calib.sum[k] / calib.n]));
  }
}

let faceSeen = false;
function track() {
  if (!landmarker || video.readyState < 2 || video.currentTime === track.lastTime) return;
  track.lastTime = video.currentTime;
  let res;
  try { res = landmarker.detectForVideo(video, performance.now()); } catch { return; }
  if (!res.faceLandmarks?.length) { faceSeen = false; return; }
  faceSeen = true;
  manualActive = false;

  const lm = res.faceLandmarks[0];
  const f = faceFeatures(lm);
  if (!neutral) calibrate(f);
  const n = neutral ?? f;
  const bs = Object.fromEntries(res.faceBlendshapes?.[0]?.categories.map(c => [c.categoryName, c.score]) ?? []);

  target.tx = clamp(flip * (f.cx - n.cx) * 3.2, -1, 1);
  target.ty = clamp((f.cy - n.cy) * 3.2, -1, 1);
  target.yaw = clamp(flip * (f.no - n.no) * 9, -1, 1);
  target.pitch = clamp((f.ny - n.ny) * 8, -1, 1);
  target.roll = clamp(flip * (f.dy - n.dy) * 9, -1, 1);
  target.gazeX = clamp(flip * (f.gx - n.gx) * 3.5, -1, 1);
  target.gazeY = clamp((f.gy - n.gy) * 3.5, -1, 1);
  target.blink = clamp(Math.max(bs.eyeBlinkLeft ?? 0, bs.eyeBlinkRight ?? 0) * 1.2, 0, 1);
  target.mouth = clamp((bs.jawOpen ?? 0) * 2.2, 0, 1);
  track.scale = clamp(f.faceW / n.faceW, 0.92, 1.08);
}
track.lastTime = -1;
track.scale = 1;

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

  track();
  // Subtle idle blink when no face is detected, so the rig still feels alive.
  if (landmarker && faceSeen) nextIdleBlink = now + 3000 + Math.random() * 3000;
  else if (landmarker && !faceSeen && now > nextIdleBlink) { idleBlinkUntil = now + 130; nextIdleBlink = now + 3000 + Math.random() * 3000; }
  if (!manualActive && now < idleBlinkUntil) target.blink = 1;

  const src = manualActive ? manual : target;
  for (const k of Object.keys(controls)) {
    const tau = k === 'gazeX' || k === 'gazeY' ? 0.05 : k === 'blink' ? (src[k] > controls[k] ? 0.025 : 0.07) : 0.12;
    controls[k] = follow(controls[k], src[k], tau, dt);
  }
  if (manualActive) status('Mode manual (slider)');
  else if (landmarker && !obs) status(faceSeen ? 'Kamera aktif — lacak kepala, bola mata, kedip, mulut' : 'Wajah tidak terdeteksi');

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
  ctx.scale(track.scale * (1 - Math.abs(yaw) * 0.025), track.scale * (1 - Math.abs(pitch) * 0.015));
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
requestAnimationFrame(render);
