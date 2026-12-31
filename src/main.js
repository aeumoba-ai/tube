import { FilesetResolver, FaceLandmarker } from '@mediapipe/tasks-vision';

const params = new URLSearchParams(location.search);
const obs = params.get('obs') === '1';
const mirror = params.get('mirror') !== '0';
const dir = mirror ? -1 : 1;

if (obs) document.body.classList.add('obs');

const canvas = document.getElementById('stage');
const ctx = canvas.getContext('2d');
const video = document.getElementById('cam');
const statusEl = document.getElementById('status');
const startBtn = document.getElementById('start');
const status = (t) => { statusEl.textContent = t; };

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

// Neutral state + manual sliders (also a fallback when no face is detected).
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
const sliders = {};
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
  sliders[key] = { input, val };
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

let layout, images;
try {
  layout = await (await fetch('./layout.json')).json();
  images = Object.fromEntries(await Promise.all(
    layout.order.map(async (k) => [k, await loadImage('./parts/' + k.split('/').pop())])
  ));
} catch (err) {
  status('Aset gagal dimuat: ' + err.message);
  throw err;
}

let landmarker = null;
async function initTracker() {
  const vision = await FilesetResolver.forVisionTasks('./wasm');
  const baseOptions = { modelAssetPath: './models/face_landmarker.task', delegate: 'GPU' };
  try {
    landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions, runningMode: 'VIDEO', numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
    });
  } catch {
    baseOptions.delegate = 'CPU';
    landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions, runningMode: 'VIDEO', numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
    });
  }
}

function poseFromMatrix(m) {
  // Column-major 4x4 facial transformation matrix -> yaw, pitch, roll
  const r00 = m[0], r10 = m[1], r20 = m[2];
  const r01 = m[4], r21 = m[6], r22 = m[10];
  return {
    yaw: Math.atan2(-r20, Math.hypot(r21, r22)),
    pitch: Math.atan2(r21, r22),
    roll: Math.atan2(r10, r00),
  };
}

function readGaze(lm) {
  const avg = (i, count = 5) => {
    let x = 0, y = 0;
    for (let j = 0; j < count; j++) { x += lm[i + j].x; y += lm[i + j].y; }
    return { x: x / count, y: y / count };
  };
  const ratio = (iris, outer, inner) => (iris.x - outer.x) / (inner.x - outer.x) - 0.5;
  const vRatio = (iris, top, bottom) => (iris.y - top.y) / (bottom.y - top.y) - 0.5;
  const irisL = avg(468), irisR = avg(473);
  const gx = (ratio(irisL, lm[33], lm[133]) - ratio(irisR, lm[263], lm[362])) / 2;
  const gy = (vRatio(irisL, lm[159], lm[145]) + vRatio(irisR, lm[386], lm[374])) / 2;
  return { x: clamp(-gx * 3.5 * dir, -1, 1), y: clamp(gy * 3.5, -1, 1) };
}

function track() {
  if (!landmarker || video.readyState < 2 || video.currentTime === track.lastTime) return;
  track.lastTime = video.currentTime;
  let res;
  try { res = landmarker.detectForVideo(video, performance.now()); } catch { return; }
  if (!res.faceLandmarks?.length) return;

  manualActive = false;
  const lm = res.faceLandmarks[0];
  const box = res.faceBoundingBoxes?.[0];
  const cx = (Math.min(...lm.map(p => p.x)) + Math.max(...lm.map(p => p.x))) / 2;
  const cy = (Math.min(...lm.map(p => p.y)) + Math.max(...lm.map(p => p.y))) / 2;
  const pose = res.facialTransformationMatrixes?.[0]
    ? poseFromMatrix(res.facialTransformationMatrixes[0].data) : { yaw: 0, pitch: 0, roll: 0 };
  const bs = Object.fromEntries(res.faceBlendshapes?.[0]?.categories.map(c => [c.categoryName, c.score]) ?? []);
  const gaze = readGaze(lm);

  target.tx = clamp((0.5 - cx) * 3 * dir, -1, 1);
  target.ty = clamp((cy - 0.5) * 3, -1, 1);
  target.yaw = clamp(pose.yaw * 2.8 * dir, -1, 1);
  target.pitch = clamp(pose.pitch * 3, -1, 1);
  target.roll = clamp(pose.roll * 2.2 * -dir, -1, 1);
  target.gazeX = gaze.x;
  target.gazeY = gaze.y;
  target.blink = clamp(Math.max(bs.eyeBlinkLeft ?? 0, bs.eyeBlinkRight ?? 0) * 1.2, 0, 1);
  target.mouth = clamp((bs.jawOpen ?? 0) * 2.2, 0, 1);
  track.scale = box ? clamp(box.width * 1.8, 0.9, 1.1) : 1;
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

function drawPart(name, dx = 0, dy = 0, alpha = 1, scale = 1) {
  if (alpha <= 0.01) return;
  const p = layout.parts[name], img = images[name];
  ctx.globalAlpha = alpha;
  ctx.drawImage(img, p.x + dx, p.y + dy, img.width * p.scale * scale, img.height * p.scale * scale);
}

function render() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = innerWidth, h = innerHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  track();
  const src = manualActive ? manual : target;
  for (const k of Object.keys(controls)) controls[k] = lerp(controls[k], src[k], 0.3);
  if (manualActive) status('Mode manual (slider)');
  else if (landmarker && !obs) status('Kamera aktif — lacak kepala, bola mata, kedip, mulut');

  const { tx, ty, yaw, pitch, roll, gazeX, gazeY, blink, mouth } = controls;
  const px = yaw * 46, py = pitch * 26; // parallax amplitude in rig pixels
  const headX = tx * 80, headY = ty * 60;
  const [pivotX, pivotY] = layout.pivot;

  // Fit 1024x1024 rig to viewport.
  const fit = Math.min(w, h) / layout.size;
  ctx.translate((w - layout.size * fit) / 2, (h - layout.size * fit) / 2);
  ctx.scale(fit, fit);

  // Neck follows head gently, body even less (keeps collar aligned).
  drawPart('01_kepala_dan_rambut/leher_dan_dagu.png', headX * 0.3, headY * 0.3, 1, track.scale);

  ctx.save();
  ctx.translate(pivotX + headX, pivotY + headY);
  ctx.rotate(roll * 0.28);
  ctx.scale(track.scale, track.scale);
  ctx.translate(-pivotX, -pivotY);

  drawPart('04_badan_dan_aksesoris/pita_pink_besar.png', -px * 0.35, -py * 0.25);
  drawPart('03_hidung_mulut_telinga/telinga_kanan_foto.png', -px * 0.15, -py * 0.1);
  drawPart('01_kepala_dan_rambut/kepala_wajah_dasar.png');

  // Mouth: crossfade closed lips to open mouth.
  const m = smoothstep(0.15, 0.85, mouth);
  drawPart('03_hidung_mulut_telinga/mulut_terbuka.png', px * 0.5, py * 0.35, m);
  drawPart('03_hidung_mulut_telinga/bibir_tertutup.png', px * 0.5, py * 0.35, 1 - m);
  drawPart('03_hidung_mulut_telinga/kumis.png', px * 0.45, py * 0.3 + m * 2);

  // Eyes: iris/gaze moves the eye cutout; blink crossfades to closed-eye line.
  const b = smoothstep(0.2, 0.8, blink);
  const ex = gazeX * 6 + px * 0.4, ey = gazeY * 4 + py * 0.35;
  drawPart('02_mata_dan_alis/mata_utuh_kiri.png', ex, ey, 1 - b);
  drawPart('02_mata_dan_alis/mata_utuh_kanan.png', ex, ey, 1 - b);
  drawPart('02_mata_dan_alis/mata_terpejam_kiri.png', px * 0.4, py * 0.35, b);
  drawPart('02_mata_dan_alis/mata_terpejam_kanan.png', px * 0.4, py * 0.35, b);

  drawPart('03_hidung_mulut_telinga/hidung.png', px * 1.0, py * 0.55);
  drawPart('02_mata_dan_alis/alis_kiri.png', px * 0.3, py * 0.45 - gazeY * 1.5);
  drawPart('02_mata_dan_alis/alis_kanan.png', px * 0.3, py * 0.45 - gazeY * 1.5);
  drawPart('01_kepala_dan_rambut/wig_rambut_putih.png', -px * 0.25, -py * 0.2);
  drawPart('04_badan_dan_aksesoris/ikatan_tengah_pita.png', -px * 0.4, -py * 0.3);
  ctx.restore();

  drawPart('04_badan_dan_aksesoris/badan_jas_pink_kemeja.png', headX * 0.15, headY * 0.15);
  ctx.globalAlpha = 1;
  requestAnimationFrame(render);
}
requestAnimationFrame(render);
