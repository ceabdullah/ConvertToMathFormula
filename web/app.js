/* Convert to Math Formula — camera + motion capture front end.
 *
 * No dependencies and no CDN: the page has to work on a phone over a LAN
 * address with no internet route, and the API key lives only on the server.
 */
'use strict';

const $ = (id) => document.getElementById(id);

const MAX_EDGE = 1280;      // longest image edge sent upstream
const JPEG_QUALITY = 0.85;

const state = {
  stream: null,
  facing: 'environment',
  videoFile: null,
  recording: false,
  samples: [],
  motionHandler: null,
  lastFit: null,
};

/* ------------------------------------------------------------------ utils */

let toastTimer = null;
function toast(message, isError = false) {
  const el = $('toast');
  el.textContent = message;
  el.classList.toggle('is-error', isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 6000 : 3000);
}

async function postJSON(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(`Server returned ${response.status} with a non-JSON body.`);
  }
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
  return data;
}

function setBusy(on) {
  document.querySelectorAll('.panel.is-active .btn').forEach((b) => {
    b.classList.toggle('is-busy', on);
  });
}

/* ----------------------------------------------------------------- health */

async function checkHealth() {
  const pill = $('status');
  try {
    const response = await fetch('/api/health');
    const data = await response.json();
    if (data.vision_ready) {
      pill.textContent = data.self_hosted ? 'local NIM' : 'ready';
      pill.className = 'pill pill-ok';
    } else {
      pill.textContent = 'no API key';
      pill.className = 'pill pill-warn';
      pill.title = 'Camera conversion needs NVIDIA_API_KEY. Motion fitting works offline.';
    }
  } catch {
    pill.textContent = 'server offline';
    pill.className = 'pill pill-error';
  }

  if (!window.isSecureContext) {
    toast('Not a secure context — the camera and motion sensors will be blocked. Use https or localhost.', true);
  }
}

/* ------------------------------------------------------------------- tabs */

document.querySelectorAll('.tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => {
      t.classList.remove('is-active');
      t.setAttribute('aria-selected', 'false');
    });
    document.querySelectorAll('.panel').forEach((p) => p.classList.remove('is-active'));
    tab.classList.add('is-active');
    tab.setAttribute('aria-selected', 'true');
    $(tab.dataset.panel).classList.add('is-active');
  });
});

/* ----------------------------------------------------------------- camera */

async function startCamera() {
  stopCamera();
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facing, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
  } catch (error) {
    const hint = error.name === 'NotAllowedError'
      ? 'Camera permission denied.'
      : error.name === 'NotFoundError'
        ? 'No camera found on this device.'
        : `Camera error: ${error.message}`;
    toast(hint, true);
    return;
  }
  const video = $('preview');
  video.srcObject = state.stream;
  await video.play().catch(() => {});
  $('camera-placeholder').hidden = true;
  $('btn-capture').disabled = false;
  $('btn-flip').disabled = false;
  $('btn-camera').textContent = 'Stop camera';
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  const video = $('preview');
  video.srcObject = null;
  $('camera-placeholder').hidden = false;
  $('btn-capture').disabled = true;
  $('btn-flip').disabled = true;
  $('btn-camera').textContent = 'Start camera';
}

$('btn-camera').addEventListener('click', () => {
  if (state.stream) stopCamera(); else startCamera();
});

$('btn-flip').addEventListener('click', () => {
  state.facing = state.facing === 'environment' ? 'user' : 'environment';
  startCamera();
});

/** Draw a video/image source to canvas, capped at MAX_EDGE, as a JPEG data URI. */
function frameToDataURL(source, width, height) {
  const scale = Math.min(1, MAX_EDGE / Math.max(width, height));
  const canvas = $('grab');
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  canvas.getContext('2d').drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', JPEG_QUALITY);
}

async function convertImage(dataURL) {
  setBusy(true);
  toast('Reading the equation…');
  try {
    const data = await postJSON('/api/convert/image', {
      image: dataURL,
      format: $('format').value,
      note: $('note').value.trim() || null,
    });
    showFormula(data.formula, [], data.raw);
    toast('Done');
  } catch (error) {
    toast(error.message, true);
  } finally {
    setBusy(false);
  }
}

$('btn-capture').addEventListener('click', () => {
  const video = $('preview');
  if (!video.videoWidth) return toast('Camera is still warming up.', true);
  convertImage(frameToDataURL(video, video.videoWidth, video.videoHeight));
});

/* ------------------------------------------------------- file / video pick */

$('file').addEventListener('change', async (event) => {
  const file = event.target.files[0];
  if (!file) return;

  if (file.type.startsWith('video/')) {
    setupVideoFile(file);
    return;
  }

  const bitmap = await createImageBitmap(file).catch(() => null);
  if (!bitmap) return toast('Could not read that image.', true);
  $('video-scrub').hidden = true;
  convertImage(frameToDataURL(bitmap, bitmap.width, bitmap.height));
});

function setupVideoFile(file) {
  stopCamera();
  const video = $('preview');
  if (state.videoFile) URL.revokeObjectURL(state.videoFile);
  state.videoFile = URL.createObjectURL(file);
  video.srcObject = null;
  video.src = state.videoFile;
  video.muted = true;
  video.playsInline = true;

  video.addEventListener('loadedmetadata', () => {
    $('camera-placeholder').hidden = true;
    $('video-scrub').hidden = false;
    const scrub = $('scrub');
    scrub.max = Math.max(video.duration || 0, 0.1);
    scrub.step = 0.05;
    scrub.value = 0;
    $('scrub-time').textContent = '0.0';
    video.currentTime = 0;
    toast('Scrub to the frame you want, then convert.');
  }, { once: true });
}

$('scrub').addEventListener('input', (event) => {
  const video = $('preview');
  const time = Number(event.target.value);
  $('scrub-time').textContent = time.toFixed(1);
  if (Number.isFinite(video.duration)) video.currentTime = time;
});

$('btn-scrub-convert').addEventListener('click', () => {
  const video = $('preview');
  if (!video.videoWidth) return toast('Frame not ready yet.', true);
  convertImage(frameToDataURL(video, video.videoWidth, video.videoHeight));
});

/* ----------------------------------------------------------------- motion */

$('duration').addEventListener('input', (e) => { $('dur-out').textContent = e.target.value; });

/** iOS 13+ gates motion behind an explicit, gesture-triggered grant. */
async function ensureMotionPermission() {
  const needsGrant = typeof DeviceMotionEvent !== 'undefined'
    && typeof DeviceMotionEvent.requestPermission === 'function';
  if (!needsGrant) return true;
  try {
    return (await DeviceMotionEvent.requestPermission()) === 'granted';
  } catch {
    return false;
  }
}

/** Normalise the various event shapes to {x, y, z}. */
function readSensor(event, sensor) {
  if (sensor === 'orientation') {
    return { x: event.beta, y: event.gamma, z: event.alpha };
  }
  if (sensor === 'rotationRate') {
    const r = event.rotationRate;
    return r ? { x: r.beta, y: r.gamma, z: r.alpha } : null;
  }
  const a = event[sensor];
  return a ? { x: a.x, y: a.y, z: a.z } : null;
}

async function startRecording() {
  if (!window.isSecureContext) {
    return toast('Motion sensors need https or localhost.', true);
  }
  if (!(await ensureMotionPermission())) {
    return toast('Motion permission denied. On iOS, allow "Motion & Orientation".', true);
  }

  const sensor = $('sensor').value;
  const eventName = sensor === 'orientation' ? 'deviceorientation' : 'devicemotion';
  const seconds = Number($('duration').value);

  state.samples = [];
  state.recording = true;
  const started = performance.now();
  const button = $('btn-record');
  button.classList.add('is-recording');

  let sawEvent = false;
  state.motionHandler = (event) => {
    const reading = readSensor(event, sensor);
    if (!reading || reading.x === null || reading.x === undefined) return;
    sawEvent = true;
    state.samples.push({
      t: performance.now() - started,
      x: Number(reading.x) || 0,
      y: Number(reading.y) || 0,
      z: Number(reading.z) || 0,
    });
  };
  window.addEventListener(eventName, state.motionHandler);

  const tick = setInterval(() => {
    const elapsed = (performance.now() - started) / 1000;
    button.textContent = `Recording… ${Math.max(0, seconds - elapsed).toFixed(1)}s`;
    updateLiveReadout();
    drawLiveChart();
    if (elapsed >= seconds) {
      clearInterval(tick);
      stopRecording(sawEvent);
    }
  }, 100);
}

function stopRecording(sawEvent) {
  state.recording = false;
  window.removeEventListener('devicemotion', state.motionHandler);
  window.removeEventListener('deviceorientation', state.motionHandler);
  const button = $('btn-record');
  button.classList.remove('is-recording');
  button.textContent = 'Start recording';

  if (!sawEvent || state.samples.length < 4) {
    return toast('No sensor data arrived. A desktop browser usually has no motion sensors — try a phone.', true);
  }
  fitSamples();
}

$('btn-record').addEventListener('click', () => {
  if (state.recording) stopRecording(true); else startRecording();
});

function updateLiveReadout() {
  const last = state.samples[state.samples.length - 1];
  if (last) {
    $('live-x').textContent = last.x.toFixed(2);
    $('live-y').textContent = last.y.toFixed(2);
    $('live-z').textContent = last.z.toFixed(2);
  }
  $('live-n').textContent = String(state.samples.length);
}

async function fitSamples() {
  setBusy(true);
  toast(`Fitting ${state.samples.length} samples…`);
  try {
    const data = await postJSON('/api/convert/sensor', {
      samples: state.samples,
      channel: $('channel').value,
    });
    state.lastFit = data.fit;
    const alts = data.fit.candidates.filter((c) => c.model !== data.fit.best.model);
    showFormula(data.fit.best.latex, alts, null, data.fit);
    drawFitChart(data.fit);
    toast(`Best fit: ${data.fit.best.model} (R² ${data.fit.best.r_squared.toFixed(4)})`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    setBusy(false);
  }
}

/* ------------------------------------------------------------------ charts */

function channelValue(sample) {
  const channel = $('channel').value;
  if (channel === 'magnitude') return Math.hypot(sample.x, sample.y, sample.z);
  return sample[channel];
}

function plotFrame(canvas, values) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = Number(canvas.getAttribute('height'));
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = (max - min) || 1;
  const pad = 12;
  const toY = (v) => height - pad - ((v - min) / span) * (height - 2 * pad);
  return { ctx, width, height, pad, toY, min, max };
}

function drawLiveChart() {
  const canvas = $('live-chart');
  const recent = state.samples.slice(-400);
  if (recent.length < 2) return;
  const values = recent.map(channelValue);
  const { ctx, width, pad, toY } = plotFrame(canvas, values);

  ctx.strokeStyle = '#76b900';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  values.forEach((v, i) => {
    const x = pad + (i / (values.length - 1)) * (width - 2 * pad);
    i ? ctx.lineTo(x, toY(v)) : ctx.moveTo(x, toY(v));
  });
  ctx.stroke();
}

/** Evaluate a fitted model at time t, mirroring mathformula/sensors.py. */
function evaluateModel(model, p, t) {
  switch (model) {
    case 'constant':    return p.c;
    case 'linear':      return p.c0 * t + p.c1;
    case 'quadratic':   return p.c0 * t * t + p.c1 * t + p.c2;
    case 'exponential': return p.A * Math.exp(p.k * t) + p.C;
    case 'sinusoid':
      return p.amplitude * Math.sin(2 * Math.PI * p.frequency_hz * t + p.phase_rad) + p.offset;
    default: return NaN;
  }
}

function drawFitChart(fit) {
  const canvas = $('fit-chart');
  canvas.hidden = false;

  const t0 = state.samples[0].t;
  const points = state.samples.map((s) => ({ t: (s.t - t0) / 1000, v: channelValue(s) }));
  const curve = points.map((pt) => evaluateModel(fit.best.model, fit.best.params, pt.t));

  const all = points.map((p) => p.v).concat(curve.filter(Number.isFinite));
  const { ctx, width, pad, toY } = plotFrame(canvas, all);
  const duration = points[points.length - 1].t || 1;
  const toX = (t) => pad + (t / duration) * (width - 2 * pad);

  // measured signal
  ctx.strokeStyle = '#4a5a5e';
  ctx.lineWidth = 1;
  ctx.beginPath();
  points.forEach((pt, i) => (i ? ctx.lineTo(toX(pt.t), toY(pt.v)) : ctx.moveTo(toX(pt.t), toY(pt.v))));
  ctx.stroke();

  // fitted formula
  ctx.strokeStyle = '#76b900';
  ctx.lineWidth = 2;
  ctx.beginPath();
  let started = false;
  points.forEach((pt, i) => {
    const y = curve[i];
    if (!Number.isFinite(y)) return;
    started ? ctx.lineTo(toX(pt.t), toY(y)) : ctx.moveTo(toX(pt.t), toY(y));
    started = true;
  });
  ctx.stroke();

  ctx.fillStyle = '#8c9ea1';
  ctx.font = '11px -apple-system, sans-serif';
  ctx.fillText('grey: measured   green: fitted formula', pad, 14);
}

/* ----------------------------------------------------------------- result */

function showFormula(formula, alternatives = [], raw = null, fit = null) {
  $('result').hidden = false;
  $('formula').textContent = formula;

  const stats = $('stats');
  stats.innerHTML = '';
  if (fit) {
    const chip = (text) => {
      const span = document.createElement('span');
      span.textContent = text;
      stats.appendChild(span);
    };
    chip(`model ${fit.best.model}`);
    chip(`R² ${fit.best.r_squared.toFixed(5)}`);
    chip(`RMSE ${fit.best.rmse.toFixed(4)}`);
    chip(`${fit.sample_count} samples`);
    chip(`${fit.duration.toFixed(2)}s`);
    if (fit.best.params.frequency_hz) {
      chip(`${fit.best.params.frequency_hz.toFixed(3)} Hz`);
    }
  }

  const altWrap = $('alt-wrap');
  const altBox = $('alts');
  altBox.innerHTML = '';
  if (alternatives.length) {
    altWrap.hidden = false;
    alternatives.forEach((c) => {
      const div = document.createElement('div');
      div.textContent = `R²=${c.r_squared.toFixed(4)}  ${c.latex}`;
      altBox.appendChild(div);
    });
  } else {
    altWrap.hidden = true;
  }

  const rawWrap = $('raw-wrap');
  if (raw && raw.trim() !== formula.trim()) {
    rawWrap.hidden = false;
    $('raw').textContent = raw;
  } else {
    rawWrap.hidden = true;
  }

  if (!fit) $('fit-chart').hidden = true;
  $('result').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

$('btn-copy').addEventListener('click', async () => {
  const text = $('formula').textContent;
  try {
    await navigator.clipboard.writeText(text);
    toast('Copied');
  } catch {
    // Clipboard API needs a secure context; fall back to a selection.
    const range = document.createRange();
    range.selectNodeContents($('formula'));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    toast('Select and copy manually');
  }
});

window.addEventListener('beforeunload', stopCamera);
checkHealth();
