const $ = id => document.getElementById(id);
const CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const KEY = 'nsl-samples';
const MAX_DIST = 1.5; // lower = stricter "not recognised"
let current = '', samples = [], landmarker, pending = 0, label = '', lastTime = -1, lastSample = 0;
try { samples = JSON.parse(localStorage.getItem(KEY)) || []; } catch {}

function store() {
  try { localStorage.setItem(KEY, JSON.stringify(samples)); }
  catch { $('status').textContent = 'Could not save. Export your samples now.'; }
  render();
}

function render() {
  fingerprint();
  const counts = {};
  samples.forEach(s => counts[s.label] = (counts[s.label] || 0) + 1);
  $('list').replaceChildren(...Object.entries(counts).map(([name, n]) => {
    const li = document.createElement('li'), b = document.createElement('button');
    li.textContent = `${name}: ${n} samples`;
    b.textContent = 'Delete';
    b.onclick = () => { if (confirm(`Delete ${name}?`)) { samples = samples.filter(s => s.label !== name); store(); } };
    li.append(b);
    return li;
  }));
}

// Wrist at origin, scaled by hand size; left hands mirrored to match right.
function features(points, side, w, h) {
  const flip = side === 'Left' ? -1 : 1, o = points[0];
  const v = points.map(p => [(p.x - o.x) * w * flip, (p.y - o.y) * h, (p.z - o.z) * w]);
  const size = Math.hypot(...v[9]) || 1;
  return v.flat().map(n => n / size);
}

// 5 nearest neighbours. Confidence = share of neighbours that agree and are close.
function predict(f) {
  const near = samples
    .map(s => ({ label: s.label, d: Math.hypot(...s.f.map((n, i) => n - f[i])) }))
    .sort((a, b) => a.d - b.d).slice(0, 5);
  const votes = {};
  near.filter(n => n.d < MAX_DIST).forEach(n => votes[n.label] = (votes[n.label] || 0) + 1 - n.d / MAX_DIST / 2);
  const best = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
  return best ? [best[0], Math.round(best[1] / 5 * 100)] : ['', 0];
}

function show(text, score) {
  const r = $('result');
  if (r.textContent !== text) { r.textContent = text; r.classList.remove('pop'); void r.offsetWidth; r.classList.add('pop'); }
  $('fill').style.width = score + '%'; $('fill').classList.toggle('hi', score >= 60);
  $('conf').textContent = `Confidence: ${score}%`;
}

function loop() {
  if (!$('video').srcObject) return;
  const video = $('video'), canvas = $('canvas');
  if (video.readyState >= 2 && video.currentTime !== lastTime) {
    lastTime = video.currentTime;
    const now = performance.now();
    const res = landmarker.detectForVideo(video, now);
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    const hand = res.landmarks[0];
    $('view').classList.toggle('live', !!hand);
    if (!hand) show('Show your hand', 0);
    else {
      ctx.fillStyle = '#4fd39b';
      hand.forEach(p => { ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, 6, 0, 7); ctx.fill(); });
      const f = features(hand, res.handednesses[0][0].categoryName, canvas.width, canvas.height);
      if (pending && now - lastSample > 100) {
        samples.push({ label, f }); lastSample = now; pending--;
        $('status').textContent = pending ? `Recording: ${pending} left` : 'Recorded.';
        $('recbar').value = 30 - pending;
        if (!pending) { store(); $('recbar').hidden = true; navigator.vibrate?.(150); }
      }
      const [name, score] = predict(f);
      show(score >= 60 ? name : 'Sign not recognised', score);
    }
  }
  requestAnimationFrame(loop);
}

$('start').onclick = async () => {
  $('start').disabled = true;
  $('status').textContent = 'Loading hand tracker…';
  try {
    const { FilesetResolver, HandLandmarker } = await import(`${CDN}/vision_bundle.mjs`);
    const files = await FilesetResolver.forVisionTasks(`${CDN}/wasm`);
    landmarker = await HandLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: MODEL }, runningMode: 'VIDEO', numHands: 1 });
    $('video').srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
    await $('video').play();
    $('status').textContent = 'Camera on.';
    $('record').disabled = false;
    loop();
  } catch (e) {
    $('status').textContent = `Could not start: ${e.message}. Check internet and camera permission.`;
    $('start').disabled = false;
  }
};

$('record').onclick = () => {
  label = $('label').value.trim();
  if (!label) { $('status').textContent = 'Type the sign’s meaning first.'; return; }
  $('status').textContent = 'Get ready…';
  setTimeout(() => { pending = 30; $('recbar').hidden = false; $('recbar').value = 0; $('status').textContent = 'Recording. Hold the sign.'; }, 3000);
};

$('save').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(samples)], { type: 'application/json' }));
  a.download = 'nsl-samples.json';
  a.click();
};

$('load').onchange = async e => {
  try {
    const data = JSON.parse(await e.target.files[0].text());
    if (!Array.isArray(data) || !data.every(s => typeof s.label === 'string' && s.f?.length === 63)) throw 0;
    samples = samples.concat(data); store();
  } catch { $('status').textContent = 'That is not a samples file.'; }
};

render();

function route() {
  const id = location.hash.slice(1) || 'home';
  document.querySelectorAll('#tabs a').forEach(a => a.hash === '#' + id ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  scrollTo(0, 0);
  document.querySelectorAll('section').forEach(s => s.classList.toggle('on', s.id === id));
  if (id !== 'sign') {
    $('recbar').hidden = true;
    $('video').srcObject?.getTracks().forEach(t => t.stop());
    $('video').srcObject = null;
    $('start').disabled = false; $('record').disabled = true; pending = 0;
  }
  if (id !== 'listen') rec?.stop();
  if (id !== 'talk') { tListening = false; trec?.stop(); }
  if (id !== 'speak') speechSynthesis.cancel();
}

const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
let rec, finalText = '';
$('mic').onclick = () => {
  if (rec) return rec.stop();
  if (!Speech) { $('captions').textContent = 'Captions are not supported in this browser. Use Chrome.'; return; }
  rec = new Speech();
  rec.lang = lang; rec.continuous = true; rec.interimResults = true;
  rec.onresult = e => {
    let interim = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) finalText += r[0].transcript + ' '; else interim += r[0].transcript;
    }
    $('captions').textContent = finalText + interim;
  };
  rec.onerror = e => $('captions').textContent = `${finalText} (Captions stopped: ${e.error})`;
  rec.onend = () => { rec = null; $('mic').textContent = 'Start listening'; $('lstatus').hidden = true; };
  rec.start(); $('mic').textContent = 'Stop listening'; $('lstatus').hidden = false;
};
$('clear').onclick = () => { finalText = ''; $('captions').textContent = ''; };
$('say').onclick = () => {
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance($('text').value);
  voiceLang(u);
  u.onstart = () => $('say').classList.add('busy');
  u.onend = u.onerror = () => $('say').classList.remove('busy');
  speechSynthesis.speak(u);
};
$('hush').onclick = () => speechSynthesis.cancel();
addEventListener('hashchange', route);
route();

// SHA-256 of the samples; sorted so that their order does not matter.
async function fingerprint() {
  const text = JSON.stringify(samples.map(s => JSON.stringify([s.label, s.f])).sort());
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  current = samples.length ? [...new Uint8Array(hash)].map(b => b.toString(16).padStart(2, '0')).join('') : '';
  $('print').textContent = current || 'No samples yet';
  $('copy').disabled = !current;
  check();
}
function check() {
  const want = $('expected').value.trim().toLowerCase();
  $('match').textContent = !want ? '' : want === current ? '✅ Match: same samples' : '❌ No match';
}
$('expected').oninput = check;
$('copy').onclick = async () => {
  try { await navigator.clipboard.writeText(current); $('copy').textContent = 'Copied'; }
  catch { $('copy').textContent = 'Press and hold the code to copy'; }
};

document.querySelectorAll('.chip').forEach(b => b.onclick = () => { $('text').value = b.textContent; $('say').click(); });
let size = 1;
try { size = Number(localStorage.getItem('hm-size')) || 1; } catch {}
const applySize = () => document.documentElement.style.setProperty('--fs', size);
document.querySelectorAll('.sizer button').forEach(b => b.onclick = () => {
  size = Math.min(1.6, Math.max(0.8, size + Number(b.dataset.d) * 0.2));
  applySize();
  try { localStorage.setItem('hm-size', size); } catch {}
});
applySize();

// My phrases: saved on this phone only.
let mine = [];
try { mine = JSON.parse(localStorage.getItem('hm-phrases')) || []; } catch {}
if (!Array.isArray(mine)) mine = [];
function renderMine() {
  $('mine').replaceChildren(...mine.map((p, i) => {
    const li = document.createElement('li'), go = document.createElement('button'), del = document.createElement('button');
    go.className = 'phr'; go.textContent = p; go.onclick = () => { $('text').value = p; $('say').click(); };
    del.textContent = 'Delete'; del.setAttribute('aria-label', `Delete phrase: ${p}`);
    del.onclick = () => { mine.splice(i, 1); saveMine(); };
    li.append(go, del);
    return li;
  }));
}
function saveMine() {
  try { localStorage.setItem('hm-phrases', JSON.stringify(mine)); } catch {}
  renderMine();
}
$('savep').onclick = () => {
  const t = $('text').value.trim().slice(0, 200);
  if (t && !mine.includes(t) && mine.length < 30) { mine.unshift(t); saveMine(); }
};
let lock;
$('show').onclick = async () => {
  const t = $('text').value.trim();
  if (!t) return;
  $('bigtext').textContent = t; $('big').hidden = false; $('big').focus();
  try { lock = await navigator.wakeLock?.request('screen'); } catch {}
};
function closeBig() { $('big').hidden = true; lock?.release?.(); lock = null; }
$('big').onclick = closeBig;
addEventListener('keydown', e => { if (e.key === 'Escape') closeBig(); });
addEventListener('hashchange', closeBig);
renderMine();

// Conversation mode. Messages stay on screen only and are not saved.
var tListening = false, trec = null;
function bubble(who, text) {
  const d = document.createElement('div'), s = document.createElement('small');
  d.className = `msg ${who}`; s.textContent = who === 'heard' ? 'Heard' : 'You';
  d.append(s, text); $('log').append(d);
  while ($('log').children.length > 50) $('log').firstChild.remove();
  $('log').scrollTop = $('log').scrollHeight;
}
function startTalk() {
  if (trec) return;
  if (!Speech) { $('tnote').textContent = 'Speech recognition is not supported in this browser. Use Chrome.'; tListening = false; return; }
  trec = new Speech();
  trec.lang = lang; trec.continuous = true; trec.interimResults = true;
  trec.onresult = e => {
    let interim = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) { const t = r[0].transcript.trim(); if (t) bubble('heard', t); } else interim += r[0].transcript;
    }
    $('tlive').textContent = interim || 'Listening';
  };
  trec.onerror = e => {
    if (e.error === 'no-speech' || e.error === 'aborted') return;
    tListening = false; $('tnote').textContent = `Listening stopped: ${e.error}`;
  };
  trec.onend = () => {
    trec = null; $('tlive').hidden = true;
    $('tmic').textContent = tListening ? 'Stop listening' : 'Start listening';
    if (tListening) startTalk();
  };
  try { trec.start(); $('tmic').textContent = 'Stop listening'; $('tlive').hidden = false; $('tlive').textContent = 'Listening'; }
  catch { trec = null; tListening = false; }
}
$('tmic').onclick = () => {
  if (tListening) { tListening = false; trec?.stop(); return; }
  tListening = true; $('tnote').textContent = ''; startTalk();
};
function sendReply(text) {
  text = text.trim().slice(0, 300);
  if (!text) return;
  bubble('typed', text);
  if (!$('tspeak').checked) return;
  const was = tListening;
  if (was) { tListening = false; trec?.stop(); }
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  voiceLang(u);
  u.onend = u.onerror = () => { if (was && location.hash === '#talk') { tListening = true; startTalk(); } };
  speechSynthesis.speak(u);
}
$('tsend').onclick = () => { sendReply($('tin').value); $('tin').value = ''; $('tin').focus(); };
$('tin').onkeydown = e => { if (e.key === 'Enter') $('tsend').click(); };
document.querySelectorAll('.qk').forEach(b => b.onclick = () => sendReply(b.textContent));
$('tclear').onclick = () => { $('log').replaceChildren(); $('tnote').textContent = ''; };

// Language: a voice or recogniser may not exist on every phone, so this is experimental.
var lang = 'en-NG';
try { lang = localStorage.getItem('hm-lang') || 'en-NG'; } catch {}
function voiceLang(u) {
  const has = speechSynthesis.getVoices().some(v => v.lang.replace('_', '-').startsWith(lang.slice(0, 2)));
  if (has) u.lang = lang;
}
document.querySelectorAll('.lang').forEach(s => {
  s.value = lang;
  s.onchange = () => {
    lang = s.value;
    document.querySelectorAll('.lang').forEach(o => o.value = lang);
    try { localStorage.setItem('hm-lang', lang); } catch {}
    rec?.stop(); tListening = false; trec?.stop();
  };
});
// Offline mode
const net = () => { $('net').hidden = navigator.onLine; };
addEventListener('online', net); addEventListener('offline', net); net();
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
