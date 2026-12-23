"""Record or upload your own positives (people saying the phrase) and negatives (everyday audio) in the notebook.

    from pryonww.collect import Collector
    Collector('work/user', phrase='hey nova')      # shows the widget

Works in Colab, JupyterLab / Notebook 7 and VS Code (built on anywidget).  Audio is converted to 16 kHz mono WAV in
the browser, so any format the browser can decode can be uploaded.  Files land in <root>/positive and <root>/negative;
you can also copy wav files there by hand.  Positive recordings longer than a few seconds (several repetitions in one
take) are split on the pauses; long negative recordings are cut into pieces at training time.
"""
import os, time, wave
import numpy as np

try:
    import anywidget, traitlets
except ImportError as e:  # pragma: no cover
    raise ImportError('pip install anywidget') from e

SR = 16000
KINDS = ('positive', 'negative')


def _enable_colab():
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except Exception:
        pass


def _read_wav(path):
    with wave.open(path) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768
        return x, w.getframerate()


def _write_wav(path, x):
    tmp = path + '.part'
    with wave.open(tmp, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(np.clip(x * 32768, -32768, 32767).astype('<i2').tobytes())
    os.replace(tmp, path)


def split_utterances(x, min_pause=0.35, min_len=0.25, max_len=3.0, pad=0.2):
    """Cut a take with several repetitions at its pauses; returns a list of clips (each padded by `pad` s)."""
    hop = SR // 100
    n = len(x) // hop
    if n < 10: return [x]
    e = 10 * np.log10(np.maximum((x[:n * hop].reshape(n, hop) ** 2).mean(1), 1e-10))
    floor, peak = np.percentile(e, 10), np.percentile(e, 99)
    on = e > max(floor + 10, peak - 35)
    segs, t = [], 0
    while t < n:
        if not on[t]: t += 1; continue
        u = t
        while u < n and (on[u] or on[u:u + int(min_pause * 100)].any()): u += 1
        if min_len * 100 <= u - t <= max_len * 100: segs.append((t, u))
        t = u
    p = int(pad * SR)
    return [x[max(0, a * hop - p):min(len(x), b * hop + p)] for a, b in segs] or [x]


def trim(x, pad=0.25):
    """Drop leading/trailing silence of a single-utterance positive."""
    s = split_utterances(x, min_pause=10, max_len=1e9, pad=pad)
    return s[0] if len(s) == 1 else x


class Collector(anywidget.AnyWidget):
    _esm = r"""
const KINDS = ['positive', 'negative'];
function el(tag, attrs = {}, ...kids) { const e = document.createElement(tag); for (const [k, v] of Object.entries(attrs)) {
  if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v); }
  for (const c of kids) e.append(c); return e; }
function wavBytes(f32, sr) {               // 16-bit PCM mono WAV
  const n = f32.length, b = new ArrayBuffer(44 + 2 * n), v = new DataView(b), w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, 'RIFF'); v.setUint32(4, 36 + 2 * n, true); w(8, 'WAVEfmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, 2 * n, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + 2 * i, Math.max(-1, Math.min(1, f32[i])) * 32767, true);
  return b; }
async function to16k(buf) {               // AudioBuffer -> mono Float32Array at 16 kHz
  const len = Math.ceil(buf.duration * 16000), off = new OfflineAudioContext(1, len, 16000);
  const src = off.createBufferSource(); src.buffer = buf; src.connect(off.destination); src.start();
  return (await off.startRendering()).getChannelData(0); }
function fmt(s) { return s >= 60 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}` : `${s.toFixed(1)} s`; }

export default {
  render({ model, el: root }) {
    let kind = 'positive', rec = null, playing = null;
    const audio = new Audio();
    const tabs = el('div', { class: 'pc-tabs' });
    const hint = el('div', { class: 'pc-hint' });
    const recBtn = el('button', { class: 'pc-rec' }, '● Record');
    const meter = el('div', { class: 'pc-meter' }, el('div'));
    const timer = el('span', { class: 'pc-timer' });
    const file = el('input', { type: 'file', multiple: '', accept: 'audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac', style: 'display:none' });
    const upBtn = el('button', {}, '⇪ Upload files');
    const status = el('div', { class: 'pc-status' });
    const list = el('div', { class: 'pc-list' });
    root.append(el('div', { class: 'pc' }, tabs, hint, el('div', { class: 'pc-row' }, recBtn, meter, timer, upBtn, file), status, list));
    root.classList.add('pc-root');

    const send = (content, buf) => model.send(content, undefined, buf ? [buf] : []);   // send(content, callbacks, buffers)
    function hints() {
      const p = model.get('phrase');
      hint.innerHTML = kind === 'positive'
        ? `Say <b>“${p}”</b> once per recording, the way you would to the device - or several times in one take with a pause in between (it is split automatically). Different people, distances, speeds and moods help most.`
        : `Everyday audio <b>without</b> the phrase: talking, TV, music, kitchen noise. Longer recordings are fine (they are cut into pieces). Words that sound like the phrase are especially useful.`; }
    function drawTabs() {
      tabs.replaceChildren(...KINDS.map(k => { const c = model.get('clips').filter(x => x.kind === k), d = c.reduce((a, x) => a + x.dur, 0);
        return el('button', { class: k === kind ? 'on' : '', onclick: () => { kind = k; drawTabs(); drawList(); hints(); } },
          `${k === 'positive' ? 'Positives' : 'Negatives'} (${c.length}, ${fmt(d)})`); })); }
    function drawList() {
      const c = model.get('clips').filter(x => x.kind === kind);
      if (!c.length) { list.replaceChildren(el('div', { class: 'pc-empty' }, 'No clips yet.')); return; }
      list.replaceChildren(...c.map(x => el('div', { class: 'pc-item' },
        el('button', { class: 'pc-play', title: 'play', onclick: () => play(x) }, playing === x.name ? '■' : '▶'),
        el('span', { class: 'pc-name' }, x.name), el('span', { class: 'pc-dur' }, fmt(x.dur)),
        el('button', { class: 'pc-del', title: 'delete', onclick: () => send({ type: 'delete', kind: x.kind, name: x.name }) }, '✕')))); }
    function play(x) {
      if (playing === x.name) { audio.pause(); playing = null; drawList(); return; }
      playing = x.name; drawList(); send({ type: 'get', kind: x.kind, name: x.name }); }
    model.on('msg:custom', (msg, buffers) => {
      if (msg.type === 'audio' && msg.name === playing) {
        audio.src = URL.createObjectURL(new Blob([buffers[0]], { type: 'audio/wav' })); audio.play();
        audio.onended = () => { playing = null; drawList(); }; } });
    model.on('change:clips', () => { drawTabs(); drawList(); });
    model.on('change:status', () => { status.textContent = model.get('status'); });

    async function startRec() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 } });
        const ctx = new (window.AudioContext || window.webkitAudioContext)(), srcN = ctx.createMediaStreamSource(stream);
        const proc = ctx.createScriptProcessor(4096, 1, 1), chunks = [], t0 = performance.now();
        proc.onaudioprocess = e => { const d = e.inputBuffer.getChannelData(0); chunks.push(new Float32Array(d));
          let m = 0; for (let i = 0; i < d.length; i++) m = Math.max(m, Math.abs(d[i]));
          meter.firstChild.style.width = Math.min(100, m * 140) + '%'; timer.textContent = fmt((performance.now() - t0) / 1000); };
        srcN.connect(proc); proc.connect(ctx.destination);
        rec = { stream, ctx, proc, chunks, kind };
        recBtn.textContent = '■ Stop'; recBtn.classList.add('on'); status.textContent = 'recording…';
      } catch (e) { status.textContent = 'microphone not available: ' + e.message; } }
    async function stopRec() {
      const r = rec; rec = null; recBtn.textContent = '● Record'; recBtn.classList.remove('on'); meter.firstChild.style.width = '0'; timer.textContent = '';
      r.proc.disconnect(); r.stream.getTracks().forEach(t => t.stop());
      const n = r.chunks.reduce((a, c) => a + c.length, 0); if (n < r.ctx.sampleRate * 0.3) { status.textContent = 'too short, discarded'; r.ctx.close(); return; }
      const buf = r.ctx.createBuffer(1, n, r.ctx.sampleRate); let o = 0; for (const c of r.chunks) { buf.copyToChannel(c, 0, o); o += c.length; }
      r.ctx.close();
      const pcm = await to16k(buf); send({ type: 'save', kind: r.kind, source: 'rec' }, wavBytes(pcm, 16000)); }
    recBtn.addEventListener('click', () => rec ? stopRec() : startRec());
    upBtn.addEventListener('click', () => file.click());
    file.addEventListener('change', async () => {
      const files = [...file.files]; file.value = '';
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      for (const [i, f] of files.entries()) {
        status.textContent = `converting ${f.name} (${i + 1}/${files.length})…`;
        try {
          const pcm = await to16k(await ctx.decodeAudioData(await f.arrayBuffer()));
          const step = 16000 * 60;                       // send long files in 1-minute pieces
          for (let s = 0, part = 0; s < pcm.length; s += step, part++)
            send({ type: 'save', kind, source: f.name.replace(/\.[^.]+$/, ''), part, parts: Math.ceil(pcm.length / step) },
                 wavBytes(pcm.subarray(s, Math.min(pcm.length, s + step)), 16000));
        } catch (e) { status.textContent = `could not decode ${f.name}: ${e.message}`; }
      }
      ctx.close(); });
    hints(); drawTabs(); drawList(); status.textContent = model.get('status');
  } };
"""
    _css = r"""
.pc-root .pc { font: 13px/1.45 system-ui, sans-serif; border: 1px solid #8884; border-radius: 8px; padding: 12px; max-width: 760px; }
.pc-root button { font: inherit; padding: 5px 11px; border-radius: 6px; border: 1px solid #8886; background: #8881; color: inherit; cursor: pointer; }
.pc-root .pc-tabs { display: flex; gap: 6px; margin-bottom: 8px; } .pc-root .pc-tabs button.on { border-color: #4a8fe7; background: #4a8fe733; }
.pc-root .pc-hint { opacity: .8; margin-bottom: 10px; }
.pc-root .pc-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.pc-root .pc-rec.on { background: #d9534f; border-color: #d9534f; color: #fff; }
.pc-root .pc-meter { width: 140px; height: 8px; border-radius: 4px; background: #8883; overflow: hidden; } .pc-root .pc-meter > div { height: 100%; width: 0; background: #3fb97f; }
.pc-root .pc-timer { font-variant-numeric: tabular-nums; min-width: 42px; }
.pc-root .pc-status { min-height: 18px; margin: 8px 0 4px; opacity: .8; }
.pc-root .pc-list { max-height: 320px; overflow: auto; border-top: 1px solid #8883; }
.pc-root .pc-item { display: flex; gap: 8px; align-items: center; padding: 4px 0; border-bottom: 1px solid #8882; }
.pc-root .pc-name { flex: 1; font-family: ui-monospace, monospace; font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pc-root .pc-dur { opacity: .7; font-variant-numeric: tabular-nums; min-width: 48px; text-align: right; }
.pc-root .pc-play, .pc-root .pc-del { padding: 2px 8px; } .pc-root .pc-empty { opacity: .6; padding: 8px 0; }
"""
    clips = traitlets.List([]).tag(sync=True)
    phrase = traitlets.Unicode('').tag(sync=True)
    status = traitlets.Unicode('').tag(sync=True)

    def __init__(self, root, phrase=''):
        _enable_colab()
        super().__init__(phrase=phrase)
        self.root = os.path.abspath(root)
        for k in KINDS: os.makedirs(os.path.join(self.root, k), exist_ok=True)
        self.on_msg(self._on_msg)
        self.refresh()

    def _path(self, kind, name):
        if kind not in KINDS or os.sep in name or name.startswith('.'): raise ValueError('bad clip name')
        return os.path.join(self.root, kind, name)

    def refresh(self):
        out = []
        for k in KINDS:
            for f in sorted(os.listdir(os.path.join(self.root, k))):
                if not f.endswith('.wav'): continue
                try:
                    with wave.open(os.path.join(self.root, k, f)) as w: d = w.getnframes() / w.getframerate()
                except Exception:
                    continue
                out.append({'kind': k, 'name': f, 'dur': round(d, 2)})
        self.clips = out

    def _on_msg(self, _w, msg, buffers):
        try:
            t = msg.get('type')
            if t == 'save':
                self._save(msg, bytes(buffers[0]))
            elif t == 'delete':
                os.remove(self._path(msg['kind'], msg['name'])); self.status = f'deleted {msg["name"]}'
            elif t == 'get':
                self.send({'type': 'audio', 'name': msg['name']}, [open(self._path(msg['kind'], msg['name']), 'rb').read()])
                return
            self.refresh()
        except Exception as e:
            self.status = f'error: {e}'

    def _save(self, msg, data):
        kind = msg['kind']
        tmp = os.path.join(self.root, '.incoming.wav'); open(tmp, 'wb').write(data)
        x, sr = _read_wav(tmp); os.remove(tmp)
        if sr != SR: raise ValueError(f'expected 16 kHz audio, got {sr}')
        stem = ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(msg.get('source', 'clip')))[:40] or 'clip'
        stamp = time.strftime('%Y%m%d-%H%M%S')
        if kind == 'positive':
            clips = split_utterances(x) if len(x) > 3 * SR else [trim(x)]
        else:
            clips = [x]
        names = []
        for i, c in enumerate(clips):
            part = f'-{msg["part"]:03d}' if msg.get('parts', 1) > 1 else ''
            name = f'{stem}-{stamp}{part}' + (f'-{i + 1:02d}' if len(clips) > 1 else '') + '.wav'
            k = 1
            while os.path.exists(self._path(kind, name)): name = name[:-4] + f'_{k}.wav'; k += 1
            _write_wav(self._path(kind, name), c); names.append(name)
        self.status = (f'saved {len(names)} clips (split on pauses)' if len(names) > 1 else f'saved {names[0]}') + f' to {kind}s'


def user_clips(root):
    """(positive wavs, negative wavs) currently in root."""
    get = lambda k: sorted(os.path.join(root, k, f) for f in os.listdir(os.path.join(root, k)) if f.endswith('.wav')) \
        if os.path.isdir(os.path.join(root, k)) else []
    return get('positive'), get('negative')


def chop(files, out_dir, seconds=4.0, min_seconds=1.0):
    """Cut long negatives into training-sized pieces (written to out_dir); short files are kept as they are."""
    import soundfile as sf
    from scipy.signal import resample_poly
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for f in files:
        x, sr = sf.read(f, dtype='float32', always_2d=True); x = x.mean(1)
        if sr != SR: x = resample_poly(x, SR, sr)
        if len(x) <= seconds * 1.5 * SR: out.append(f); continue
        n = int(seconds * SR); base = os.path.splitext(os.path.basename(f))[0]
        for i, s in enumerate(range(0, len(x), n)):
            seg = x[s:s + n]
            if len(seg) < min_seconds * SR: continue
            p = os.path.join(out_dir, f'{base}-{i:04d}.wav'); _write_wav(p, seg); out.append(p)
    return out
