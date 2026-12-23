"""Turn clips into training shards of stacked front-end features, the way the device will see them.

Each example = WARM seconds of background (lets the running-mean normalizer settle; those frames are dropped) followed
by a window holding a positive clip, a negative clip, or only background.  Clips are mixed at random levels over
random backgrounds (AudioSet / synthetic noise) with optional room reverb; positives also get a random speed.
Shard on disk: <tag>_X.f16 raw float16 (frames, dim) + <tag>_meta.npz (off, kind 0=pos 1=neg 2=bg, kw = keyword frames, dim).
"""
import glob, os
import numpy as np
import soundfile as sf
from multiprocessing import Pool
from scipy.signal import fftconvolve, resample_poly
from .basemodel import BaseModel

WARM = 2.0
_M = _BG = _RIR = None


def _init(model_dir, bg_dirs, rir_dir):
    global _M, _BG, _RIR
    _M = BaseModel(model_dir)
    _BG = sorted(f for d in bg_dirs if d and os.path.isdir(d) for f in glob.glob(os.path.join(d, '*.wav')))
    _RIR = sorted(glob.glob(os.path.join(rir_dir, '*.wav'))) if rir_dir and os.path.isdir(rir_dir) else []


def _read(p, sr):
    x, r = sf.read(p, dtype='float64', always_2d=True)
    x = x[:, 0]
    return resample_poly(x, sr, r) if r != sr else x


def _colored_noise(rng, n):
    w = rng.standard_normal(n)
    f = np.fft.rfft(w); k = np.arange(len(f)) + 1.0
    f /= k ** rng.uniform(0, 1.0)                     # white .. pink-ish
    x = np.fft.irfft(f, n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)


def _background(rng, n, sr):
    if rng.random() < 0.15:                           # quiet room
        return rng.normal(0, rng.uniform(3, 40), n)
    out = np.zeros(n); p = 0
    while p < n:
        if _BG and rng.random() < 0.85:
            x = _read(_BG[rng.integers(len(_BG))], sr)
            s = rng.integers(0, max(1, len(x) - (n - p))); seg = x[s:s + n - p]
        else:
            seg = _colored_noise(rng, n - p)
        out[p:p + len(seg)] = seg; p += len(seg)
    out = out / (np.sqrt(np.mean(out ** 2)) + 1e-9)
    return out * rng.uniform(0.001, 0.05) * 32768 + rng.normal(0, rng.uniform(1, 10), n)


def _speech_span(clip, m):
    n = 1 + max(0, len(clip) - m.win) // m.hop
    e = np.array([np.sum(clip[i * m.hop:i * m.hop + m.win] ** 2) for i in range(n)]) + 1e-9
    db = 10 * np.log10(e)
    on = np.where(db > db.max() - 30)[0]
    return int(on[0]), int(on[-1])


def _make(job):
    kind, path, seed, speed = job
    m = _M; sr = m.sr; fps = sr // m.hop
    rng = np.random.default_rng(seed)
    kw = (-1, -1); clip = None
    if kind != 'bg':
        clip = _read(path, sr)
        if kind == 'pos' and speed > 0:
            f = rng.uniform(1 - speed, 1 + speed)
            clip = resample_poly(clip, 1000, int(round(1000 * f)))
        clip = clip / (np.sqrt(np.mean(clip ** 2)) + 1e-9)
        s0, s1 = _speech_span(clip, m)
        if _RIR and rng.random() < 0.4:
            r = _read(_RIR[rng.integers(len(_RIR))], sr)
            clip = fftconvolve(clip, r / np.abs(r).max())[:len(clip) + sr // 10]
            clip = clip / (np.sqrt(np.mean(clip ** 2)) + 1e-9)
    win = 1.6 if clip is None else max(1.6, len(clip) / sr + 0.5)
    total = int((WARM + win) * sr)
    x = _background(rng, total, sr)
    if clip is not None:
        level = 10 ** rng.uniform(np.log10(300), np.log10(6000))
        bg_rms = np.sqrt(np.mean(x ** 2)) + 1e-9
        want = level / 10 ** (rng.uniform(3, 35) / 20)
        if bg_rms > want: x = x / bg_rms * want
        lead = rng.uniform(0.25, max(0.26, win - len(clip) / sr - 0.15))
        start = min(int((WARM + lead) * sr), total - len(clip))
        x[start:start + len(clip)] += clip * level
        if kind == 'pos':
            f0 = (start - int(WARM * sr)) // m.hop
            kw = (f0 + s0, f0 + s1)
    X = m.features(np.clip(x, -32768, 32767))[int(WARM * fps):]
    return X.astype(np.float16), {'pos': 0, 'neg': 1, 'bg': 2}[kind], kw


def build_shard(out_prefix, model_dir, pos_files=(), neg_files=(), n_bg=0, pos_copies=1, neg_copies=1,
                bg_dirs=(), rir_dir=None, speed=0.15, seed=0, workers=None):
    """Write out_prefix_X.npy / out_prefix_meta.npz.  Copies > 1 re-mix the same clip with new augmentation."""
    jobs = [('pos', p) for p in pos_files for _ in range(pos_copies)] + \
           [('neg', p) for p in neg_files for _ in range(neg_copies)] + [('bg', None)] * n_bg
    jobs = [(k, p, seed * 10_000_000 + i, speed) for i, (k, p) in enumerate(jobs)]
    workers = workers or os.cpu_count()
    lens, kinds, kws, dim = [], [], [], None
    with Pool(workers, initializer=_init, initargs=(model_dir, list(bg_dirs), rir_dir)) as pool, \
            open(out_prefix + '_X.f16', 'wb') as f:          # streamed to disk: RAM stays flat
        for i, (X, k, kw) in enumerate(pool.imap(_make, jobs, chunksize=16)):
            f.write(X.tobytes()); lens.append(len(X)); kinds.append(k); kws.append(kw); dim = X.shape[1]
            if (i + 1) % 2000 == 0: print(f'  {i + 1}/{len(jobs)} examples', flush=True)
    off = np.cumsum([0] + lens)
    kinds = np.array(kinds, np.int8)
    np.savez(out_prefix + '_meta.npz', off=off, kind=kinds, kw=np.array(kws, np.int32), dim=dim)
    print(f'{os.path.basename(out_prefix)}: {len(jobs)} examples ({int((kinds == 0).sum())} pos, {int((kinds == 1).sum())} neg, '
          f'{int((kinds == 2).sum())} background), {off[-1]} frames, {off[-1] * dim * 2 / 1e9:.1f} GB')


def load_shard(prefix):
    """(X memmap float16 (frames, dim), off, kind, kw)."""
    m = np.load(prefix + '_meta.npz')
    X = np.memmap(prefix + '_X.f16', dtype=np.float16, mode='r', shape=(int(m['off'][-1]), int(m['dim'])))
    return X, m['off'], m['kind'], m['kw']
