"""Load and check a base keyword model set (the one you extracted from your own device) and emulate its scorer.

Everything model-specific - front-end settings, the keyword's HMM units, the pdf layout - is read from the files,
so any model set in this format works, whatever its original keyword or locale.
"""
import json, os, re
import numpy as np
from scipy.signal import lfilter
from . import fmt

REQUIRED = ['pryon.manifest', 'pryon.config', 'kw.cfg.json', 'op.cfg.json', 'phones.txt', 'words.shrunk.txt',
            'final.mdl', 'pdf.counts']


def _parse_config(path):
    cfg = {}
    for line in open(path):
        m = re.match(r'\s*([\w.#-]+)\s*=\s*(.*?)\s*$', line)
        if m:
            v = m.group(2).strip('"')
            try: v = float(v) if ('.' in v or 'e' in v.lower()) else int(v)
            except ValueError: pass
            cfg[m.group(1)] = v
    return cfg


class BaseModel:
    def __init__(self, d):
        self.dir = d
        missing = [f for f in REQUIRED if not os.path.isfile(os.path.join(d, f))]
        if missing:
            raise FileNotFoundError(f'{d}: missing {", ".join(missing)} - is this a keyword model set folder?')
        man = json.load(open(self.p('pryon.manifest')))
        cfg_name = man['models'][man['default_model_name']]['config_file_path']
        self.cfg = c = _parse_config(self.p(cfg_name))
        if c.get('fe.type') != 'LFBE':
            raise ValueError(f'front end {c.get("fe.type")!r} is not supported (need LFBE)')
        if c.get('scorer.model_filetype') != 'dnnrt' or c.get('search.decoder_type') != 'kaldi-key-phrase':
            raise ValueError('only the DNNRT scorer + kaldi-key-phrase decoder format is supported '
                             '(newer TVM/ONNX model sets are not)')
        self.kw_cfg_name = c['keyword_spotter.config_filepath']
        self.kw = json.load(open(self.p(self.kw_cfg_name)))
        self.net_path = self.p(c['scorer.model_filepath'])
        self.net = fmt.read_mlp(self.net_path)
        self.phones = fmt.read_symbols(self.p('phones.txt'))
        self.words = fmt.read_symbols(self.p(c['id2word.mapping_filepath']))
        self.triples = fmt.read_transition_model(self.p(c['search.trans_filepath']))
        self.pdf_counts = [int(x) for x in open(self.p(c['scorer.pdfcounts_filepath'])).read().split()[1:-1]]
        self.n_pdf = len(self.pdf_counts)
        spotters = self.kw['keyword-orchestra']['keyword-spotters']
        self.spotter = spotters[0]
        self.keyword = self.spotter['name']
        # keyword phones are named <KEYWORD><n><phone>, e.g. ABC1X_B, ABC2Y, ...
        kp = sorted((i, n) for n, i in self.phones.items() if re.match(re.escape(self.keyword) + r'\d', n))
        if not kp:
            raise ValueError(f'no phones for keyword {self.keyword} in phones.txt')
        self.kw_phone_names = [n for _, n in kp]
        ids = {i for i, _ in kp}
        self.kw_pdfs = [pdf for ph, st, pdf in sorted(self.triples) if ph in ids]
        if len(set(self.kw_pdfs)) != len(self.kw_pdfs):
            raise ValueError('keyword pdfs are shared between states; unsupported layout')
        out = [cc for cc in self.net['components'] if cc['type'] == '<fast_affinetransform>'][-1]
        if out['W'].shape[0] != self.n_pdf:
            raise ValueError(f'network has {out["W"].shape[0]} outputs but pdf.counts has {self.n_pdf}')
        am = self.kw.get('acoustic-model', {})
        self.ns_pdf = am.get('non-speech-pdf', -2) % self.n_pdf
        self.s_pdf = am.get('speech-pdf', -1) % self.n_pdf
        # front end
        self.sr = int(c['fe.audio_analysis.samplerate'])
        self.win = int(round(c['fe.audio_analysis.frame_length_milli'] * self.sr / 1000))
        self.hop = int(round(c['fe.audio_analysis.frame_shift_milli'] * self.sr / 1000))
        self.nfft = 1 << (self.win - 1).bit_length() if c.get('fe.audio_analysis.round_to_power_of_two', 1) else self.win
        self.preemph = float(c.get('fe.audio_analysis.preemphasis_coeff', 0.97))
        self.remove_dc = bool(c.get('fe.audio_analysis.remove_dc_offset', 1))
        if c.get('fe.audio_analysis.window_type', 'povey') != 'povey':
            raise ValueError('only the povey window is supported')
        self.nbin = int(c['fe.mel_fbank.num_bins'])
        self.low, self.high = float(c['fe.mel_fbank.low_freq']), float(c['fe.mel_fbank.high_freq'])
        self.decay = float(c.get('fe.feat.current_frame_decay_weight', 0.003))
        self.left, self.right = int(c['fe.feat.stack_left']), int(c['fe.feat.stack_right'])
        self.mean0, _ = fmt.cmvn_mean_std(self.p(c['fe.feat.mean_and_var_stats_file_path']))
        self.gmean, self.gstd = fmt.cmvn_mean_std(self.p(c['fe.global_mean_var_norm_filepath']))
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.win) / (self.win - 1))) ** 0.85
        self.banks = self._mel_banks()
        dim = (self.left + self.right + 1) * self.nbin
        first = [cc for cc in self.net['components'] if cc['type'] == '<fast_affinetransform>'][0]
        if first['u64'][1] != dim:
            raise ValueError(f'network input {first["u64"][1]} != stacked feature size {dim}')

    def p(self, f): return os.path.join(self.dir, f)

    def summary(self):
        aff = [c for c in self.net['components'] if c['type'] == '<fast_affinetransform>']
        return (f'keyword spotter "{self.keyword}": {len(self.kw_phone_names)} units x '
                f'{len(self.kw_pdfs) // len(self.kw_phone_names)} states = {len(self.kw_pdfs)} keyword pdfs of {self.n_pdf}; '
                f'network {" -> ".join(str(c["u64"][1]) for c in aff)} -> {aff[-1]["W"].shape[0]}; '
                f'front end {self.nbin} mel bins {self.low:g}-{self.high:g} Hz, '
                f'{self.left}+1+{self.right} frames stacked; other spotters: '
                f'{[s["name"] for s in self.kw["keyword-orchestra"]["keyword-spotters"][1:]]}')

    # ---------------- front end ----------------
    def _mel_banks(self):
        mel = lambda f: 1127.0 * np.log(1 + f / 700.0)
        ml, mh = mel(self.low), mel(self.high)
        d = (mh - ml) / (self.nbin + 1)
        m = mel(np.arange(self.nfft // 2 + 1) * self.sr / self.nfft)
        banks = np.zeros((self.nbin, self.nfft // 2 + 1))
        for b in range(self.nbin):
            l, c, r = ml + b * d, ml + (b + 1) * d, ml + (b + 2) * d
            banks[b] = np.maximum(0, np.minimum((m - l) / (c - l), (r - m) / (r - c))) * ((m > l) & (m < r))
        return banks

    def lfbe(self, x):
        """Log mel filterbank energies of int16-scale audio, (frames, nbin)."""
        x = np.asarray(x, np.float64)
        n = 1 + (len(x) - self.win) // self.hop if len(x) >= self.win else 0
        fr = x[np.arange(self.win)[None, :] + self.hop * np.arange(n)[:, None]]
        if self.remove_dc: fr = fr - fr.mean(1, keepdims=True)
        pre = fr.copy()
        pre[:, 1:] -= self.preemph * fr[:, :-1]
        pre[:, 0] -= self.preemph * fr[:, 0]
        spec = np.abs(np.fft.rfft(pre * self.window, self.nfft)) ** 2
        return np.log(np.maximum(spec @ self.banks.T, np.finfo(np.float32).eps))

    def normalize(self, F, mean=None):
        """Running mean subtraction (exponential, seeded from the model's stats) then global mean/var."""
        d = self.decay
        mu0 = self.mean0 if mean is None else mean
        mu = lfilter([d], [1, -(1 - d)], F, axis=0, zi=((1 - d) * mu0)[None, :])[0]
        return (F - mu - self.gmean) / self.gstd

    def stack(self, F):
        L, R = self.left, self.right
        pad = np.concatenate([np.repeat(F[:1], L, 0), F, np.repeat(F[-1:], R, 0)])
        idx = np.arange(L + R + 1)[None, :] + np.arange(len(F))[:, None]
        return pad[idx].reshape(len(F), -1)

    def features(self, x):
        return self.stack(self.normalize(self.lfbe(x)))

    # ---------------- network emulation (float) ----------------
    def affine_layers(self):
        return [c for c in self.net['components'] if c['type'] == '<fast_affinetransform>']

    @staticmethod
    def dequant(c):
        W = c['W'][:, :c['u64'][1]].astype(np.float32) * c['a'] * c['b']
        b = (c['bias'].astype(np.float64) * c['b']).astype(np.float32)
        return W, b
