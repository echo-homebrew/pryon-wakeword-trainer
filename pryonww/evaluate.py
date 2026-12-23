"""Quick offline check of a packaged model on held-out examples (an emulation, not the device's exact decoder).

For each example: the best "keyword chain vs background" log-likelihood ratio over any segment, from the packaged
network's (quantization-emulated) outputs, scaled like the device scorer.  Reported as recall on held-out
positives at the score levels that give a few false accepts on held-out negatives.  The numbers are for comparing
runs and picking a starting threshold; the device's own segmentation_score uses a different scale - check on the
device (e.g. pryon_test) before relying on a threshold.
"""
import numpy as np
from .basemodel import BaseModel
from .features import load_shard


def _forward(m, X):
    h = X.astype(np.float64)
    for c in m.affine_layers():
        W = c['W'][:, :c['u64'][1]].astype(np.float64)
        h = (np.round(h * c['a']) @ W.T + c['bias']) * c['b']
        if c is not m.affine_layers()[-1]: h = 1 / (1 + np.exp(-np.clip(h, -60, 60)))
    h = h - h.max(1, keepdims=True)
    return h - np.log(np.exp(h).sum(1, keepdims=True))


def chain_scores(m, X, off):
    scale = float(m.cfg.get('scorer.acoustic_scale', 0.05))
    prior = np.log(np.array(m.pdf_counts, float) / sum(m.pdf_counts))
    K = len(m.kw_pdfs); out = []
    for i in range(len(off) - 1):
        ll = (_forward(m, np.asarray(X[off[i]:off[i + 1]])) - prior) * scale
        s = ll[:, m.kw_pdfs] - np.maximum(ll[:, m.ns_pdf], ll[:, m.s_pdf])[:, None]
        best = np.full(K, -1e9); top = -1e9
        for t in range(len(s)):
            nb = np.empty(K)
            nb[0] = max(best[0], 0) + s[t, 0]
            nb[1:] = np.maximum(best[1:], best[:-1]) + s[t, 1:]
            best = nb; top = max(top, best[-1])
        out.append(top)
    return np.array(out)


def report(model_dir, test_prefix, fa_levels=(0.0, 0.005, 0.01, 0.02), thresholds=None):
    """thresholds: [(label, score)] to use instead of deriving them from this set's negatives."""
    m = BaseModel(model_dir)
    X, off, kind, _ = load_shard(test_prefix)
    sc = chain_scores(m, X, off)
    pos, neg = sc[kind == 0], sc[kind != 0]
    print(f'held-out: {len(pos)} positives, {len(neg)} negatives/background')
    if thresholds is None:
        if len(neg) == 0:
            print('  (no negatives in this set)'); return {'pos': pos, 'neg': neg, 'rows': []}
        thresholds = [(f'false accepts on {fa * 100:4.1f}% of negatives',
                       neg.max() + 1e-6 if fa == 0 else float(np.quantile(neg, 1 - fa))) for fa in fa_levels]
    rows = []
    for label, thr in thresholds:
        rec = float((pos > thr).mean()) if len(pos) else float('nan')
        fa = float((neg > thr).mean()) if len(neg) else float('nan')
        rows.append((label, thr, rec, fa))
        extra = f', false accepts {fa * 100:.1f}%' if len(neg) and 'negatives' not in label else ''
        print(f'  {label}  ->  recall {rec * 100:5.1f}%{extra}   (emulated score > {thr:.1f})')
    return {'pos': pos, 'neg': neg, 'rows': rows}
