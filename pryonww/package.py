"""Write the new keyword model set: the base set with the keyword renamed and the retrained layers swapped in.

- network: retrained output layer (+ last hidden layer), re-quantized to int16 weights / int32 bias
- keyword name: phones.txt, the word table, kw.cfg.json, op.cfg.json and the keyword's graph file names
- the base keyword's second-stage classifier (trained for the old word) is replaced by the trivial one, so the
  decision is the HMM score alone: hmm-thresholds.accept-threshold (the logged "segmentation_score")
"""
import copy, json, os, re, shutil
import numpy as np
from . import fmt
from .basemodel import BaseModel


def _requant(c, W, b):
    W = np.asarray(W, np.float64); b = np.asarray(b, np.float64)
    out, inp = W.shape
    scale = np.abs(W).max() / (c['a'] * 32767)
    Wq = np.zeros((out, c['u64'][2]), np.int16)
    Wq[:, :inp] = np.clip(np.round(W / (c['a'] * scale)), -32767, 32767)
    bq = np.round(b / scale)
    if np.abs(bq).max() >= 2 ** 31: raise OverflowError(f'{c["name"]}: bias does not fit int32')
    c['W'], c['bias'], c['b'] = Wq, bq.astype(np.int32), float(np.float32(scale))


def build(base_dir, ckpt, out_dir, keyword, threshold=2.5):
    """keyword: A-Z, 0-9 and _ only (it is the name the runtime reports, e.g. HEY_NOVA)."""
    if not re.fullmatch(r'[A-Z][A-Z0-9_]{1,30}', keyword):
        raise ValueError('keyword must be 2-31 chars of A-Z, 0-9, _ and start with a letter')
    m = BaseModel(base_dir); old = m.keyword
    if os.path.exists(out_dir): shutil.rmtree(out_dir)
    shutil.copytree(base_dir, out_dir)
    p = lambda f: os.path.join(out_dir, f)

    # network
    net = fmt.read_mlp(m.net_path)
    aff = [c for c in net['components'] if c['type'] == '<fast_affinetransform>']
    _requant(aff[-1], ckpt['W5'], ckpt['b5'])
    if ckpt.get('W4') is not None: _requant(aff[-2], ckpt['W4'], ckpt['b4'])
    open(p(os.path.basename(m.net_path)), 'wb').write(fmt.write_mlp(net))

    # names
    # keyword units get neutral names (<KEYWORD><n>, keeping the _B/_E word-boundary markers)
    ph = []
    for line in open(p('phones.txt')):
        name, *rest = line.split()
        mm = re.fullmatch(re.escape(old) + r'(\d+)\S*?(_[BE])?', name)
        ph.append(' '.join([f'{keyword}{mm.group(1)}{mm.group(2) or ""}' if mm else name] + rest))
    open(p('phones.txt'), 'w').write('\n'.join(ph) + '\n')
    sub = lambda s: re.sub(r'\b' + re.escape(old) + r'\b', keyword, s)
    for f in [m.cfg['id2word.mapping_filepath'], m.cfg['keyword_spotter.op_config_filepath']]:
        txt = open(p(f)).read()            # read before opening for write (which truncates)
        open(p(f), 'w').write(sub(txt))
    kw = json.load(open(p(m.kw_cfg_name)))
    sp = kw['keyword-orchestra']['keyword-spotters'][0]
    sp['name'] = keyword
    for g in ('fg', 'bg'):
        f_old = sp['hmm'][g]['filename']; f_new = f_old.replace(old, keyword)
        if f_new != f_old: os.replace(p(f_old), p(f_new))
        sp['hmm'][g]['filename'] = f_new
    for cls_file in re.findall(r'"(?:dnnrt|cmvn)_filepath":\s*"([^"]+)"', json.dumps(sp['classifier'])):
        if os.path.exists(p(cls_file)): os.remove(p(cls_file))
    sp['classifier'] = {'type': 'vector-space', 'vector-space': {
        'vector-space-classifier': {'type': 'trivial', 'trivial': {'score': 0.0}},
        'vector-space-mapper': {'type': 'version1', 'version1': {}}}}
    sp['spotter']['classification-thresholds'] = {'accept-threshold': 0.0, 'escalate-threshold': 1e37,
                                                  'notify-threshold': 1e37}
    sp['spotter']['hmm-thresholds']['accept-threshold'] = float(threshold)
    json.dump(kw, open(p(m.kw_cfg_name), 'w'), indent=2)

    # equal priors for the new keyword states (the base word's state durations do not apply)
    counts = list(m.pdf_counts); mean = int(np.mean([counts[i] for i in m.kw_pdfs]))
    for i in m.kw_pdfs: counts[i] = mean
    open(p(m.cfg['scorer.pdfcounts_filepath']), 'w').write('[ ' + ' '.join(map(str, counts)) + ' ]\n')

    BaseModel(out_dir)  # sanity: the result loads with the same checks
    print(f'wrote {out_dir}: keyword {keyword} (from {old}), accept threshold {threshold}')
    return out_dir
