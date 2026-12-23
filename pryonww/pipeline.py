"""The training pipeline as steps; the notebook runs them one cell at a time, train_wakeword.py runs them all."""
import glob, json, os, random, re, shutil, zipfile
from dataclasses import dataclass, asdict, field


@dataclass
class Config:
    phrase: str = 'hey nova'              # what people will say
    keyword: str = ''                     # name the runtime reports; default: from the phrase (HEY_NOVA)
    base_model: str = ''                  # folder with your device's stock keyword model set
    work: str = 'work'                    # everything is written here
    n_positive: int = 8000                # synthetic clips of the phrase
    n_adversarial: int = 8000             # clips of phrases that sound similar
    n_general: int = 4000                 # clips of general speech
    n_background: int = 3000              # background-only examples
    positive_copies: int = 2              # augmented copies of every positive clip
    test_fraction: float = 0.1            # held out for evaluation
    audioset_shards: int = 1              # 0 = synthetic noise only
    batch_size: int = 50                  # generator batch (lower it if the GPU runs out of memory)
    epochs: int = 10
    tune_last_hidden: bool = True
    threshold: float = 2.5                # starting accept threshold (tune on the device)
    user_dir: str = ''                    # your own recordings: <user_dir>/positive, <user_dir>/negative (default <work>/user)
    user_copies: int = 15                 # augmented copies of every user positive
    user_weight: float = 3.0              # loss weight of the user clips relative to the synthetic ones
    user_test_every: int = 7              # every n-th user clip is held out for the check
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.work = os.path.abspath(self.work)          # the generator runs in its own folder: no relative paths
        if self.base_model: self.base_model = os.path.abspath(self.base_model)
        self.user_dir = os.path.abspath(self.user_dir or os.path.join(self.work, 'user'))
        if not self.keyword:
            self.keyword = re.sub(r'[^A-Z0-9]+', '_', self.phrase.upper()).strip('_')[:31] or 'CUSTOM'
        if not self.keyword[0].isalpha(): self.keyword = 'K_' + self.keyword

    def path(self, *p): return os.path.join(self.work, *p)


def find_base_model(path):
    """Accepts a folder or a .zip; returns the folder that holds pryon.manifest."""
    if path.endswith('.zip'):
        dst = os.path.splitext(path)[0] + '_unzipped'
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.startswith('/') or '..' in n.split('/'): raise ValueError(f'unsafe path in zip: {n}')
            z.extractall(dst)
        path = dst
    hits = sorted(glob.glob(os.path.join(path, '**', 'pryon.manifest'), recursive=True), key=len)
    if not hits: raise FileNotFoundError(f'no pryon.manifest under {path}')
    return os.path.dirname(hits[0])


def step_check_base(cfg: Config):
    from .basemodel import BaseModel
    cfg.base_model = find_base_model(cfg.base_model)
    m = BaseModel(cfg.base_model)
    print('base model:', cfg.base_model); print(m.summary())
    print(f'new keyword: {cfg.keyword}  (phrase: "{cfg.phrase}")')
    return m


def step_download(cfg: Config):
    from . import synth, background
    gen = synth.setup(cfg.path('tools'))
    background.download_rirs(cfg.path('rirs'))
    if cfg.audioset_shards > 0:
        background.download_audioset(cfg.path('background'), shards=range(cfg.audioset_shards))
    return gen


def step_synthesize(cfg: Config, gen):
    from . import synth, textgen
    os.makedirs(cfg.path('text'), exist_ok=True)
    p = cfg.phrase.strip()
    variants = [p, p + '.', p + '!', p + '?', p.replace(' ', ', ', 1) if ' ' in p else p + ', okay']
    open(cfg.path('text', 'positive.txt'), 'w').write('\n'.join(variants) + '\n')
    adv, missing = textgen.adversarial_phrases(p, max(200, cfg.n_adversarial // 8), seed=cfg.seed)
    if missing: print(f'note: no pronunciation for {missing}; look-alikes are built from the other words only')
    open(cfg.path('text', 'adversarial.txt'), 'w').write('\n'.join(adv) + '\n')
    open(cfg.path('text', 'general.txt'), 'w').write('\n'.join(textgen.general_phrases(cfg.n_general, seed=cfg.seed + 1)) + '\n')
    print('look-alike examples:', ', '.join(random.Random(cfg.seed).sample(adv, min(8, len(adv)))))
    for name, n in [('positive', cfg.n_positive), ('adversarial', cfg.n_adversarial), ('general', cfg.n_general)]:
        synth.generate(gen, cfg.path('text', f'{name}.txt'), n, cfg.path('clips', name), batch_size=cfg.batch_size)


def step_collect(cfg: Config):
    """The record / upload widget for your own positives and negatives (works in Colab and Jupyter)."""
    from .collect import Collector
    return Collector(cfg.user_dir, phrase=cfg.phrase)


def _split(files, frac, seed):
    files = sorted(files, key=lambda f: int(re.sub(r'\D', '', os.path.basename(f)) or 0))
    k = int(len(files) * (1 - frac))
    return files[:k], files[k:]   # the generator cycles through speaker blends, so the tail has other voices


def step_features(cfg: Config):
    from .features import build_shard
    os.makedirs(cfg.path('features'), exist_ok=True)
    clips = {n: glob.glob(cfg.path('clips', n, '*.wav')) for n in ('positive', 'adversarial', 'general')}
    split = {n: _split(f, cfg.test_fraction, cfg.seed) for n, f in clips.items()}
    common = dict(model_dir=cfg.base_model, bg_dirs=[cfg.path('background')], rir_dir=cfg.path('rirs'))
    n_bg_test = int(cfg.n_background * cfg.test_fraction)
    build_shard(cfg.path('features', 'train'), pos_files=split['positive'][0],
                neg_files=split['adversarial'][0] + split['general'][0], n_bg=cfg.n_background - n_bg_test,
                pos_copies=cfg.positive_copies, seed=cfg.seed + 10, **common)
    build_shard(cfg.path('features', 'test'), pos_files=split['positive'][1],
                neg_files=split['adversarial'][1] + split['general'][1], n_bg=n_bg_test, seed=cfg.seed + 20, **common)
    # your own recordings
    from .collect import user_clips, chop
    upos, uneg = user_clips(cfg.user_dir)
    for f in glob.glob(cfg.path('features', 'user*')): os.remove(f)
    if upos or uneg:
        uneg = chop(uneg, cfg.path('user_pieces'))
        k = max(2, cfg.user_test_every)
        held = lambda L: (L[k - 1::k], [f for i, f in enumerate(L) if i % k != k - 1])
        pos_te, pos_tr = held(upos); neg_te, neg_tr = held(uneg)
        print(f'your recordings: {len(upos)} positives, {len(uneg)} negative pieces '
              f'(held out for the check: {len(pos_te)} + {len(neg_te)})')
        if pos_tr or neg_tr:
            build_shard(cfg.path('features', 'user'), pos_files=pos_tr, neg_files=neg_tr, pos_copies=cfg.user_copies,
                        neg_copies=2, seed=cfg.seed + 30, **common)
        if pos_te or neg_te:
            build_shard(cfg.path('features', 'user_test'), pos_files=pos_te, neg_files=neg_te, seed=cfg.seed + 40, **common)
    else:
        print(f'no recordings of your own in {cfg.user_dir} (optional)')


def step_train(cfg: Config):
    import torch
    from .train import train
    shards = [(cfg.path('features', 'train'), 1.0)]
    if os.path.exists(cfg.path('features', 'user_meta.npz')): shards.append((cfg.path('features', 'user'), cfg.user_weight))
    ck = train(cfg.base_model, shards, epochs=cfg.epochs,
               tune_last_hidden=cfg.tune_last_hidden, seed=cfg.seed)
    torch.save(ck, cfg.path('checkpoint.pt'))
    return ck


def step_package(cfg: Config, ck=None):
    import torch
    from . import package, evaluate
    ck = ck or torch.load(cfg.path('checkpoint.pt'))
    out = package.build(cfg.base_model, ck, cfg.path('model', cfg.keyword.lower()), cfg.keyword, cfg.threshold)
    print('\nheld-out check (emulated), synthetic voices:')
    r = evaluate.report(out, cfg.path('features', 'test'))
    if os.path.exists(cfg.path('features', 'user_test_meta.npz')):
        print('\nheld-out check (emulated), your own recordings, at the same score levels:')
        evaluate.report(out, cfg.path('features', 'user_test'),
                        thresholds=[(f'at the {lab.split(" on ")[1].split(" of")[0]:>5} synthetic level', thr) for lab, thr, *_ in r['rows']])
    json.dump(asdict(cfg), open(os.path.join(out, 'training_config.json'), 'w'), indent=2)
    z = shutil.make_archive(cfg.path(cfg.keyword.lower()), 'zip', os.path.dirname(out), os.path.basename(out))
    print('\nmodel set:', out, '\nzip:', z)
    return out, z
