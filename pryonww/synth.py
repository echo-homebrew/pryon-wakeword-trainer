"""Synthetic speech with rhasspy/piper-sample-generator (downloaded at runtime; MIT, uses piper-tts / espeak-ng).

The generator's LibriTTS-R voice blends hundreds of speakers, so every clip has a different voice.
It is run from a git clone (the pip package lacks `piper_train`, which the .pt voice needs) through a tiny launcher
that also provides `torch.jit.script` (removed in recent PyTorch; only a compile hint in the generator's code).
"""
import os, subprocess, sys
from .netutil import fetch

REPO = 'https://github.com/rhasspy/piper-sample-generator'
MODEL_URL = 'https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt'
CONFIG_URL = 'https://raw.githubusercontent.com/rhasspy/piper-sample-generator/master/models/en_US-libritts_r-medium.pt.json'

LAUNCHER = '''import os, runpy, sys, torch
import logging
sys.path.insert(0, os.environ["PSG_REPO"])
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, *a, **k: f
sys.argv = ["piper_sample_generator"] + sys.argv[1:]
runpy.run_module("piper_sample_generator", run_name="__main__", alter_sys=True)
'''


def _download(url, path):
    return fetch(url, path, label=os.path.basename(path))


def setup(work_dir):
    """Clone the generator and fetch its voice; returns a dict used by generate()."""
    work_dir = os.path.abspath(work_dir)
    os.makedirs(work_dir, exist_ok=True)
    repo = os.path.join(work_dir, 'piper-sample-generator')
    if not os.path.isdir(os.path.join(repo, 'piper_train')):
        print(f'cloning {REPO} ...', flush=True)
        subprocess.run(['git', 'clone', '-q', '--depth', '1', REPO, repo], check=True)
    print('speech generator voice (en_US-libritts_r-medium, ~200 MB):', flush=True)
    model = _download(MODEL_URL, os.path.join(work_dir, 'en_US-libritts_r-medium.pt'))
    _download(CONFIG_URL, model + '.json')
    launcher = os.path.join(work_dir, 'run_generator.py')
    open(launcher, 'w').write(LAUNCHER)
    return {'repo': repo, 'model': model, 'launcher': launcher}


def generate(gen, text, n, out_dir, batch_size=50, length_scales=(0.75, 1.0, 1.25),
             noise_scales=(0.667, 0.75, 0.85), noise_scale_ws=(0.8,), slerp_weights=(0.5,)):
    """n clips (22.05 kHz wav, named 0.wav..) of `text` (a phrase, or a file with one phrase per line)."""
    out_dir = os.path.abspath(out_dir)
    if os.path.isfile(text): text = os.path.abspath(text)
    os.makedirs(out_dir, exist_ok=True)
    have = len([f for f in os.listdir(out_dir) if f.endswith('.wav')])
    if have >= n:
        print(f'{out_dir}: {have} clips already there'); return
    cmd = [sys.executable, gen['launcher'], text, '--model', gen['model'], '--max-samples', str(n),
           '--batch-size', str(batch_size), '--output-dir', out_dir,
           '--length-scales', *map(str, length_scales), '--noise-scales', *map(str, noise_scales),
           '--noise-scale-ws', *map(str, noise_scale_ws), '--slerp-weights', *map(str, slerp_weights)]
    env = dict(os.environ, PSG_REPO=gen['repo'])
    subprocess.run(cmd, check=True, env=env, cwd=gen['repo'])
    print(f'{out_dir}: {len([f for f in os.listdir(out_dir) if f.endswith(".wav")])} clips')
