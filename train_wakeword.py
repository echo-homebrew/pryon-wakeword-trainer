#!/usr/bin/env python3
"""Train a custom wake word for a DNNRT/Kaldi-HMM Pryon keyword model set, start to finish.

  python train_wakeword.py --phrase "hey nova" --base-model /path/to/stock_keyword_folder_or.zip [--work work]

See README.md.  The same steps, one cell at a time, are in train_custom_wakeword.ipynb.
"""
import argparse, dataclasses
from pryonww.pipeline import (Config, step_check_base, step_download, step_synthesize, step_features,
                              step_train, step_package)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for f in dataclasses.fields(Config):
    if f.name == 'extra': continue
    ap.add_argument('--' + f.name.replace('_', '-'), type=type(f.default) if f.type != bool else lambda s: s.lower() in ('1', 'true', 'yes'),
                    default=f.default)
cfg = Config(**{k: v for k, v in vars(ap.parse_args()).items()})
if not cfg.base_model: ap.error('--base-model is required')
step_check_base(cfg)
gen = step_download(cfg)
step_synthesize(cfg, gen)
step_features(cfg)
ck = step_train(cfg)
step_package(cfg, ck)
