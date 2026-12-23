# Pryon custom wake word trainer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/echo-homebrew/pryon-wakeword-trainer/blob/main/train_custom_wakeword.ipynb)

Train your own wake word for an on-device **Pryon (Alexa native) keyword model set** in the older *DNNRT + Kaldi keyword HMM*
format (a model set folder with `pryon.manifest`, `pryon.config`, `kw.cfg.json`, `dnn_quantized.mlp`, `final.mdl`,
`phones.txt` and `*.hclg.pfst` graphs). The output is a model set folder that the device's own wake-word engine
loads, e.g. through [hassmic / echo-dot-assist](https://github.com/Gamer92000/echo-dot-assist) on a rooted Echo.

- **Colab:** click the badge above (choose a GPU runtime) and run the cells; the notebook clones this repository itself.
- **Jupyter:** `git clone https://github.com/echo-homebrew/pryon-wakeword-trainer.git` and open
  [`train_custom_wakeword.ipynb`](train_custom_wakeword.ipynb).
- **Local Jupyter:** run Jupyter from a virtual environment (`python3 -m venv .venv && .venv/bin/pip install jupyterlab`,
  then `.venv/bin/jupyter lab`), so the notebook's `%pip install` goes into that environment, not the system Python.
- **Command line:** `python train_wakeword.py --phrase "hey nova" --base-model stock_keyword_folder.zip --work work`

## What you need

1. **The stock keyword model set from your own device**, as a folder or zip. It is *not* part of this project and is
   not downloaded: it is the device vendor's licensed software. Extract it from hardware you own (on some Echo
   firmwares it is `/system/local/models/keyword/<locale>/<WORD>/`). Don't redistribute it, and treat trained
   outputs the same way - they contain weights derived from it.
2. A GPU is strongly recommended (Colab's free T4 works; defaults take roughly 30-60 min).

Everything else is downloaded at runtime and is not bundled:

| What | Source | Licence |
|---|---|---|
| Speech synthesis | [rhasspy/piper-sample-generator](https://github.com/rhasspy/piper-sample-generator) (git clone) + its `en_US-libritts_r-medium.pt` voice | MIT; uses `piper-tts` (GPL-3.0) and espeak-ng, run as a separate program |
| Pronunciations | CMU Pronouncing Dictionary via [`pronouncing`](https://pypi.org/project/pronouncing/) | BSD |
| Word frequencies | [`wordfreq`](https://pypi.org/project/wordfreq/) | Apache-2.0 code, CC BY-SA data |
| Recording widget runtime | [`anywidget`](https://pypi.org/project/anywidget/) | MIT |
| Room impulse responses | MIT reverberation survey ([HF mirror](https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses), [source](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html)) | see source |
| Background audio | [AudioSet](https://huggingface.co/datasets/agkphysics/AudioSet) balanced-train shard(s) | CC BY 4.0 |

## How it works

1. **Speech.** piper-sample-generator speaks the phrase (with varied punctuation for varied intonation),
   phonetically similar phrases ("hey sofa", "kay nova" for "hey nova") built from the CMU dictionary, and general
   speech, each clip in a different blended voice.
2. **Features.** Every clip is mixed over real background audio (or synthetic noise) at random levels, often with
   room reverb, and turned into the device's own front-end features. The front-end settings are read from the base
   model's `pryon.config` (log mel filterbank, running mean normalization, global CMVN, frame stacking), including
   two seconds of warm-up so the running normalizer is in the state it is on a live device.
3. **Training.** The base network's lower layers stay frozen. Its last hidden layer and output layer are retrained so
   the base keyword's HMM states (e.g. 6 units x 3 states) model consecutive segments of the new phrase. Keyword frame
   labels start as a uniform split and are refined by forced alignment. On every other frame, the target is the base
   model's own output with the keyword states removed, so speech/non-speech detection and other spotters (e.g. STOP)
   keep working.
4. **Packaging.** The base model set is copied, the keyword is renamed throughout (`phones.txt`, word table,
   `kw.cfg.json`, `op.cfg.json`, graph file names), the retrained layers are re-quantized into `dnn_quantized.mlp`,
   the base keyword's second-stage verifier is replaced by a pass-through, and the HMM accept threshold is set.

## Installing and tuning

- Copy the output folder to where your runtime looks for model sets (hassmic: `/data/local/hassmic/models/<name>-<locale>/`),
  make it readable, restart the runtime.
- The spotter fires when its score (`segmentation_score` in the engine's log) exceeds
  `hmm-thresholds.accept-threshold` of the first spotter in `kw.cfg.json` (default written: 2.5). Raise it for fewer
  false wakes, lower it for fewer misses; edit in place and restart - no retraining needed.
- The offline check printed after training is an emulation on held-out synthetic voices; its score scale differs from
  the device's. Judge the threshold on the device (e.g. with echo-dot-assist's `pryon_test` on recordings).
- Synthetic voices are a starting point; real recordings improve it a lot (next section).

## Your own recordings

Step 6 of the notebook shows a widget (built on [anywidget](https://anywidget.dev); works in Colab, JupyterLab,
Notebook 7 and VS Code) to **record** from the microphone or **upload** audio files (anything the browser can decode:
wav, mp3, m4a, ogg, webm, flac), **listen** to each clip and **delete** bad ones - add more at any time.

- **Positives**: people saying the phrase. A take with several repetitions separated by pauses is split automatically;
  single takes are trimmed. Aim for 30+ per person who will use it.
- **Negatives**: everyday audio without the phrase (talk, TV, music) - especially anything that false-triggers.
  Long recordings are fine; they are cut into 4-second pieces at training time.

Clips are stored as 16 kHz mono wavs in `work/user/positive` and `work/user/negative` (you can also put files there
yourself, or pass `--user-dir`). Each user positive is augmented `user_copies` times (default 15), user clips get loss
weight `user_weight` (default 3), and every 7th is held out: the final check then also reports recall on your own
voices. In code: `from pryonww.collect import Collector; Collector('work/user', phrase='hey nova')`.

## Limitations

- Only the DNNRT + Kaldi-HMM model-set format is supported, not newer TVM/ONNX ones.
- The phrase is learned within the base keyword's HMM topology; phrases of about 2-4 syllables fit best.
- The pass-through second stage means the HMM score alone decides; expect to tune the threshold.

## Layout

```
pryonww/fmt.py         file formats (.mlp network, Kaldi matrices, const FST, transition model)
pryonww/basemodel.py   load/check a base model set; front end and network emulation from its own config
pryonww/textgen.py     look-alike and general phrases (CMU dictionary + word frequencies)
pryonww/synth.py       piper-sample-generator setup and runs
pryonww/background.py  impulse responses and AudioSet downloads
pryonww/features.py    mixing/augmentation -> on-disk feature shards
pryonww/train.py       training
pryonww/package.py     writing the new model set
pryonww/evaluate.py    offline held-out check
pryonww/collect.py     record / upload / review widget for your own clips
pryonww/pipeline.py    the steps, used by the notebook and train_wakeword.py
```

No vendor code, model files or data are included; the file formats were documented by inspecting model sets.

## Author

[al-faheem](https://github.com/al-faheem). MIT licence, see [LICENSE](LICENSE).
