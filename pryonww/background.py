"""Background audio for augmentation, downloaded at runtime (nothing is bundled):

- Room impulse responses: MIT "Statistics of natural reverberation" survey (davidscripka/MIT_environmental_impulse_responses
  on Hugging Face; https://mcdermottlab.mit.edu/Reverb/IR_Survey.html), 270 short 16 kHz wavs.
- Noise / music / everyday sounds: AudioSet balanced-train shards (agkphysics/AudioSet on Hugging Face, CC BY 4.0),
  ~690 MB per shard, 500 ten-second clips each.
If downloads are skipped, synthetic noise is used instead (works, but real backgrounds give a more robust model).
"""
import io, os
from .netutil import fetch, fetch_json, Progress
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HF = 'https://huggingface.co'
RIR_REPO = 'davidscripka/MIT_environmental_impulse_responses'
AUDIOSET_SHARD = HF + '/datasets/agkphysics/AudioSet/resolve/main/data/bal_train/{:02d}.parquet'


def download_rirs(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tree = fetch_json(f'{HF}/api/datasets/{RIR_REPO}/tree/main/16khz')
    files = [t['path'] for t in tree if t['path'].endswith('.wav')]

    def get(p):
        fetch(f'{HF}/datasets/{RIR_REPO}/resolve/main/{p}', os.path.join(out_dir, os.path.basename(p)))
    print('room impulse responses:', flush=True)
    prog = Progress('files', total=len(files))
    with ThreadPoolExecutor(4) as ex:
        for i, _ in enumerate(ex.map(get, files), 1): prog.update(i)
    prog.close(len(files))
    print(f'{out_dir}: {len(os.listdir(out_dir))} impulse responses')


def download_audioset(out_dir, shards=(0,), keep_parquet=False):
    """Decode AudioSet clips to 16 kHz mono wavs in out_dir."""
    import pyarrow.parquet as pq
    os.makedirs(out_dir, exist_ok=True)
    for s in shards:
        pq_path = os.path.join(out_dir, f'audioset_{s:02d}.parquet')
        if not os.path.exists(pq_path + '.done'):
            print(f'background audio: AudioSet shard {s} (~690 MB, then decoding 500 clips)', flush=True)
            fetch(AUDIOSET_SHARD.format(s), pq_path, label=f'audioset_{s:02d}.parquet')
            t = pq.read_table(pq_path, columns=['video_id', 'audio'])
            n = 0
            rows = t.to_pylist(); prog = Progress('decoding', total=len(rows), unit='clips')
            for i, row in enumerate(rows, 1):
                prog.update(i)
                try:
                    x, sr = sf.read(io.BytesIO(row['audio']['bytes']), dtype='float32', always_2d=True)
                except Exception:
                    continue
                x = x.mean(1)
                if sr != 16000: x = resample_poly(x, 16000, sr)
                if len(x) < 16000: continue
                sf.write(os.path.join(out_dir, f'{row["video_id"]}.wav'), np.clip(x, -1, 1), 16000, subtype='PCM_16'); n += 1
            prog.close(len(rows))
            open(pq_path + '.done', 'w').write(str(n))
            if not keep_parquet: os.remove(pq_path)
    print(f'{out_dir}: {len([f for f in os.listdir(out_dir) if f.endswith(".wav")])} background clips')
