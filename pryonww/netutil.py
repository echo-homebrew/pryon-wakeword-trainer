"""Downloads with retries and a live progress line (flaky DNS / rate limits happen on shared runtimes such as Colab)."""
import os, sys, time, urllib.request


class Progress:
    """One self-updating line: works in Jupyter/Colab output and terminals."""
    def __init__(self, label, total=None, unit=''):
        self.label, self.total, self.unit, self.t0, self.last = label, total, unit, time.time(), 0

    def update(self, done, force=False):
        now = time.time()
        if not force and now - self.last < 0.5: return
        self.last = now
        if self.unit == 'MB':
            rate = done / max(now - self.t0, 1e-3) / 1e6
            msg = f'{done / 1e6:7.1f}' + (f' / {self.total / 1e6:.1f} MB ({100 * done / self.total:3.0f}%)' if self.total else ' MB') \
                  + f'  {rate:5.1f} MB/s'
        else:
            msg = f'{done}' + (f' / {self.total}' if self.total else '') + (f' {self.unit}' if self.unit else '')
        sys.stdout.write(f'\r  {self.label}: {msg}   '); sys.stdout.flush()

    def close(self, done=None):
        if done is not None: self.update(done, force=True)
        sys.stdout.write('\n'); sys.stdout.flush()


def fetch(url, dst, tries=6, label=None):
    if os.path.exists(dst) and os.path.getsize(dst) > 0: return dst
    tmp = dst + '.part'
    for k in range(tries):
        try:
            p = Progress(label, unit='MB') if label else None
            hook = (lambda blocks, bs, total: p.update(blocks * bs if total <= 0 else min(blocks * bs, total)) or
                    setattr(p, 'total', total if total > 0 else None)) if p else None
            urllib.request.urlretrieve(url, tmp, reporthook=hook)
            if p: p.close(os.path.getsize(tmp))
            os.replace(tmp, dst)
            return dst
        except Exception as e:
            if label: sys.stdout.write('\n')
            if k == tries - 1: raise RuntimeError(f'download failed: {url}: {e}') from e
            print(f'  retrying ({e})'); time.sleep(2 ** k)


def fetch_json(url, tries=6):
    import json
    for k in range(tries):
        try:
            return json.load(urllib.request.urlopen(url, timeout=60))
        except Exception as e:
            if k == tries - 1: raise RuntimeError(f'download failed: {url}: {e}') from e
            time.sleep(2 ** k)
