"""Retrain the keyword model's output layer (and its last hidden layer) for a new wake phrase.

The base network's lower layers stay frozen.  The keyword's HMM states (the pdfs of the base keyword, e.g. 6 units x
3 states) are re-learned as consecutive segments of the new phrase; everything else the model knows (speech /
non-speech, other spotters such as STOP) is kept by distillation: on every frame that is not part of the new keyword,
the target is the base model's own output with the keyword pdfs zeroed.
Keyword frame labels start as a uniform split of the speech span and are refined by forced alignment each epoch.
"""
import time, warnings
import numpy as np
import torch
import torch.nn.functional as Fn
from .basemodel import BaseModel
from .features import load_shard


def _qin(h):  # the runtime rounds each layer input to 1/2000; straight-through so gradients still flow
    return h + (torch.round(h * 2000) / 2000 - h).detach()


class Head(torch.nn.Module):
    def __init__(self, m: BaseModel, tune_last_hidden, dev):
        super().__init__()
        aff = m.affine_layers()
        t = lambda a: torch.tensor(a, device=dev)
        self.trunk = [tuple(map(t, BaseModel.dequant(c))) for c in aff[:-2]]
        W4, b4 = map(t, BaseModel.dequant(aff[-2]))
        W5, b5 = map(t, BaseModel.dequant(aff[-1]))
        self.W5s, self.b5s = W5, b5                      # base output layer = teacher
        self.kw = torch.tensor(m.kw_pdfs, device=dev)
        self.tune = tune_last_hidden
        self.W5 = torch.nn.Parameter(W5.clone()); self.b5 = torch.nn.Parameter(b5.clone())
        with torch.no_grad():  # all keyword states start equal (+ a little noise)
            self.W5[self.kw] = W5[self.kw].mean(0) + 0.01 * torch.randn_like(W5[self.kw])
            self.b5[self.kw] = b5[self.kw].mean()
        if tune_last_hidden:
            self.W4 = torch.nn.Parameter(W4.clone()); self.b4 = torch.nn.Parameter(b4.clone())
        else:
            self.W4f, self.b4f = W4, b4
        self.W4s, self.b4s = W4, b4

    def h3(self, x):
        h = x
        with torch.no_grad():
            for W, b in self.trunk: h = torch.sigmoid(_qin(h) @ W.T + b)
        return h

    def forward(self, x):
        h3 = self.h3(x)
        W4, b4 = (self.W4, self.b4) if self.tune else (self.W4f, self.b4f)
        h4 = torch.sigmoid(_qin(h3) @ W4.T + b4)
        return _qin(h4) @ self.W5.T + self.b5, h3

    @torch.no_grad()
    def teacher(self, h3):
        h4 = torch.sigmoid(_qin(h3) @ self.W4s.T + self.b4s)
        t = torch.softmax(_qin(h4) @ self.W5s.T + self.b5s, 1)
        t[:, self.kw] = 0
        return t / t.sum(1, keepdim=True)


def _uniform_labels(off, kind, kw, n, K):
    lab = np.full(n, -1, np.int16)
    for i in np.where(kind == 0)[0]:
        a, b = kw[i]; L = b - a + 1
        if L > 0: lab[off[i] + a: off[i] + b + 1] = np.minimum((np.arange(L) * K) // L, K - 1)
    return lab


@torch.no_grad()
def _realign(model, Xt, off, kind, kw, lab, K, margin, dev):
    """Forced Viterbi through the K keyword states (each >= 1 frame) inside the keyword span +/- margin frames."""
    changed = 0
    for i in np.where(kind == 0)[0]:
        a, b = kw[i]; n_i = off[i + 1] - off[i]
        a2, b2 = max(0, a - margin), min(n_i - 1, b + margin)
        logits, _ = model(Xt[off[i] + a2: off[i] + b2 + 1].to(dev).float())
        lp = torch.log_softmax(logits, 1)[:, model.kw].cpu().numpy()
        T = len(lp); NEG = -1e9
        D = np.full((T, K), NEG); B = np.zeros((T, K), np.int8)
        D[0, 0] = lp[0, 0]; B[0, 0] = 1
        for t in range(1, T):
            stay = D[t - 1].copy(); move = np.concatenate([[0.0], D[t - 1, :-1]])
            B[t] = move > stay; D[t] = np.maximum(stay, move) + lp[t]
        tend = int(np.argmax(D[:, -1])); path = np.full(T, -1); s = K - 1; t = tend
        while t >= 0:
            path[t] = s
            if B[t, s]:
                if s == 0: break
                s -= 1
            t -= 1
        new = np.full(n_i, -1, np.int16); new[a2:b2 + 1] = path
        changed += int((lab[off[i]:off[i + 1]] != new).sum()); lab[off[i]:off[i + 1]] = new
    return changed


def train(model_dir, shards, epochs=10, tune_last_hidden=True, realign_from=2, margin=10, lr=1e-3, batch=8192,
          device=None, seed=0):
    """shards: [(prefix, weight)].  Returns a checkpoint dict for package.build()."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    m = BaseModel(model_dir); K = len(m.kw_pdfs)
    model = Head(m, tune_last_hidden, dev)
    params = [model.W5, model.b5] + ([model.W4, model.b4] if tune_last_hidden else [])
    opt = torch.optim.Adam(params, lr=lr)
    data = []
    for prefix, w in shards:
        X, off, kind, kw = load_shard(prefix)
        data.append([X, off, kind, kw, _uniform_labels(off, kind, kw, len(X), K), w])
    print(f'training on {dev}: {sum(len(d[0]) for d in data):,} frames, {K} keyword states, '
          f'{"output + last hidden layer" if tune_last_hidden else "output layer only"}', flush=True)
    for ep in range(epochs):
        t0 = time.time(); tot = n = kwc = kwn = 0
        for si, (X, off, kind, kw, lab, sw) in enumerate(data):
            with warnings.catch_warnings():   # read-only memmap: batches are copied to the device, never written
                warnings.simplefilter('ignore', UserWarning)
                Xt = torch.from_numpy(np.asarray(X))
            if ep >= realign_from: _realign(model, Xt, off, kind, kw, lab, K, margin, dev)
            labt = torch.from_numpy(lab.astype(np.int64))
            perm = torch.randperm(len(Xt))
            for k in range(0, len(perm), batch):
                idx = perm[k:k + batch]
                xb = Xt[idx].to(dev, non_blocking=True).float(); y = labt[idx].to(dev)
                logits, h3 = model(xb)
                tgt = model.teacher(h3); msk = y >= 0
                if msk.any():
                    tgt[msk] = 0
                    tgt[msk, model.kw[y[msk]]] = 1.0
                loss = (-(tgt * torch.log_softmax(logits, 1)).sum(1)).mean() * sw
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(idx); n += len(idx)
                if msk.any():
                    kwc += (logits[msk][:, model.kw].argmax(1) == y[msk]).sum().item(); kwn += msk.sum().item()
            del Xt
        print(f'epoch {ep + 1}/{epochs}  loss {tot / n:.4f}  keyword-frame state accuracy {kwc / max(kwn, 1):.3f}  '
              f'({time.time() - t0:.0f} s)', flush=True)
    ck = {'W5': model.W5.detach().cpu(), 'b5': model.b5.detach().cpu()}
    if tune_last_hidden: ck.update(W4=model.W4.detach().cpu(), b4=model.b4.detach().cpu())
    return ck
