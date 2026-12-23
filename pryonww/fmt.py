"""Readers/writers for the file formats of a "DNNRT + Kaldi keyword HMM" Pryon model set.

Formats (all reverse-engineered from model sets found on devices; no vendor code or data is included here):

dnn_quantized.mlp   Kaldi-style binary token stream, b"\\0B" header.
                    <dnnversion> i32, <graph> "[ ... ] ", then per component: <component> NAME <type> ...
                    <shim>/<sigmoid>/<softmax>:  i32 in, i32 out
                    <fast_affinetransform>:      i32 out, i32 in, f32 a (input scale), f32 b (output scale),
                                                 5 x u64 (out, in, in_pad, out, in_pad),
                                                 int16 W[out][in_pad], int32 bias[out]
                                                 y = (W_q . round(x * a) + bias_q) * b
                    <affinetransform>:           i32 out, i32 in, FM matrix, FV vector (float)
*.mat / *.cmvn      Kaldi binary float matrix (b"\\0B" "FM " rows cols data).  CMVN stats: 2 x (D+1).
*.hclg.pfst         "std-pryon-const-fst": 128-byte magic, [ver, 19, nstates, start],
                    nstates x (f32 final, u32 n_input_eps, u32 n_arcs), tag 19 + (nstates+1) u32 arc offsets,
                    tag 19 + narcs x (u32 ilabel = transition id, u32 olabel = word id, f32 weight, u32 next state).
"""
import struct
import numpy as np


class _Reader:
    def __init__(self, b, pos=0):
        self.b, self.p = b, pos

    def tok(self):
        e = self.b.index(b' ', self.p)
        t = self.b[self.p:e].decode()
        self.p = e + 1
        return t

    def _basic(self, fmt, size_byte):
        if self.b[self.p] != size_byte:
            raise ValueError(f'unexpected size byte {self.b[self.p]:#x} at {self.p}')
        v = struct.unpack_from('<' + fmt, self.b, self.p + 1)[0]
        self.p += 1 + struct.calcsize(fmt)
        return v

    def i32(self): return self._basic('i', 4)
    def f32(self): return self._basic('f', 4)
    def u64(self): return self._basic('Q', 0xf8)

    def raw(self, dtype, n):
        a = np.frombuffer(self.b, dtype=dtype, count=n, offset=self.p).copy()
        self.p += a.nbytes
        return a

    def fmat(self):
        if self.tok() != 'FM': raise ValueError('expected FM')
        r, c = self.i32(), self.i32()
        return self.raw('<f4', r * c).reshape(r, c)

    def fvec(self):
        if self.tok() != 'FV': raise ValueError('expected FV')
        return self.raw('<f4', self.i32())


class _Writer:
    def __init__(self):
        self.parts = [b'\0B']

    def tok(self, t): self.parts.append(t.encode() + b' ')
    def i32(self, v): self.parts.append(b'\x04' + struct.pack('<i', v))
    def f32(self, v): self.parts.append(b'\x04' + struct.pack('<f', v))
    def u64(self, v): self.parts.append(b'\xf8' + struct.pack('<Q', v))
    def raw(self, a, dtype): self.parts.append(np.ascontiguousarray(a, dtype=dtype).tobytes())

    def fmat(self, m):
        self.tok('FM'); self.i32(m.shape[0]); self.i32(m.shape[1]); self.raw(m, '<f4')

    def fvec(self, v):
        self.tok('FV'); self.i32(len(v)); self.raw(v, '<f4')

    def bytes(self): return b''.join(self.parts)


def read_mlp(path):
    """Network as {'version', 'graph', 'components': [{'name', 'type', ...}]}."""
    b = open(path, 'rb').read()
    if b[:2] != b'\0B': raise ValueError(f'{path}: not a binary DNNRT file')
    r = _Reader(b, 2)
    if r.tok() != '<dnnversion>': raise ValueError('missing <dnnversion>')
    net = {'version': r.i32(), 'components': []}
    if r.tok() != '<graph>': raise ValueError('missing <graph>')
    e = b.index(b'] ', r.p)
    net['graph'] = b[r.p:e + 2].decode()
    r.p = e + 2
    while r.p < len(b):
        if r.tok() != '<component>': raise ValueError(f'expected <component> at {r.p}')
        name, typ = r.tok(), r.tok()
        c = {'name': name, 'type': typ}
        if typ in ('<shim>', '<sigmoid>', '<softmax>'):
            c['dims'] = (r.i32(), r.i32())
        elif typ == '<fast_affinetransform>':
            out, inp = r.i32(), r.i32()
            c['a'], c['b'] = r.f32(), r.f32()
            c['u64'] = [r.u64() for _ in range(5)]
            o, i, ipad, o2, ipad2 = c['u64']
            if (o, i, o2, ipad2) != (out, inp, out, ipad): raise ValueError(f'{name}: inconsistent dims')
            c['W'] = r.raw('<i2', out * ipad).reshape(out, ipad)
            c['bias'] = r.raw('<i4', out)
        elif typ == '<affinetransform>':
            out, inp = r.i32(), r.i32()
            c['W'] = r.fmat(); c['bias'] = r.fvec()
        else:
            raise ValueError(f'unsupported component type {typ}')
        net['components'].append(c)
    return net


def write_mlp(net):
    w = _Writer()
    w.tok('<dnnversion>'); w.i32(net['version'])
    w.tok('<graph>'); w.parts.append(net['graph'].encode())
    for c in net['components']:
        w.tok('<component>'); w.tok(c['name']); w.tok(c['type'])
        t = c['type']
        if t in ('<shim>', '<sigmoid>', '<softmax>'):
            w.i32(c['dims'][0]); w.i32(c['dims'][1])
        elif t == '<fast_affinetransform>':
            w.i32(c['W'].shape[0]); w.i32(c['u64'][1]); w.f32(c['a']); w.f32(c['b'])
            for v in c['u64']: w.u64(v)
            w.raw(c['W'], '<i2'); w.raw(c['bias'], '<i4')
        elif t == '<affinetransform>':
            w.i32(c['W'].shape[0]); w.i32(c['W'].shape[1]); w.fmat(c['W']); w.fvec(c['bias'])
    return w.bytes()


def read_kaldi_fmat(path):
    b = open(path, 'rb').read()
    if b[:2] != b'\0B': raise ValueError(f'{path}: not a Kaldi binary matrix')
    return _Reader(b, 2).fmat()


def cmvn_mean_std(path):
    """Mean and std per dimension from Kaldi CMVN stats (2 x (D+1): sums+count, sums of squares)."""
    m = read_kaldi_fmat(path)
    n = m[0, -1]
    mean = m[0, :-1] / n
    std = np.sqrt(np.maximum(m[1, :-1] / n - mean ** 2, 1e-8))
    return mean.astype(np.float64), std.astype(np.float64)


def read_pfst(path):
    """Pryon const FST as {'start', 'final': [..], 'arcs': [[(ilabel, olabel, weight, next), ...] per state]}."""
    b = open(path, 'rb').read()
    if not b.startswith(b'std-pryon-const-fst'): raise ValueError(f'{path}: not a std-pryon-const-fst')
    p = 128
    _ver, tag, n, start = struct.unpack_from('<4I', b, p); p += 16
    states = [struct.unpack_from('<fII', b, p + 12 * i) for i in range(n)]; p += 12 * n

    def section(p):
        while struct.unpack_from('<I', b, p)[0] != 19: p += 4
        _, m, _ = struct.unpack_from('<3I', b, p)
        return m, (p + 12 + 15) // 16 * 16

    m, p = section(p)
    off = struct.unpack_from(f'<{m}I', b, p); p += 4 * m
    na, p = section(p)
    arcs = [struct.unpack_from('<IIfI', b, p + 16 * i) for i in range(na)]
    return {'start': start, 'final': [s[0] for s in states],
            'arcs': [arcs[off[s]:off[s + 1]] for s in range(n)]}


def read_transition_model(path):
    """Kaldi text TransitionModel: list of (phone, hmm_state, pdf) triples, in transition-state order."""
    txt = open(path).read()
    if '<Triples>' not in txt: raise ValueError(f'{path}: no <Triples> (binary final.mdl is not supported)')
    toks = txt.split('<Triples>')[1].split('</Triples>')[0].split()
    n = int(toks[0]); vals = list(map(int, toks[1:1 + 3 * n]))
    return [tuple(vals[3 * i:3 * i + 3]) for i in range(n)]


def read_symbols(path):
    """Kaldi symbol table 'name id' -> {name: id}."""
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 2: out[p[0]] = int(p[1])
    return out
