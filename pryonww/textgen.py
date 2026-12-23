"""Text for the negative clips: phonetic look-alikes of the wake phrase, and general speech.

Uses the CMU Pronouncing Dictionary through the `pronouncing` package, and word frequencies from `wordfreq`
(both installed at runtime; without wordfreq, words are drawn from the whole dictionary, which is mostly names).
"""
import random, re

_CMU = None


def _cmu():
    global _CMU
    if _CMU is None:
        import pronouncing
        pronouncing.init_cmu()
        entries = {}
        for w, ph in pronouncing.pronunciations:
            if re.fullmatch(r"[a-z]+", w) and w not in entries:
                entries[w] = tuple(re.sub(r'\d', '', p) for p in ph.split())
        _CMU = entries
    return _CMU


_FREQ = None


def _common(n=25000):
    """The n most frequent English words that have a pronunciation (falls back to all dictionary words)."""
    global _FREQ
    if _FREQ is None:
        cmu = _cmu()
        try:
            from wordfreq import top_n_list
            _FREQ = [w for w in top_n_list('en', n * 2) if w in cmu][:n]
        except ImportError:
            _FREQ = list(cmu)
    return _FREQ


def phonemes(word):
    return _cmu().get(word.lower())


def _edit(a, b, cap):
    if abs(len(a) - len(b)) > cap: return cap + 1
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        if min(cur) > cap: return cap + 1
        prev = cur
    return prev[-1]


def neighbours(word, max_dist=2, limit=300):
    """Real words whose pronunciation is 1..max_dist phoneme edits away (closest first)."""
    target = phonemes(word)
    if not target: return []
    cap = 1 if len(target) <= 3 else max_dist
    out = []
    for w, ph in _cmu().items():
        if w == word.lower() or len(w) < 2: continue
        d = _edit(target, ph, cap)
        if 1 <= d <= cap: out.append((d, w))
    rank = {w: i for i, w in enumerate(_common())}
    out.sort(key=lambda dw: (dw[0], rank.get(dw[1], 10 ** 6)))   # closest first, common words before rare ones
    return [w for _, w in out[:limit]]


def adversarial_phrases(phrase, n, seed=0):
    """Phrases that sound like the wake phrase but are not it: word swaps with phonetic neighbours and partial phrases."""
    rng = random.Random(seed)
    words = phrase.lower().split()
    nb = {w: neighbours(w, limit=80) for w in words}
    missing = [w for w in words if not phonemes(w)]
    vocab = _common(10000)
    out = set()
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        mode = rng.random()
        if mode < 0.65 and any(nb.values()):          # swap 1+ words for look-alikes
            cand = [rng.choice(nb[w]) if nb[w] and (rng.random() < 0.6 or i == k) else w
                    for k in [rng.randrange(len(words))] for i, w in enumerate(words)]
        elif mode < 0.85 and len(words) > 1:           # partial phrase, sometimes with a filler word
            i = rng.randrange(len(words))
            cand = [words[i]] if rng.random() < 0.5 else ([rng.choice(vocab), words[i]] if rng.random() < 0.5
                                                           else [words[i], rng.choice(vocab)])
        else:                                          # a look-alike of one word, embedded in other words
            w = rng.choice(words)
            core = rng.choice(nb[w]) if nb[w] else w
            cand = [rng.choice(vocab) for _ in range(rng.randint(0, 2))] + [core] + \
                   [rng.choice(vocab) for _ in range(rng.randint(0, 2))]
        s = ' '.join(cand)
        if phrase.lower() in s: continue
        out.add(s)
    return sorted(out), missing


def general_phrases(n, seed=1, min_words=2, max_words=9):
    """Random word sequences: general speech for the model to stay quiet on."""
    rng = random.Random(seed)
    vocab = _common(20000)
    return [' '.join(rng.choice(vocab) for _ in range(rng.randint(min_words, max_words))) for _ in range(n)]
