"""Repeat the reversal count with dense sentence embeddings (optional, needs numpy).

Titles, abstracts and masked sentences are embedded separately, so each field
vector stays fixed as w varies and the three-reversal bound still applies.
The vectors were computed once on a Kaggle GPU with sentence-transformers (kaggle/embed.py)
and cached in embeddings-cache.npz; without the cache this script runs the same encoder.
"""
from collections import Counter
from itertools import combinations
import json

import numpy as np

from batas_pembalikan import reversals
from controls import fit_titles, title_overlap
from experiment import OUT, BASE, bootstrap, documents
from semua_pasangan import candidates, contexts
from sensitivitas_bobot import margin, sign

MODEL = 'BAAI/bge-small-en-v1.5'
CACHE = BASE / 'embeddings-cache.npz'
WITNESS = ('https://aclanthology.org/2021.acl-long.542/', '55', '4')


def load_pairs():
    papers = []
    for part in range(1, 9):
        for paper in documents([part]):
            cand = candidates(paper)
            records = [(k, s, t, a) for (k, _, t, a), (_, s) in zip(cand, contexts(paper))]
            pairs = [(x, y) for x, y in combinations(records, 2)
                     if x[0] != y[0] and x[2].lower() != y[2].lower()]
            if pairs:
                papers.append((part, paper['Url'], pairs))
    return papers


def embed(texts):
    if CACHE.exists():
        data = np.load(CACHE, allow_pickle=False)
        if list(data['texts']) == texts:
            return data['vectors'].astype(np.float64)
    from sentence_transformers import SentenceTransformer
    vectors = SentenceTransformer(MODEL).encode(texts, batch_size=256, normalize_embeddings=True)
    np.savez(CACHE, texts=np.array(texts), vectors=vectors.astype(np.float32))
    return vectors.astype(np.float64)


def run():
    titles = fit_titles()
    unseen = Counter()
    papers = load_pairs()
    texts = sorted({x for _, _, pairs in papers for pair in pairs for r in pair for x in r[1:]})
    index = {t: i for i, t in enumerate(texts)}
    E = embed(texts)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    vec = lambda s: E[index[s]]
    weights = [i/100 for i in range(101)]
    counts, bins, hits = Counter(), Counter(), [0] * len(weights)
    common, common_hits, strips = Counter(), [0]*101, []  # parts 2-8, the pairs used in robustness.py
    rows_by_paper, witness, min_q = [], None, 1.0
    for part, url, pairs in papers:
        paper_hits = Counter()
        for (k1, s1, t1, a1), (k2, s2, t2, a2) in pairs:
            v = vec(s1) - vec(s2)
            rows = tuple(tuple(float(x) for x in (v @ vec(t), v @ vec(a), vec(t) @ vec(t),
                                                  2 * vec(t) @ vec(a), vec(a) @ vec(a)))
                         for t, a in ((t1, a1), (t2, a2)))
            # Smallest squared norm of t + w a on [0, 1]; the bound needs it nonzero.
            for _, _, r, s, u in rows:
                w = min(1.0, max(0.0, -s / (2*u)))
                min_q = min(min_q, r + s*w + u*w*w)
            roots = reversals(rows)
            counts[len(roots)] += 1
            for x in roots:
                bins[min(int(x*20), 19)] += 1
            if part > 1:
                common[len(roots)] += 1
                if title_overlap(titles,t1,t2) == 0:
                    unseen.update(pairs=1, unstable=int(bool(roots)),
                                  hits_02=int(margin(rows,.2)>1e-12),
                                  bisector_hits=int(margin(rows,1)>1e-12))
                if roots:
                    strips.append([sign(margin(rows, roots[0]/2)), *roots])
            for i, w in enumerate(weights):
                hit = margin(rows, w) > 1e-12
                if part > 1:
                    common_hits[i] += hit
                hits[i] += hit
                paper_hits[i] += hit
            if (url, k1, k2) == WITNESS:
                witness = dict(roots=roots, margins=[margin(rows, w) for w in (0, .2, 1)])
        rows_by_paper.append((part, len(pairs), paper_hits))
    total = sum(counts.values())
    assert total == 44923 and len(rows_by_paper) == 6932
    best = max(range(len(weights)), key=lambda i: hits[i])
    deltas = [(h[20] - h[100]) / n for _, n, h in rows_by_paper]
    assert sum(common.values()) == 39967
    assert unseen["pairs"] == 14076
    subset = dict(unseen=unseen, reversals=common, hits_at_02=common_hits[20], bisector_hits=common_hits[100],
                  grid_best=dict(weight=common_hits.index(max(common_hits))/100, hits=max(common_hits)))
    summary = dict(model=MODEL, texts=len(texts), pairs=total, reversals=counts,
                   reversal_bins={(i+.5)/20: bins[i] for i in range(20)},
                   hits={w: hits[i] for i, w in ((0, 0), (20, .2), (100, 1))},
                   best=dict(weight=weights[best], hits=hits[best]),
                   macro={w: float(np.mean([h[i]/n for _, n, h in rows_by_paper]))
                          for i, w in ((0, 0), (20, .2), (100, 1))},
                   **{'bobot 0.2 minus bobot 1': bootstrap(deltas)},
                   min_squared_norm=min_q, witness=witness, parts_2_8=subset)
    (OUT / 'strips-embedding.json').write_text(json.dumps(strips) + '\n')
    report = json.dumps(summary, indent=2, sort_keys=True)
    (OUT / 'embedding.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    run()
