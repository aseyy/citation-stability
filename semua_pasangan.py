"""Uji ketahanan hasil pada semua pasangan yang memenuhi syarat dalam tiap artikel.
Jalankan python3 semua_pasangan.py.
Data dari Kobayashi dkk. (2022), https://github.com/citation-minami-lab/acl-citation-dataset
"""
from collections import Counter
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
import re
from statistics import mean
from zipfile import ZipFile

from cek_sitasi import dot, get_pair, vector

METHODS = ('judul', 'bobot 0.2', 'bobot 1', 'norma disamakan')


def candidates(paper):
    """Pertahankan filter dari get_pair, tetapi teruskan hingga akhir artikel."""
    for sentence, ids, n in zip(paper['Sentences'], paper['CitedPaperIndexList'],
                                paper['CitedNumberList']):
        if n != 1 or len(ids) != 1:
            continue
        key = str(ids[0])
        title = paper['CitedPaperTitle'].get(key)
        abstract = paper['CitedPaperText'].get(key)
        text, removed = re.subn(r'%cite\{.*?\}%', ' ', sentence, flags=re.S)
        if not title or not abstract or removed != 1 or '%cite' in text:
            continue
        q = vector(text)
        if q and vector(title):
            yield key, q, title, abstract


def contexts(paper):
    """Masked sentence text for each record that candidates() keeps, in the same order."""
    kept = [c[0] for c in candidates(paper)]
    out = []
    for sentence, ids, n in zip(paper['Sentences'], paper['CitedPaperIndexList'],
                                paper['CitedNumberList']):
        if n != 1 or len(ids) != 1:
            continue
        key = str(ids[0])
        text, removed = re.subn(r'%cite\{.*?\}%', ' ', sentence, flags=re.S)
        if (paper['CitedPaperTitle'].get(key) and paper['CitedPaperText'].get(key)
                and removed == 1 and '%cite' not in text and re.search('[a-z]', text.lower())
                and re.search('[a-z]', paper['CitedPaperTitle'][key].lower())):
            out.append((key, ' '.join(text.split())))
    assert [k for k, _ in out] == kept
    return out


def document(title, abstract, method):
    t = Counter(re.findall(r'[a-z]+', title.lower()))
    a = Counter(re.findall(r'[a-z]+', abstract.lower()))
    if method == 'norma disamakan':
        # Arah t + (||t||/||a||)a sama dengan arah t/||t|| + a/||a||.
        weight = sqrt(dot(t, t) / dot(a, a)) if a else 0
    else:
        weight = {'judul': 0, 'bobot 0.2': 0.2, 'bobot 1': 1}[method]
    if weight:
        for word, count in a.items():
            t[word] += weight * count
    norm = sqrt(dot(t, t))
    return {word: value / norm for word, value in t.items()}


def correct_count(pairs, method):
    cache = {}
    count = 0
    for (i, x, t, a), (j, y, u, b) in pairs:
        for key, title, abstract in ((i, t, a), (j, u, b)):
            if key not in cache:
                cache[key] = document(title, abstract, method)
        r, s = cache[i], cache[j]
        gap = (dot(x, r) + dot(y, s)) - (dot(x, s) + dot(y, r))
        count += gap > 1e-12  # Seri tetap masuk penyebut.
    return count


def report(rows):
    total = sum(n for n, _ in rows)
    print('Makalah', len(rows), 'pasangan', total)
    for method in METHODS:
        micro = sum(hits[method] for _, hits in rows) / total
        macro = mean(hits[method] / n for n, hits in rows)
        print(method, f'per pasangan {micro:.4%}, rata-rata per makalah {macro:.4%}')


if __name__ == '__main__':
    rows = []
    with ZipFile(Path(__file__).with_name('ACL-Citation-Dataset.zip')) as archive:
        for part in range(1, 9):
            with archive.open(f'acl-citation-dataset-main/data/aclDataset-{part}.json') as file:
                for paper in json.load(file):
                    pairs = [(a, b) for a, b in combinations(candidates(paper), 2)
                             if a[0] != b[0] and a[2].lower() != b[2].lower()]
                    if not pairs:
                        continue
                    assert list(pairs[0]) == get_pair(paper)
                    rows.append((len(pairs), {m: correct_count(pairs, m) for m in METHODS}))
            if part == 1:
                pilot_size = len(rows)
    print('Semua bagian')
    report(rows)
    print('Bagian 2–8')
    report(rows[pilot_size:])
