"""Uji pemasangan dua sitasi. Python 3, tanpa paket tambahan.
Data CC BY 4.0, Kobayashi dkk. (2022), https://github.com/citation-minami-lab/acl-citation-dataset
Pakai berkas ZIP repositori asli di direktori skrip. Hanya bagian pertama untuk uji awal.
"""
from collections import Counter
import json
from math import sqrt
from pathlib import Path
import re
from zipfile import ZipFile

def vector(s):
    counts = Counter(re.findall(r'[a-z]+', s.lower()))
    length = sqrt(sum(x*x for x in counts.values()))
    return {w: x/length for w, x in counts.items()}

def dot(a, b):
    return sum(x * b.get(w, 0) for w, x in a.items())

def get_pair(paper):
    picked = []
    for s, ids, n in zip(paper['Sentences'], paper['CitedPaperIndexList'], paper['CitedNumberList']):
        if n != 1 or len(ids) != 1:
            continue
        key = str(ids[0])
        title = paper['CitedPaperTitle'].get(key)
        abstract = paper['CitedPaperText'].get(key)
        if not title or not abstract:
            continue
        clean, removed = re.subn(r'%cite\{.*?\}%', ' ', s, flags=re.S)
        q = vector(clean)
        if removed != 1 or '%cite' in clean or not q or not vector(title):
            continue
        if picked and (key == picked[0][0] or title.lower() == picked[0][2].lower()):
            continue
        picked.append((key, q, title, abstract))
        if len(picked) == 2:
            return picked

def evaluate(pair, use_abstract):
    # Urutan asli dipakai untuk menghitung selisih terhadap urutan tertukar.
    # Skor hanya melihat teks, tanpa nama penulis dari penanda, ID, atau nomor urut.
    (_, a, ta, aa), (_, b, tb, ab) = pair
    u = vector(ta + ' ' + aa if use_abstract else ta)
    v = vector(tb + ' ' + ab if use_abstract else tb)
    margin = (dot(a,u) + dot(b,v)) - (dot(a,v) + dot(b,u))
    return 'seri' if abs(margin) < 1e-12 else ('tepat' if margin > 0 else 'keliru')

def pilot_pairs():
    with ZipFile(Path(__file__).with_name('ACL-Citation-Dataset.zip')) as data:
        papers = json.loads(data.read('acl-citation-dataset-main/data/aclDataset-1.json'))
    return [pair for paper in papers if (pair := get_pair(paper))]


if __name__ == '__main__':
    pairs = pilot_pairs()
    print('Pasangan layak:', len(pairs))
    for use_abstract in (False, True):
        result = Counter(evaluate(pair, use_abstract) for pair in pairs)
        print('Judul + abstrak' if use_abstract else 'Judul', dict(result), f"{result['tepat']/len(pairs):.1%} tepat dari semua pasangan")
