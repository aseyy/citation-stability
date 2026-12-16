"""Replikasi aturan pilot pada delapan bagian ACL Citation Dataset, tanpa pelatihan.
Jalankan python3 validasi_sitasi.py.
"""
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from cek_sitasi import evaluate, get_pair
from sensitivitas_bobot import coefficients, crossings, margin, sign


def summarize(papers):
    stats = Counter()
    for paper in papers:
        pair = get_pair(paper)
        if not pair:
            continue
        coefs = coefficients(pair)
        for w in (0, 1):
            result = {-1: 'keliru', 0: 'seri', 1: 'tepat'}[sign(margin(coefs, w))]
            assert result == evaluate(pair, bool(w))
            stats[f'tepat untuk α={w}'] += int(result == 'tepat')
        roots = list(crossings(coefs, steps=1000))
        stats['kasus'] += 1
        stats[f'{len(roots)} pembalikan'] += 1
        stats['minimal satu pembalikan'] += bool(roots)
        start, end = sign(margin(coefs, 0)), sign(margin(coefs, 1))
        stats['keliru ke tepat'] += (start, end) == (-1, 1)
        stats['tepat ke keliru'] += (start, end) == (1, -1)
        stats['tepat untuk α=0.2'] += margin(coefs, 0.2) > 1e-12
        if len(roots) > 1:
            print(paper.get('Url') or paper['Title'], [round(r, 7) for r in roots])
    return stats


if __name__ == '__main__':
    extra = Counter()
    with ZipFile(Path(__file__).with_name('ACL-Citation-Dataset.zip')) as source:
        for part in range(1, 9):
            with source.open(f'acl-citation-dataset-main/data/aclDataset-{part}.json') as file:
                stats = summarize(json.load(file))
            if part == 1:
                pilot = stats
            else:
                extra.update(stats)
    for label, stats in [('Pilot', pilot), ('Bagian 2–8', extra), ('Gabungan', pilot + extra)]:
        print(label, dict(stats))
