"""Cari pembalikan skor kosinus dari polinom pada [0,1], tanpa grid bobot.
Kandidat akar dihitung numerik. Bukti batas jumlah akar terpisah dari eksperimen.
Data dari Kobayashi dkk. (2022), https://github.com/citation-minami-lab/acl-citation-dataset
"""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

from semua_pasangan import candidates
from sensitivitas_bobot import coefficients, margin, sign


def polynomial(rows):
    """P = N1^2 Q2 - N2^2 Q1. Urutan koefisien mulai pangkat nol."""
    result = [0.0] * 5
    for factor, (p, q, *_), (_, _, r, s, u) in (
        (1, rows[0], rows[1]), (-1, rows[1], rows[0])
    ):
        for i, v in enumerate((p*p, 2*p*q, q*q)):
            for j, w in enumerate((r, s, u)):
                result[i+j] += factor * v * w
    return result


def value(poly, x):
    y = 0.0
    for c in reversed(poly):
        y = y*x + c
    return y


def cuts(poly):
    """Bagi di akar turunan, lalu cari akar di tiap interval monoton.
    Semua titik pembagi dipertahankan untuk menangani akar berulang.
    """
    while poly and poly[-1] == 0:
        poly = poly[:-1]
    if len(poly) <= 1:
        return []
    if len(poly) == 2:
        x = -poly[0]/poly[1]
        return [x] if 0 < x < 1 else []
    critical = cuts([i*poly[i] for i in range(1, len(poly))])
    result = list(critical)
    for lo, hi in zip([0.0]+critical, critical+[1.0]):
        left = value(poly, lo)
        if left*value(poly, hi) >= 0:
            continue
        for _ in range(55):
            mid = (lo+hi)/2
            if left * value(poly, mid) > 0:
                lo = mid
            else:
                hi = mid
        result.append((lo+hi)/2)
    return sorted(set(result))


def reversals(rows):
    # Tambahkan nol pembilang untuk P identik nol atau akar bersamaan.
    points = [0.0, 1.0] + cuts(polynomial(rows))
    points.extend(-p/q for p,q,*_ in rows if q and 0 < -p/q < 1)
    points = sorted(set(points))
    roots = []
    last_sign = 0
    for lo, hi in zip(points, points[1:]):
        if hi-lo < 1e-12:
            continue
        x = (lo+hi)/2
        current = sign(margin(rows, x))
        if not current:
            continue
        if last_sign and current != last_sign:
            # Verifikasi perubahan tanda pada fungsi asli, buang akar semu.
            a, b = last_x, x
            for _ in range(50):
                m = (a+b)/2
                if last_sign*margin(rows, m) > 0:
                    a = m
                else:
                    b = m
            roots.append((a+b)/2)
        last_x, last_sign = x, current
    return roots


if __name__ == '__main__':
    first, all_pairs = Counter(), Counter()
    with ZipFile(Path(__file__).with_name('ACL-Citation-Dataset.zip')) as data:
        for part in range(1, 9):
            with data.open(f'acl-citation-dataset-main/data/aclDataset-{part}.json') as file:
                for paper in json.load(file):
                    seen = False
                    for a, b in combinations(candidates(paper), 2):
                        if a[0] == b[0] or a[2].lower() == b[2].lower():
                            continue
                        rows = coefficients((a,b))
                        roots = reversals(rows)
                        if not seen:
                            first[len(roots)] += 1
                            seen = True
                        all_pairs[len(roots)] += 1
                        if len(roots) >= 3:
                            print(paper.get('Url'), a[0], b[0], roots)
    print('Pasangan pertama per makalah', dict(sorted(first.items())))
    print('Semua pasangan', dict(sorted(all_pairs.items())))
