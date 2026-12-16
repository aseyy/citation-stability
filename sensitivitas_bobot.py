"""Eksperimen eksploratif pada bagian pertama ACL Citation Dataset.
Jalankan python3 sensitivitas_bobot.py dari direktori uji-sitasi.

"""
import re
from collections import Counter
from math import sqrt

from cek_sitasi import dot, evaluate, pilot_pairs

def coefficients(pair):
    """Simpan hasil kali titik agar pemindaian bobot tidak menghitung ulang teks."""
    (_, q1, t1, a1), (_, q2, t2, a2) = pair

    def terms(title, abstract):
        t, a = (Counter(re.findall(r'[a-z]+', s.lower())) for s in (title, abstract))
        return (dot(q1, t) - dot(q2, t), dot(q1, a) - dot(q2, a),
                dot(t, t), 2 * dot(t, a), dot(a, a))

    return terms(t1, a1), terms(t2, a2)

def margin(coefs, weight):
    """Jumlah cosine pasangan asli dikurangi jumlah cosine pasangan tertukar."""
    def score(row):
        p, q, r, s, u = row
        return (p + weight * q) / sqrt(r + weight * s + weight**2 * u)

    return score(coefs[0]) - score(coefs[1])

def sign(value):
    return int(value > 1e-12) - int(value < -1e-12)

def crossings(coefs, steps=1000):
    """Cari perubahan tanda dengan grid dan bagi dua. Akar berdekatan bisa terlewat."""
    previous = None
    for j in range(steps + 1):
        weight = j / steps
        current = sign(margin(coefs, weight))
        if current == 0:
            continue
        if previous is not None and current != previous:
            lo, hi = last, weight
            for _ in range(40):
                mid = (lo + hi) / 2
                if (margin(coefs, mid) > 0) == (previous > 0):
                    lo = mid
                else:
                    hi = mid
            yield (lo + hi) / 2
        previous, last = current, weight

if __name__ == '__main__':
    pairs = pilot_pairs()
    rows = [coefficients(pair) for pair in pairs]
    for pair, coefs in zip(pairs, rows):
        for w in (0, 1):
            status = {-1: 'keliru', 0: 'seri', 1: 'tepat'}[sign(margin(coefs, w))]
            assert status == evaluate(pair, bool(w))
    print('Bobot | tepat dari vektor t + αa | tepat dari interpolasi skor kedua ujung')
    for w in (0, 0.05, 0.1, 0.2, 0.5, 1):
        early = sum(sign(margin(c, w)) > 0 for c in rows)
        late = sum(sign((1-w)*margin(c, 0) + w*margin(c, 1)) > 0 for c in rows)
        print(w, early, late, sep=' | ')
    counts = Counter()
    for pair, coefs in zip(pairs, rows):
        roots = list(crossings(coefs))
        counts[len(roots)] += 1
        if len(roots) > 1:
            print('Perubahan berulang:', [p[2] for p in pair], roots)
            for w in (0, 0.5, 1):
                print('α =', w, 'margin =', round(margin(coefs, w), 7))
    print('Banyak perubahan tanda per kasus:', dict(sorted(counts.items())))
