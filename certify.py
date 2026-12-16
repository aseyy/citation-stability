"""Certify the numerically detected reversals with exact rational bounds.

For every pair with a detected reversal, the sign of M is enclosed at the two
endpoints and between consecutive roots, using integer word counts and rational
bounds on each square root. Alternating certified signs prove at least as many
reversals as reported. Certified endpoint signs fix the parity, and with the
bound of three this makes a reported count of two or three exact.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from math import isqrt
import re

from batas_pembalikan import reversals
from experiment import OUT, documents
from semua_pasangan import candidates, contexts
from sensitivitas_bobot import coefficients, margin

SCALE = 10**30


def counts(text):
    return Counter(re.findall(r'[a-z]+', text.lower()))


def idot(a, b):
    return sum(x * b.get(w, 0) for w, x in a.items())


def root_bounds(x):
    """Rationals lo <= sqrt(x) < hi for a nonnegative rational x."""
    lo = Fraction(isqrt(x.numerator * SCALE**2 // x.denominator), SCALE)
    hi = Fraction(isqrt(-(-x.numerator * SCALE**2 // x.denominator)) + 1, SCALE)
    return lo, hi


def enclose(data, w):
    """Interval containing M(w) for a rational w in [0, 1]."""
    (n1, n2), refs = data
    parts = []
    for p1, q1, p2, q2, r, s, u in refs:
        x, y, size = p1 + w*q1, p2 + w*q2, r + w*s + w*w*u  # x, y >= 0 for counts
        lo1, hi1 = root_bounds(n1 * size)
        lo2, hi2 = root_bounds(n2 * size)
        parts.append((x/hi1 - y/lo2, x/lo1 - y/hi2))
    (a, b), (c, d) = parts
    return a - d, b - c


def certified_sign(data, w):
    lo, hi = enclose(data, Fraction(w))
    return 1 if lo > 0 else -1 if hi < 0 else 0


def integer_data(pair):
    (_, s1, t1, a1), (_, s2, t2, a2) = pair
    x, y = counts(s1), counts(s2)
    refs = []
    for title, abstract in ((t1, a1), (t2, a2)):
        t, a = counts(title), counts(abstract)
        refs.append((idot(x, t), idot(x, a), idot(y, t), idot(y, a),
                     idot(t, t), 2*idot(t, a), idot(a, a)))
    return (idot(x, x), idot(y, y)), refs


def run():
    lower, exact, tested = Counter(), Counter(), Counter()
    for paper in documents():
        records = list(zip(candidates(paper), contexts(paper)))
        for (a, sa), (b, sb) in combinations(records, 2):
            if a[0] == b[0] or a[2].lower() == b[2].lower():
                continue
            rows = coefficients((a, b))
            roots = reversals(rows)
            if not roots:
                continue
            k = len(roots)
            tested[k] += 1
            data = integer_data(((a[0], sa[1], a[2], a[3]), (b[0], sb[1], b[2], b[3])))
            lo, hi = enclose(data, Fraction(roots[0]/2))
            assert lo - 1e-9 <= margin(rows, roots[0]/2) <= hi + 1e-9  # same pair, same margin
            points = [r/2 for r in roots[:1]] + [(x+y)/2 for x, y in zip(roots, roots[1:])] + [(roots[-1]+1)/2]
            signs = [certified_sign(data, w) for w in points]
            if 0 not in signs and all(x != y for x, y in zip(signs, signs[1:])):
                lower[k] += 1
                ends = certified_sign(data, 0), certified_sign(data, 1)
                # An even count with the bound of three forces exactly two.
                if k >= 2 and 0 not in ends and (ends[0] != ends[1]) == (k % 2 == 1):
                    exact[k] += 1
    report = json.dumps(dict(tested=tested, at_least_reported=lower, exact=exact), indent=2, sort_keys=True)
    (OUT / 'certificates.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    run()
