"""Reproduce the paper from the unmodified ACL Citation Dataset, Python 3.10+."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from math import isqrt, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles
from zipfile import ZipFile

from batas_pembalikan import reversals
from sensitivitas_bobot import coefficients, margin, sign
from semua_pasangan import candidates, correct_count, METHODS

BASE = Path(__file__).resolve().parent
OUT = BASE / 'results'


def macro(rows):
    return mean(hits / n for n, hits in rows)


def near_change(roots, center, radius):
    """Any reversal strictly inside the window, allowing for roundoff at its edges."""
    return any(abs(x-center) < radius-1e-12 for x in roots)


def spearman(xs, ys):
    def rank(v):
        ordered = sorted(range(len(v)), key=v.__getitem__)
        ranks = [0] * len(v)
        start = 0
        while start < len(v):
            end = start+1
            while end < len(v) and v[ordered[end]] == v[ordered[start]]:
                end += 1
            for i in ordered[start:end]:
                ranks[i] = (start+end-1)/2
            start = end
        return ranks
    rx, ry, m = rank(xs), rank(ys), (len(xs)-1)/2
    denominator = sqrt(sum((a-m)**2 for a in rx) * sum((b-m)**2 for b in ry))
    return sum((a-m)*(b-m) for a, b in zip(rx, ry)) / denominator


def certified_signs():
    """Outward rational bounds for the fixed witness at w = i/10."""
    def bounds(n):
        scale = 10**12
        k = isqrt(n * scale**2)
        return Fraction(k, scale), Fraction(k+1, scale)

    def score(a, b, c):
        p, q = bounds(29*c)
        r, s = bounds(10*c)
        return a/q - b/r, a/p - b/s

    result = []
    for i in (0, 1, 2, 10):
        lo1, hi1 = score(30+22*i, 8*i, 600+180*i+220*i*i)
        lo2, hi2 = score(20+24*i, 7*i, 300+80*i+300*i*i)
        result.append(1 if lo1 > hi2 else -1 if hi1 < lo2 else 0)
    return result


def documents(parts=range(1, 9)):
    with ZipFile(BASE / 'ACL-Citation-Dataset.zip') as z:
        for i in parts:
            with z.open(f'acl-citation-dataset-main/data/aclDataset-{i}.json') as f:
                yield from json.load(f)


def bootstrap(deltas):
    """Resample whole papers. Each entry is one paired paper-level difference."""
    rng = Random(2123)
    n = len(deltas)
    samples = sorted(sum(rng.choices(deltas, k=n))/n for _ in range(2000))
    return [samples[49], samples[1949]]


def run():
    OUT.mkdir(exist_ok=True)
    weights = [i/100 for i in range(101)]
    hits = [0] * len(weights)
    late = [0] * len(weights)
    curves, papers, counts, first = {}, [], Counter(), Counter()
    transitions, stable, flip_bins = Counter(), Counter(), Counter()
    windows = {r: Counter() for r in (.01,.05,.10)}
    # Bisector weight ||t||/||a||: there t + w a points along t/||t|| + a/||a||.
    bisectors, scaled, near, uniform, single = [], [], 0, 0.0, ([], [])
    scanned = pilot = 0
    for part, paper in ((i, x) for i in range(1, 9) for x in documents([i])):
        if part > 1 and not pilot:
            pilot = len(papers)  # papers from part 1, the pilot file
        scanned += 1
        pairs = [(a,b) for a,b in combinations(candidates(paper), 2)
                 if a[0] != b[0] and a[2].lower() != b[2].lower()]
        if not pairs:
            continue
        scores = [correct_count(pairs, method) for method in METHODS]
        papers.append((len(pairs), *scores))
        check = [0,0,0]
        for j, pair in enumerate(pairs):
            rows = coefficients(pair)
            roots = reversals(rows)
            k = len(roots)
            assert k <= 3
            counts[k] += 1
            if j == 0:
                first[k] += 1
            if k and k not in curves:
                curves[k] = (rows, roots, paper['Url'], pair[0][0], pair[1][0])
            start, end = margin(rows, 0), margin(rows, 1)
            transitions[sign(start),sign(end)] += 1
            decision = sign(margin(rows,.2))
            stable[bool(k),decision] += 1
            for radius, window in windows.items():
                if near_change(roots,.2,radius):
                    window[decision] += 1
            for r in roots:
                flip_bins[min(int(r*20),19)] += 1
            g = sqrt(sqrt(rows[0][2]/rows[0][4]) * sqrt(rows[1][2]/rows[1][4]))
            bisectors.append(g)
            for r in roots:
                scaled.append(r/g)
                near += g/2 <= r <= 2*g
                uniform += min(1, 2*g) - min(1, g/2)  # same window for a uniform point
            if k == 1:
                single[0].append(g)
                single[1].append(roots[0])
            for i,w in enumerate(weights):
                hits[i] += margin(rows, w) > 1e-12
                late[i] += (1-w)*start + w*end > 1e-12
            for i,w in enumerate((0,.2,1)):
                check[i] += margin(rows,w) > 1e-12
        assert check == scores[:3]
    total = sum(counts.values())
    assert len(papers) == 6932 and total == 44923
    assert certified_signs() == [1,-1,1,-1]
    assert curves[3][2:] == ('https://aclanthology.org/2021.acl-long.542/','55','4')
    assert all(
        abs(x-y)<1e-12 for row, expected in zip(curves[3][0], (
        (3/sqrt(29),22/sqrt(29)-8/sqrt(10),6,18,220),
        (2/sqrt(29),24/sqrt(29)-7/sqrt(10),3,8,300))) for x,y in zip(row,expected))
    summary = dict(scanned=scanned, papers=len(papers), pairs=total, reversals=counts,
                   first_only=first, local_at_02=windows, endpoints={str(k):v for k,v in transitions.items()},
                   by_reversal_at_02={str(k):v for k,v in stable.items()},
                   examples={k:v[1:] for k,v in curves.items()},
                   bisector=dict(weight_deciles=quantiles(bisectors, n=10),
                                 weight_median=median(bisectors),
                                 root_over_weight_quartiles=quantiles(scaled, n=4),
                                 within_factor_2=near/len(scaled),
                                 within_factor_2_uniform=uniform/len(scaled),
                                 spearman_single=spearman(*single)))
    for i, method in enumerate(METHODS,1):
        summary[method] = dict(hits=sum(p[i] for p in papers),
                               macro=macro((p[0],p[i]) for p in papers))
    for i,j in [(2,3),(2,4)]:
        summary[f'{METHODS[i-1]} minus {METHODS[j-1]}'] = bootstrap(
            [(p[i]-p[j])/p[0] for p in papers])
        # Parts 2-8 exclude the pilot file that suggested the weight 0.2.
        summary[f'parts 2-8: {METHODS[i-1]} minus {METHODS[j-1]}'] = bootstrap(
            [(p[i]-p[j])/p[0] for p in papers[pilot:]])
    with (OUT/'accuracy.dat').open('w') as f:
        print('weight vector score',file=f)
        for w,h,l in zip(weights,hits,late):
            print(w,100*h/total,100*l/total,file=f)
    with (OUT/'crossings.dat').open('w') as f:
        print('weight count',file=f)
        for i in range(20):
            print((i+.5)/20,flip_bins[i],file=f)
    with (OUT/'witness.dat').open('w') as f:
        print('weight margin score',file=f)
        rows = curves[3][0]
        for i in range(501):
            w = i/500
            print(w,1000*margin(rows,w),1000*((1-w)*margin(rows,0)+w*margin(rows,1)),file=f)
    report = json.dumps(summary,indent=2,sort_keys=True)
    (OUT/'summary.json').write_text(report+'\n')
    print(report)


if __name__ == '__main__':
    run()
