"""Post hoc controls for field scale, title overlap and fixed-budget review."""
from collections import Counter, defaultdict
from itertools import combinations
import json
import re
from math import sqrt
from random import Random
from statistics import median

from experiment import OUT, candidates, coefficients, documents, margin, reversals, sign
from robustness import bisector_margin, fit, weighted_rows


def fit_titles():
    return {x[2].lower() for paper in documents([1]) for x in candidates(paper)}


def title_overlap(titles, first, second):
    return int(first.lower() in titles) + int(second.lower() in titles)


def abstract_screen(pairs):
    """Flag exact abstract reuse across distinct title keys in the eligible sample."""
    titles = defaultdict(set)
    for a, b, _, _ in pairs:
        for title, abstract in (a, b):
            titles[abstract].add(re.sub('[^a-z0-9]', '', title.lower()))
    reused = {text for text, keys in titles.items() if len(keys) > 1}
    flagged, retained = Counter(), Counter()
    for a, b, hit, changes in pairs:
        group = flagged if a[1] in reused or b[1] in reused else retained
        group.update(pairs=1, hits=int(hit), unstable=int(changes > 0), triple=int(changes == 3))
    return dict(abstracts=len(titles), reused=len(reused), flagged=flagged, retained=retained)


def unit_fields(rows):
    # Divide the two fields separately before mixing, keeping the queries fixed.
    return [(p/sqrt(r), q/sqrt(u), 1, s/sqrt(r*u), 1) for p,q,r,s,u in rows]


def rescale(rows, factor):
    """Express M(factor * w) on the root finder's standard interval [0, 1]."""
    return [(p, q*factor, r, s*factor, u*factor**2) for p,q,r,s,u in rows]


def scale_check(pairs):
    """Match the median effective weight, counting both references in each pair."""
    m = median(sqrt(r/u) for pair in pairs for _,_,r,_,u in pair)
    stats = Counter()
    for rows in pairs:
        unit = unit_fields(rows)
        matched = rescale(unit, 1/m)
        roots = reversals(rows)
        shifted = reversals(matched)
        assert len(shifted) <= 3
        assert abs(margin(matched,.2) - margin(unit,.2/m)) < 1e-12
        stats.update(short_unstable=int(bool(reversals(rescale(rows,m)))),
                     matched_unstable=int(bool(shifted)),
                     matched_hits=int(margin(matched,.2)>1e-12),
                     different_stability=int(bool(roots) != bool(shifted)),
                     different_decision=int(sign(margin(rows,.2)) != sign(margin(matched,.2))))
    return dict(median_ratio=m, pairs=len(pairs), **stats)


def compare(ordered, radius):
    """Rows sorted by absolute margin, with ties in archive order."""
    local = [distance < radius-1e-12 for _,distance,_,_ in ordered]
    k = sum(local)
    return dict(budget=k, local=sum(row[2] for row,in_window in zip(ordered,local) if in_window),
                margin=sum(row[2] for row in ordered[:k]), overlap=sum(local[:k]))


def margin_errors(ordered, copies, budget):
    errors = 0
    for _, _, error, paper in ordered:
        take = min(copies[paper], budget)
        errors += take * error
        budget -= take
        if not budget:
            return errors
    raise ValueError('Budget exceeds the resampled size')


def review(rows):
    ordered = sorted(rows, key=lambda row: row[0])
    windows = {r: compare(ordered,r) for r in (.01,.05,.10)}
    # Cluster bootstrap. Set both budgets to the number flagged in each draw.
    n = 1 + max(row[3] for row in rows)
    flagged, wrong = [0]*n, [0]*n
    for _, distance, error, paper in rows:
        if distance < .05-1e-12:
            flagged[paper] += 1
            wrong[paper] += error
    rng = Random(2123)
    deltas = []
    for _ in range(2000):
        copies = [0]*n
        for i in rng.choices(range(n), k=n):
            copies[i] += 1
        budget = sum(a*b for a,b in zip(copies,flagged))
        local = sum(a*b for a,b in zip(copies,wrong))
        assert budget > 0
        deltas.append(100*(local-margin_errors(ordered,copies,budget))/budget)
    deltas.sort()
    return dict(windows=windows, precision_delta_pp_95=[deltas[49],deltas[1949]])


def run():
    idf, fallback, n = fit(documents([1]))
    titles = fit_titles()
    assert len(titles) == n
    overlap, endpoints = Counter(), Counter()
    common, unseen = defaultdict(Counter), defaultdict(Counter)
    records, metadata = [], []
    lexical = defaultdict(list)
    papers = new_papers = 0
    for part in range(1,9):
        for paper in documents([part]):
            eligible = has_new = False
            for a,b in combinations(candidates(paper),2):
                if a[0] == b[0] or a[2].lower() == b[2].lower():
                    continue
                eligible = True
                raw = coefficients((a,b))
                roots = reversals(raw)
                start, end = sign(margin(raw,0)), sign(margin(raw,1))
                endpoints[str((start,end,len(roots)))] += 1
                m = margin(raw,.2)
                metadata.append((a[2:], b[2:], m > 1e-12, len(roots)))
                distance = min((abs(r-.2) for r in roots), default=float('inf'))
                records.append((abs(m),distance,m < -1e-12,papers))
                if part == 1:
                    continue
                seen = title_overlap(titles,a[2],b[2])
                overlap[seen] += 1
                has_new |= seen == 0
                for name, rows in [('counts',raw), ('tfidf',weighted_rows((a,b),idf,fallback))]:
                    lexical[name].append(rows)
                    unit = unit_fields(rows)
                    assert abs(margin(unit,1)-bisector_margin(rows)) < 1e-12
                    for label, test in [(name,rows), (name+'_unit',unit)]:
                        changes = roots if test is raw else reversals(test)
                        assert len(changes) <= 3
                        result = dict(pairs=1, unstable=int(bool(changes)),
                                      hits_02=int(margin(test,.2)>1e-12),
                                      bisector_hits=int(margin(unit,1)>1e-12))
                        common[label].update(result)
                        if not seen:
                            unseen[label].update(result)
            papers += eligible
            new_papers += has_new
    assert len(records)==44923 and papers==6932 and sum(overlap.values())==39967
    assert overlap[0]==14076 and common['counts']['unstable']==6859
    scales = {name: scale_check(pairs) for name,pairs in lexical.items()}
    reviews = review(records)
    with (OUT/'review.dat').open('w') as out:
        print('budget local margin', file=out)
        for row in reviews['windows'].values():
            k = row['budget']
            print(k, 100*row['local']/k, 100*row['margin']/k, file=out)
    report = dict(abstract_screen=abstract_screen(metadata), scales=scales,
                  endpoints=endpoints, title_overlap=overlap, common=common, unseen=unseen,
                  unseen_papers=new_papers, review=reviews)
    text = json.dumps(report, indent=2, sort_keys=True)
    (OUT/'controls.json').write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    run()
