"""Fit IDF on part 1, then compare representations on identical pairs from parts 2–8."""
from collections import Counter
from itertools import combinations
import json
from math import log, sqrt
import re

from batas_pembalikan import reversals
from cek_sitasi import dot, vector
from certify import exact_count, integer_data
from experiment import OUT, documents
from semua_pasangan import candidates, contexts
from sensitivitas_bobot import coefficients, margin, sign


def words(text):
    return re.findall('[a-z]+', text.lower())


def fit(papers):
    seen, df = set(), Counter()
    for paper in papers:
        for _, _, title, abstract in candidates(paper):
            if title.lower() not in seen:
                seen.add(title.lower())
                df.update(set(words(title + ' ' + abstract)))
    n = len(seen)
    return {k: 1+log((1+n)/(1+v)) for k,v in df.items()}, 1+log(1+n), n


def weighted_rows(pair, idf, fallback):
    def weight(values):
        return {k: v*idf.get(k, fallback) for k,v in values.items()}

    def unit(values):
        weighted = weight(values)
        norm = sqrt(dot(weighted, weighted))
        return {k: v/norm for k,v in weighted.items()}

    x,y = (unit(item[1]) for item in pair)
    rows = []
    for _, _, title, abstract in pair:
        t,a = (weight(Counter(words(s))) for s in (title, abstract))
        rows.append((dot(x,t)-dot(y,t), dot(x,a)-dot(y,a), dot(t,t), 2*dot(t,a), dot(a,a)))
    return rows


def bisector_margin(rows):
    """Normalize each field separately, then normalize their sum."""
    def score(row):
        p,q,r,s,u = row
        w = sqrt(r/u) if u else 0
        return (p+w*q)/sqrt(r+s*w+u*w*w)
    return score(rows[0]) - score(rows[1])


def ablate(pair, terms):
    def clean(text):
        return ' '.join(w for w in words(text) if w not in terms)

    masked = [(k,clean(s),clean(t),clean(a)) for k,s,t,a in pair]
    rows = coefficients([(k,vector(s),t,a) for k,s,t,a in masked])
    count = exact_count(integer_data(masked))
    roots = reversals(rows)
    assert count == len(roots)
    return dict(roots=roots, exact_count=count, margins=[margin(rows,w) for w in (0,.1,.2,1)])


def witness_deletions(paper):
    pair = [(k,s,t,a) for (k,s),(_,_,t,a) in zip(contexts(paper), candidates(paper))
            if k in ('55', '4')]
    assert [r[0] for r in pair] == ['55','4']
    queries = {w for _,s,_,_ in pair for w in words(s)}
    fields = {w for _,_,t,a in pair for w in words(t+' '+a)}
    return {w: ablate(pair, [w]) for w in sorted(queries & fields)}


def run():
    OUT.mkdir(exist_ok=True)
    idf, fallback, n = fit(documents([1]))
    counts = {'tf': Counter(), 'tfidf': Counter()}
    hits, witness, strips = Counter(), {}, {'tf': [], 'tfidf': []}
    grid = {key: [0]*101 for key in counts}
    bisectors, deletions = Counter(), {}
    papers = total = 0
    for paper in documents(range(2,9)):
        included = False
        for a,b in combinations(candidates(paper),2):
            if a[0] == b[0] or a[2].lower() == b[2].lower():
                continue
            included = True
            total += 1
            for key,rows in [('tf',coefficients((a,b))),('tfidf',weighted_rows((a,b),idf,fallback))]:
                bisectors[key] += bisector_margin(rows) > 1e-12
                for i in range(101):
                    grid[key][i] += margin(rows, i/100) > 1e-12
                roots = reversals(rows)
                counts[key][len(roots)] += 1
                if roots:  # winner just after w=0, then the reversal points, for figures/strip
                    strips[key].append([sign(margin(rows, roots[0]/2)), *roots])
                hits[key] += margin(rows,.2)>1e-12
                if (paper['Url'], a[0], b[0]) == ('https://aclanthology.org/2021.acl-long.542/', '55', '4'):
                    if key == 'tf':
                        deletions = witness_deletions(paper)
                    witness[key] = dict(roots=roots, margins=[margin(rows,w) for w in (0,.1,.2,1)])
        papers += included
    assert papers == 6050 and total == 39967 and deletions
    assert all(grid[key][20] == hits[key] for key in counts)
    best = {key: dict(weight=curve.index(max(curve))/100, hits=max(curve))
            for key, curve in grid.items()}
    report = json.dumps(dict(fit_titles=n, papers=papers, pairs=total,
                             bisector_hits=bisectors, grid_best=best, deleted_terms=deletions,
                             hits_at_02=hits, reversals=counts, witness=witness,
                             idf_examples={k: idf.get(k, fallback) for k in
                                           ('the','of','to','a','in','that','word','contextualized')}), indent=2, sort_keys=True)
    (OUT/'robustness.json').write_text(report+'\n')
    (OUT/'strips.json').write_text(json.dumps(strips)+'\n')
    print(report)


if __name__ == '__main__':
    run()
