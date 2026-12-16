"""Fit IDF on part 1, then compare representations on identical pairs from parts 2–8."""
from collections import Counter
from itertools import combinations
import json
from math import log, sqrt
import re

from batas_pembalikan import reversals
from cek_sitasi import dot
from experiment import OUT, documents
from semua_pasangan import candidates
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


def run():
    OUT.mkdir(exist_ok=True)
    idf, fallback, n = fit(documents([1]))
    counts = {'tf': Counter(), 'tfidf': Counter()}
    hits, witness, strips = Counter(), {}, {'tf': [], 'tfidf': []}
    papers = total = 0
    for paper in documents(range(2,9)):
        included = False
        for a,b in combinations(candidates(paper),2):
            if a[0] == b[0] or a[2].lower() == b[2].lower():
                continue
            included = True
            total += 1
            for key,rows in [('tf',coefficients((a,b))),('tfidf',weighted_rows((a,b),idf,fallback))]:
                roots = reversals(rows)
                counts[key][len(roots)] += 1
                if roots:  # winner just after w=0, then the reversal points, for figures/strip
                    strips[key].append([sign(margin(rows, roots[0]/2)), *roots])
                hits[key] += margin(rows,.2)>1e-12
                if (paper['Url'], a[0], b[0]) == ('https://aclanthology.org/2021.acl-long.542/', '55', '4'):
                    witness[key] = dict(roots=reversals(rows), margins=[margin(rows,w) for w in (0,.1,.2,1)])
        papers += included
    report = json.dumps(dict(fit_titles=n, papers=papers, pairs=total,
                             hits_at_02=hits, reversals=counts, witness=witness,
                             idf_examples={k: idf.get(k, fallback) for k in
                                           ('the','of','to','a','in','that','word','contextualized')}), indent=2, sort_keys=True)
    (OUT/'robustness.json').write_text(report+'\n')
    (OUT/'strips.json').write_text(json.dumps(strips)+'\n')
    print(report)


if __name__ == '__main__':
    run()
