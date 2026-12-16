"""Check every raw-count pair by integer arithmetic and audit detected signs."""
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


def sgn(x):
    return (x > 0) - (x < 0)


def radical_sign(a, b, n):
    """Exact sign of a + b sqrt(n), including when n is a perfect square."""
    if not a or not b or sgn(a) == sgn(b):
        return sgn(a or b)
    return sgn(a) * sgn(a*a - b*b*n)


def exact_count(data):
    """Count strict reversals on (0,1) independently of floating-point roots.

    A node denotes (l/d, (l+1)/d). Use w = (l+(l+1)x)/(d(1+x)).
    Positive x covers its interior. Clear all denominators before testing signs.
    """
    (n1, n2), refs = data
    n = n1*n2

    # Test proportionality of the two affine numerators by their determinant.
    (a1,b1,c1,e1,*_), (a2,b2,c2,e2,*_) = refs
    shared = radical_sign(n2*(a1*b2-a2*b1) + n1*(c1*e2-c2*e1),
                          a2*e1+c2*b1-a1*e2-c1*b2, n) == 0

    def visit(l, d):
        # The scaled numerator is X sqrt(n2) - Y sqrt(n1). Store its
        # endpoints and the quadratic coefficients of its square and norm.
        nums, squares, norms = [], [], []
        for p, q, h, k, r, s, u in refs:
            x, y = d*p+l*q, d*h+l*k
            X, Y = x+q, y+k
            nums.append([radical_sign(n2*x, -y, n), radical_sign(n2*X, -Y, n)])
            squares.append([(n2*x*x+n1*y*y, -2*x*y),
                            (2*(n2*x*X+n1*y*Y), -2*(x*Y+X*y)),
                            (n2*X*X+n1*Y*Y, -2*X*Y)])
            c = d*d*r + s*l*d + u*l*l
            b = s*d + 2*u*l
            norms.append([c, 2*c+b, c+b+u])

        a, b = [0]*5, [0]*5
        for i, scale in ((0, 1), (1, -1)):
            for j, (h,k) in enumerate(squares[i]):
                for m, q in enumerate(norms[1-i]):
                    a[j+m] += scale*h*q
                    b[j+m] += scale*k*q
        signs = [radical_sign(h,k,n) for h,k in zip(a,b)]
        signs = [s for s in signs if s]
        # One-sided margin sign. When the two projections have the same
        # sign, divide the squared difference by the sign of their sum.
        def side(i):
            f, g = (row[i] or row[1-i] for row in nums)
            if f != g:
                return sgn(f-g)
            return f * (signs[0] if i == 0 else signs[-1]) if signs else 0

        left, right = side(0), side(1)
        if [0, 0] in nums:  # the remaining affine numerator decides
            return left, right, int(left*right < 0)
        changes = sum(x != y for x,y in zip(signs, signs[1:]))
        # A common interior numerator zero consumes at least two roots of P
        # with multiplicity. With at most two variations it is the only one.
        common_zero = shared and nums[0][0]*nums[0][1] < 0
        if changes <= 1 or (changes == 2 and common_zero):
            # A zero polynomial has equal or opposite projections throughout.
            # Otherwise at most one distinct interior root remains.
            return left, right, int(left*right < 0)
        if d >= 2**80:
            raise ArithmeticError("Unresolved repeated root, no count certified")
        _, before, lower = visit(2*l, 2*d)
        after, _, upper = visit(2*l+1, 2*d)
        return left, right, lower + upper + int(before*after < 0)

    return visit(0,1)[2]


def run():
    lower, exact, tested = Counter(), Counter(), Counter()
    all_counts, disagreements = Counter(), 0
    for paper in documents():
        records = list(zip(candidates(paper), contexts(paper)))
        for (a, sa), (b, sb) in combinations(records, 2):
            if a[0] == b[0] or a[2].lower() == b[2].lower():
                continue
            rows = coefficients((a, b))
            roots = reversals(rows)
            data = integer_data(((a[0], sa[1], a[2], a[3]), (b[0], sb[1], b[2], b[3])))
            k = len(roots)
            number = exact_count(data)
            all_counts[number] += 1
            disagreements += number != k
            if not roots:
                continue
            tested[k] += 1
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
    assert sum(all_counts.values()) == 44923 and not disagreements
    assert lower == tested and max(all_counts) <= 3
    report = json.dumps(dict(exact_counts=all_counts, disagreements=disagreements,
                             tested=tested, at_least_reported=lower, exact_by_parity=exact),
                        indent=2, sort_keys=True)
    (OUT / 'certificates.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    run()
