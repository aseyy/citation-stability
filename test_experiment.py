import unittest
from math import sqrt
from batas_pembalikan import reversals
from semua_pasangan import candidates
from sensitivitas_bobot import margin, sign


class DecisionTests(unittest.TestCase):
    def test_abstract_reuse_across_pairs(self):
        from controls import abstract_screen
        pairs = [
            (("A-2", "one"), ("B", "two"), True, 3),
            (("A 2", "one"), ("C", "three"), False, 0),
            (("D", "three"), ("E", "four"), True, 1),
        ]
        audit = abstract_screen(pairs)
        self.assertEqual((audit["abstracts"], audit["reused"]), (4, 1))
        self.assertEqual(audit["retained"], dict(pairs=1, hits=1, unstable=1, triple=1))
        self.assertEqual(audit["flagged"], dict(pairs=2, hits=1, unstable=1, triple=0))

    def test_anchor_and_filters(self):
        data = dict(Sentences=['word %cite{X2026}%','%cite{X}%','word','%cite{Y}% test'],
                    CitedPaperIndexList=[[1],[1],[1,2],[2]], CitedNumberList=[1,1,2,1],
                    CitedPaperTitle={'1':'Alpha','2':'Beta'}, CitedPaperText={'1':'A'})
        self.assertEqual(list(candidates(data)), [('1',{'word':1},'Alpha','A')])

    def test_false_root_and_ties(self):
        # Opposite numerator signs produce a false squared root at x=0.5.
        a = (1,0,1,0,0)
        self.assertEqual(reversals((a,(-.5,-1,1,0,0))), [])
        self.assertEqual(reversals((a,a)), [])
        self.assertEqual(reversals((a,(1,-1,1,0,0))), [])
        self.assertEqual(reversals((a,(1,0,1.25,-1,1))), [])

    def test_degenerate_polynomial(self):
        a = (-.5,1,1,0,1)
        b = (.5,-1,1,0,1)
        self.assertAlmostEqual(reversals((a,b))[0], .5)

    def test_three_crossings(self):
        x, y = sqrt(29), sqrt(10)
        rows = ((3/x,22/x-8/y,6,18,220),(2/x,24/x-7/y,3,8,300))
        self.assertEqual([sign(margin(rows,w)) for w in (0,.1,.2,1)],[1,-1,1,-1])
        self.assertEqual([round(r,6) for r in reversals(rows)], [.024845,.149447,.291840])

    def test_paper_average(self):
        from experiment import macro
        self.assertAlmostEqual(macro([(1,1),(9,0)]), .5)

    def test_exact_witness(self):
        from experiment import certified_signs
        self.assertEqual(certified_signs(),[1,-1,1,-1])

class WeightTests(unittest.TestCase):
    def test_idf_reweights_queries_and_titles(self):
        from robustness import weighted_rows
        pair = (('1', {'x':1}, 'x y', 'z'), ('2', {'z':1}, 'z', 'x'))
        rows = weighted_rows(pair, {'x':2, 'y':1, 'z':1}, 1)
        self.assertAlmostEqual(margin(rows,0), 2/sqrt(5)+1)
        self.assertAlmostEqual(margin(rows,1), 1/sqrt(6)-1/sqrt(5))

    def test_local_stability_counts_a_pair_once(self):
        from experiment import near_change
        self.assertTrue(near_change([.18,.22], .2, .05))
        self.assertFalse(near_change([], .2, .05))
        self.assertFalse(near_change([.1,.3], .2, .05))
        self.assertFalse(near_change([.15,.25], .2, .05))

class CertificateTests(unittest.TestCase):
    def test_integer_witness_signs(self):
        from certify import certified_sign
        data = ((29, 10), [(3, 22, 0, 8, 6, 18, 220), (2, 24, 0, 7, 3, 8, 300)])
        self.assertEqual([certified_sign(data, w) for w in (0, .1, .2, 1)], [1, -1, 1, -1])

    def test_exact_sign_with_rational_and_irrational_radicals(self):
        from certify import radical_sign
        self.assertEqual(radical_sign(6, -2, 9), 0)
        self.assertEqual(radical_sign(7, -5, 2), -1)
        self.assertEqual(radical_sign(-7, 5, 2), 1)

    def test_one_zero_projection_and_one_non_dyadic_root(self):
        from certify import exact_count
        data = ((37,28), [(0,0,0,0,9,2,7), (2,19,1,35,8,48,482)])
        self.assertEqual(exact_count(data), 1)

    def test_shared_affine_zero_survives_squaring(self):
        from certify import exact_count
        data = ((18,21), [(4,10,3,13,8,10,130), (4,10,3,13,10,14,130)])
        self.assertEqual(exact_count(data), 1)

    def test_exact_count_original_branch_and_edge_cases(self):
        from certify import exact_count
        # For n1=n2=1 these rows give projected numerators p1-p2 + (q1-q2)w.
        a = (1,0,0,0,1,0,0)
        for b, expected in [
            (a, 0), ((0,0,1,0,1,0,0), 0),
            ((0,2,0,0,1,0,0), 1),  # midpoint
            ((0,0,0,2,1,0,0), 0),  # spurious root
            ((1,1,0,0,1,0,0), 0),  # endpoint tie
            ((2,0,0,0,5,-4,4), 0),  # tangency
        ]:
            self.assertEqual(exact_count(((1,1), [a,b])), expected)
        self.assertEqual(exact_count(((1,1), [(0,3,1,0,1,0,0),(1,0,0,3,1,0,0)])),1)
        witness = ((29, 10), [(3,22,0,8,6,18,220), (2,24,0,7,3,8,300)])
        self.assertEqual(exact_count(witness), 3)


class SensitivityTests(unittest.TestCase):
    def test_individual_bisectors(self):
        from robustness import bisector_margin
        rows = ((2,0,4,0,1), (0,1,1,0,9))
        self.assertAlmostEqual(bisector_margin(rows), 1/sqrt(2)-1/sqrt(18))
        self.assertEqual(bisector_margin(((1,0,1,0,0), (0,0,1,0,0))), 1)

    def test_remove_term_before_normalization(self):
        from robustness import ablate
        pair = (('1', 'x y', 'x y', 'z'), ('2', 'z', 'z', 'x'))
        result = ablate(pair, ['x'])
        self.assertAlmostEqual(result['margins'][0], 2)
        self.assertEqual(result['exact_count'], 0)

    def test_average_ranks_for_ties(self):
        from experiment import spearman
        self.assertAlmostEqual(spearman([1,1,2], [1,2,3]), sqrt(3)/2)


class ControlTests(unittest.TestCase):
    def test_unit_fields_preserve_title_and_end_at_bisector(self):
        from controls import unit_fields
        from robustness import bisector_margin
        rows = ((1,2,4,6,9), (2,-1,5,1,3))
        unit = unit_fields(rows)
        self.assertAlmostEqual(margin(unit,0), margin(rows,0))
        self.assertAlmostEqual(margin(unit,1), bisector_margin(rows))
        self.assertEqual(unit[0], (0.5,2/3,1,1,1))

    def test_review_budget_and_strict_errors(self):
        from controls import compare
        # Rows are absolute margin, distance to reversal, strict error, paper.
        rows = [(0,9,False,0),(.1,.02,True,0),(.2,.05,True,1),(.3,.01,True,1)]
        self.assertEqual(compare(rows,.05), dict(budget=2,local=2,margin=1,overlap=1))

    def test_resampled_budget_can_split_copies_of_one_pair(self):
        from controls import margin_errors
        ordered = [(.01,9,True,0),(.02,9,False,1),(.03,9,True,2)]
        self.assertEqual(margin_errors(ordered,[2,0,3],3),3)
        self.assertEqual(margin_errors(ordered,[0,3,0],2),0)

    def test_new_title_filter_is_case_insensitive_and_requires_both(self):
        from controls import title_overlap
        self.assertEqual(title_overlap({'a'}, 'A','B'),1)
        self.assertEqual(title_overlap({'a'}, 'b','c'),0)

    def test_rescaling_reparametrizes_the_entire_margin(self):
        from controls import rescale
        rows = [(1,2,4,6,9), (2,-1,5,1,3)]
        for c in (.15, 6.25):
            for w in (0, .2, .75, 1):
                self.assertAlmostEqual(margin(rescale(rows,c),w), margin(rows,c*w))

    def test_median_scale_and_open_interval(self):
        from controls import scale_check
        # w* is 1/4 in all four occurrences. Only one pair reverses,
        # at original weight 1/4, exactly the end of the short path.
        first = (1,-4,1,0,16)
        zero = (0,0,1,0,16)
        result = scale_check([(first,zero), (zero,zero)])
        self.assertEqual(result['median_ratio'], .25)
        self.assertEqual(result['short_unstable'], 0)
        self.assertEqual(result['matched_unstable'], 1)
        self.assertEqual(result['matched_hits'], 1)
        self.assertEqual(result['different_stability'], 0)
