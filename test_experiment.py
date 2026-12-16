import unittest
from math import sqrt
from batas_pembalikan import reversals
from semua_pasangan import candidates
from sensitivitas_bobot import margin, sign


class DecisionTests(unittest.TestCase):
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
