from itertools import combinations, permutations, product
import unittest
import numpy as np
from delivery.v3.risk import infer, score, stop, width, w
from delivery.v3.policy import select_batch, State, PublicClass, METHODS
from delivery.v3.model import prepare, generate
from delivery.v3.run import execute_policy

class RiskTests(unittest.TestCase):
    def test_wait(self):
        np.testing.assert_array_equal(w([1, 7, 1], [5, 5, 2]), [3, 0, 0])
        self.assertEqual(infer(4, (), (), 2), (2, 2))
        self.assertEqual(infer(0, (1,), (5,), 1), (3, 3))
        self.assertEqual(score([(4, 6), (3, 5), (0, 3)], 1)[:3], ((0,), (1,), 1))

    def test_approximate_tie_does_not_issue_false_certificate(self):
        choice, challenger, r_min, r_actual, r_challenge = score([(0,.2),(.10000000004,.10000000004)],1)
        self.assertEqual(choice,(0,))
        self.assertLessEqual(r_min,.1)
        self.assertGreater(r_actual,.1)
        self.assertFalse(stop(r_actual,.1))

    def test_exact_marginals_and_collective_risks(self):
        d=(0,2,4,4); b=(1,3,5,7); d2=(1,4); b2=(3,6)
        actual1=[float(sum(w(v,b)))/4 for v in set(permutations(d))]
        actual2=[float(sum(w(v,b2)))/2 for v in set(permutations(d2))]
        bands=[infer(0,d,b,4),infer(0,d2,b2,2)]
        self.assertEqual(bands,[(min(actual1),max(actual1)),(min(actual2),max(actual2))])
        chosen,_,best,chosen_r,_=score(bands,1)
        worst=[max(max(values)-values[i] for values in product(actual1,actual2)) for i in range(2)]
        self.assertEqual((best,chosen_r),(min(worst),worst[chosen[0]]))

    def test_batch_end_width_exhaustive(self):
        d=(0,1,3,7); b=(1,3,4,8)
        for n in (0,1,2,3,4):
            for left in range(n+1):
                remain=b[left:len(b)-(n-left)]
                h=len(remain)
                oracle=0.
                for idx in combinations(range(len(d)),h):
                    gains=[sum(w(u,remain))/4 for u in permutations(tuple(d[j] for j in idx))]
                    oracle=max(oracle,max(gains)-min(gains))
                self.assertEqual(width(d,remain,len(d)),oracle)

class PolicyTests(unittest.TestCase):
    def test_batch_ties_and_alternation(self):
        c=PublicClass(tuple(range(10)),tuple("abcdefghij"),(3.,)*10,())
        s=State((c,)*6,((0.,1.),)*6)
        self.assertEqual(select_batch(s,'E_LATE',5,0,((0,1),(2,3)))[1],tuple('fghij'))
        self.assertEqual(select_batch(s,'E_SYM',5,0,((0,1),(2,3)))[1],tuple('ajbic'))
        c=PublicClass((1,)*5,tuple('defgh'),(3.,)*5,((0.,0.),)*5)
        s=State((c,)*6,((0.,1.),)*6)
        self.assertEqual(select_batch(s,'E_SYM',5,0,((0,1),(2,3)))[1],tuple('hdgef'))

    def test_view_and_unchanged_first_batch_under_hidden_permutation(self):
        h,_=generate(28122026,0,'smooth')
        alter=np.array(h[0],copy=True); alter[0]=alter[0,::-1]
        a,r=prepare(h,28122026,0,'smooth')
        b,_=prepare((alter,h[1]),28122026,0,'smooth')
        self.assertEqual(a.snapshot(),b.snapshot())
        for method in METHODS:
            av,bv=a.snapshot(),b.snapshot()
            self.assertEqual(select_batch(av,method,5,0,((0,1),(2,3)),r),
                             select_batch(bv,method,5,0,((0,1),(2,3)),r))
        ids=tuple(a.snapshot().classes[0].ids[:5]); a.query(0,ids)
        with self.assertRaises(ValueError): a.query(0,ids)

    def test_full_trace_and_method_order(self):
        h,f=generate(28122026,0,'smooth')
        hr,fr=generate(28122026,0,'reversal')
        np.testing.assert_array_equal(h,hr)
        self.assertFalse(np.array_equal(f,fr))
        for name in ('A_END','E_RANDOM'):
            one=execute_policy(h,f,'smooth',28122026,0,name,trace=True)
            other=execute_policy(hr,fr,'reversal',28122026,0,name,trace=True)
            repeated=execute_policy(h,f,'smooth',28122026,0,name,trace=True)
            self.assertEqual(one.actions,other.actions)
            self.assertEqual(one.actions,repeated.actions)
            self.assertEqual(one.rows,repeated.rows)
            self.assertEqual(one.actions[-1]['total'],600)
            self.assertEqual(len(one.rows)+(len(one.cv) if name=='E_RANDOM' else 0),19 if name=='E_RANDOM' else 11)

if __name__=="__main__":
    unittest.main()
