import unittest
import numpy as np
from missingness import simulate, imputations, analyze, pool, compare, fit_ols, design, MECHANISMS

class LabTests(unittest.TestCase):
    def test_seed(self):
        for a,b in zip(simulate(400,'MAR',np.random.default_rng(7)),simulate(400,'MAR',np.random.default_rng(7))): np.testing.assert_array_equal(a,b)
    def test_mechanisms(self):
        for mech in MECHANISMS:
            truth,x,y,z=simulate(8000,mech,np.random.default_rng(5));mask=np.isnan(x)
            self.assertLess(abs(mask.mean()-.3),.025);self.assertTrue(np.isfinite(y).all() and np.isfinite(z).all());np.testing.assert_array_equal(x[~mask],truth[~mask])
            if mech=='MCAR': self.assertLess(abs(np.corrcoef(mask,truth)[0,1]),.05)
            if mech=='MAR': self.assertGreater(np.corrcoef(mask,y)[0,1],.2)
            if mech=='MNAR': self.assertGreater(np.corrcoef(mask,truth)[0,1],.2)
    def test_invalid_mechanism(self):
        with self.assertRaises(ValueError): simulate(100,'bad',np.random.default_rng(1))
    def test_ols(self):
        rng=np.random.default_rng(10);x=rng.normal(size=100);z=rng.normal(size=100);y=2+1.5*x+.7*z
        self.assertAlmostEqual(analyze(x,y,z).q,1.5)
    def test_rank(self):
        with self.assertRaises(ValueError): fit_ols(design(np.ones(8)),np.ones(8))
    def test_pool_hand(self):
        e=pool([1,3],[2,2]);self.assertAlmostEqual(e.q,2);self.assertAlmostEqual(e.se,np.sqrt(5));self.assertAlmostEqual(e.mcse,1);self.assertAlmostEqual(e.df,25/9)
    def test_pool_identical(self):
        e=pool([2,2],[.25,.25]);self.assertEqual(e.se,.5);self.assertTrue(np.isinf(e.df))
    def test_pool_invalid(self):
        for q,u in [([1],[1]),([1,2],[1,-1]),([1,2],[1]),([1,np.nan],[1,1])]:
            with self.assertRaises(ValueError):pool(q,u)
    def setUp(self): self.xt,self.x,self.y,self.z=simulate(400,'MAR',np.random.default_rng(12))
    def test_observed_preserved(self):
        for d in imputations(self.x,self.y,self.z,5,np.random.default_rng(9)):
            self.assertTrue(np.isfinite(d).all());np.testing.assert_array_equal(d[~np.isnan(self.x)],self.x[~np.isnan(self.x)])
    def test_draw_variation(self):
        d=list(imputations(self.x,self.y,self.z,5,np.random.default_rng(9)));self.assertFalse(np.array_equal(d[0],d[1]))
    def test_delta(self):
        a=list(imputations(self.x,self.y,self.z,3,np.random.default_rng(9)));b=list(imputations(self.x,self.y,self.z,3,np.random.default_rng(9),.5));mask=np.isnan(self.x)
        for x,y in zip(a,b):np.testing.assert_allclose(y-x,.5*mask,atol=1e-12)
    def test_compare(self):
        a,r,q=compare(self.xt,self.x,self.y,self.z,8,np.random.default_rng(1));self.assertEqual(len(a),4);self.assertEqual(len(q),8);self.assertGreater(r,0);self.assertAlmostEqual(a['Multiple imputation'].q,np.mean(q));self.assertGreater(a['Multiple imputation'].mcse,0)
    def test_no_missing(self):
        a=list(imputations(self.xt,self.y,self.z,3,np.random.default_rng(1)));self.assertTrue(all(np.array_equal(x,self.xt) for x in a))
    def test_no_observed(self):
        with self.assertRaises(ValueError):list(imputations(np.full(400,np.nan),self.y,self.z,3,np.random.default_rng(1)))

if __name__=='__main__': unittest.main()
