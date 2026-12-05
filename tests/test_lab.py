"""Research checks. From the lab root use python -m unittest discover -s tests -v."""
import hashlib
import json
import unittest
import numpy as np
from numpy.testing import assert_allclose
from lab import physics as p
from lab.identify import archived,rotate_measurement,walsh,remeasure
from lab.experiment import settings
from lab.pulses import PulseProblem,apply_pulses
from lab.tracking import track

class LabChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=p.load_source();cls.target=p.target(cls.c,"uniform");cls.tuned,cls.opt=p.retune(cls.c,cls.target)
    def test_source_hashes_label_schema(self):
        expected={"hamiltonian_10.npz":"468e2082cd852b6527548675ed515ba86595668cf60ac9421514a5542fbfad20",
                  "state1_2.zip":"8060f1abb5566f5bd7a560610a7481421baa91d9ff0c4ff649778996c1c8b66e"}
        for name,sha in expected.items():self.assertEqual(hashlib.sha256((p.INPUT/name).read_bytes()).hexdigest(),sha)
        self.assertEqual(len(set(p.LABELS)),100)
        obj=p.record(self.target,"custom");assert_allclose(p.user_target(obj),self.target)
        for key,value in [("labels",p.LABELS[::-1]),("unit","Hz"),("coefficients",[np.nan]*100)]:
            with self.assertRaises(ValueError):p.user_target({**obj,key:value})
        for cfg in [dict(shots=0),dict(seed=-1),dict(duration_ms=20),dict(design="custom")]:
            with self.assertRaises(ValueError):settings(cfg)
    def test_operators_and_measurement(self):
        h=p.hamiltonian(self.c);self.assertEqual(h.shape,(1024,1024));self.assertEqual((h-h.getH()).nnz,0)
        # Two YYs flip |00> with a minus sign; |01> with a plus sign.
        c=np.zeros(100);c[55]=1;h=p.hamiltonian(c);self.assertEqual(h[3,0],-1);self.assertEqual(h[2,1],1)
        for s in p.STATES:assert_allclose(np.linalg.norm(p.state(s)),1,atol=1e-14)
        plus_y=p.state("state2");probs=rotate_measurement(plus_y,[2]*10);assert_allclose(probs[0],1,atol=1e-13)
        hist=np.arange(1,1025);corr=walsh(hist)
        assert_allclose(corr[1],hist@p.SPIN[:,0]);assert_allclose(corr[3],hist@p.ZZ[:,0])
    def test_analytic_precession_and_samples(self):
        c=np.zeros(100);c[0]=500;times=np.linspace(0,.002,9);v=p.waves(c,"plus",times[-1],len(times));o=p.observations(v)
        assert_allclose(o["x"][:,0],np.cos(1000*times),atol=2e-12);assert_allclose(o["y"][:,0],np.sin(1000*times),atol=2e-12)
        assert_allclose(o["p"].sum(axis=1),1,atol=1e-12);self.assertTrue((o["p"]>=0).all())
        # Direct inner product for Y1 (Hermitian) checks sign and imaginary roundoff.
        ypsi=1j*(-p.SPIN[:,0])*v[:,p.BITS^1]; y=np.einsum("ti,ti->t",v.conj(),ypsi)
        assert_allclose(y,o["y"][:,0],atol=1e-12);assert_allclose(o["entropy"],0,atol=1e-12)
        a=p.sample(o["p"],111,np.random.default_rng(27));b=p.sample(o["p"],111,np.random.default_rng(27))
        assert_allclose(a["counts"],b["counts"]);assert_allclose(a["counts"].sum(axis=1),111)
    def test_live_replay_and_refit(self):
        c,bases,h=archived(lambda *_:None);assert_allclose(c,self.c,atol=2e-9,rtol=0)
        self.assertEqual((h[-1]["rows"],h[-1]["rank"],h[-1]["shots"]),(850,100,320000))
        self.assertLess(h[0]["rank"],100)
        e,m=remeasure(self.tuned,bases,500,np.random.default_rng(77));self.assertEqual(m["rank"],100);self.assertTrue(np.isfinite(e).all())
    def test_control_targets_and_bounds(self):
        for kind in ("uniform","gradient"):
            t=p.target(self.c,kind);after,m=p.retune(self.c,t)
            self.assertTrue(m["converged"]);self.assertLessEqual(m["final"],m["initial"])
            self.assertTrue(np.all(abs(np.array(m["controls"]))<=p.LIMIT+1e-10))
            assert_allclose(after,self.c+p.actuators(self.c)@m["controls"],atol=1e-12)
            if kind=="gradient":assert_allclose(after,t,atol=1e-5)
        _,m=p.retune(self.c,self.c);self.assertIsNone(m["reduction_pct"]);self.assertEqual(m["final"],0)
    def test_grape_frechet_gradient(self):
        problem=PulseProblem(self.tuned,self.target,"neel",2,slices=3)
        u=np.array([-.1,.15,.01,.07,-.16,.25]);value,grad=problem.evaluate(u);eps=1e-5
        for i in (0,3,5):
            d=np.zeros_like(u);d[i]=eps
            numeric=(problem.evaluate(u+d)[0]-problem.evaluate(u-d)[0])/(2*eps)
            assert_allclose(grad[i],numeric,rtol=1e-5,atol=1e-8)
        pu=dict(pulses=(u.reshape(-1,2)*250).tolist(),slice_ms=2/3)
        final=apply_pulses(self.tuned,"neel",pu)[-1]
        assert_allclose(1-value,abs(np.vdot(problem.goal,final))**2,atol=1e-12)
    def test_feedback_causality(self):
        q=track(self.tuned,42,lambda *_:None,cycles=6)
        for i,r in enumerate(q["rows"]):
            self.assertAlmostEqual(r["command"],np.clip(r["prior_command"]-.82*r["estimate"],-125,125))
            self.assertAlmostEqual(r["prior_command"],0 if i==0 else q["rows"][i-1]["command"])
        self.assertLess(q["post_update_rmse"],q["field_rmse_uncontrolled"])
    def test_archived_run_consistency(self):
        base=p.ROOT/"results"/"phase3"/"demo";s=json.loads((base/"phase3_summary.json").read_text())
        with np.load(base/"simulated_shots.npz") as shots:
            for k in ("original","optimised","target"):
                with np.load(base/(k+"_dynamics.npz")) as d:
                    assert_allclose(d["p"].sum(axis=1),1,atol=1e-11);self.assertLess(d["norm_error"],1e-10)
                    assert_allclose(shots[k+"_counts"].sum(axis=1),s["config"]["shots"])
        self.assertLessEqual(s["optimisation"]["final"],s["optimisation"]["initial"])
